"""Paired HMDB51 estimates with equal official split weights and repeated-video cluster resampling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from .adapt_series import frozen_json
from .job import digest
from .reproduction import TAUS, Curve, Gap
from .series import SEEDS, read

SPLITS = (1, 2, 3)
CLASSES = 51
TEST_SIZE = 30 * CLASSES
TOKENS = 8 * 14 * 14
CONTROL_FLOOR = TOKENS // 4
CONTROLS = ("perframe", "noreuse")
COMPRESSED = ("rlt", "splitv", *CONTROLS)
METHODS = ("full", *COMPRESSED)
Identifiers = NDArray[np.str_]
Mask = NDArray[np.bool_]


class Predictions(NamedTuple):
    """Array axes are split, seed, training-calibrated operating point, video after stacking splits."""

    ids: Identifiers
    labels: NDArray[np.int64]
    accuracy: dict[str, Curve]
    tokens: dict[str, Curve]
    gflops: dict[str, Curve]


def protocol(split: int) -> dict:
    return {"corpus": "hmdb51", "split": split, "stride": 4, "holdout": False, "fraction": 1.0}


def calibration_summary(lock: dict) -> dict:
    """Save actual training residuals. Per-frame splitting can only add 24 tokens at a time."""
    grids: list[list[dict]] = []
    lengths: dict[str, list[float]] = {}
    for h in lock["heads"]:
        path: Path = Path(h["calibration"])
        if digest(path) != lock["sha256"][path.as_posix()]:
            raise ValueError(f"Calibration changed after fitting at {path}")
        meta: dict = read(path)
        if meta["phase"] != "fit" or meta["protocol"] != lock["protocol"] or len(set(meta["calibration_ids"])) != 512:
            raise ValueError(f"Invalid fitting-only calibration at {path}")
        grid: list[dict] = meta["grid"]
        if tuple(b["tau"] for b in grid) != TAUS or (grids and grids[0] != grid):
            raise ValueError(f"Expected the same seven RLT points within a split at {path}")
        grids.append(grid)
        if h["method"] == "perframe":
            lengths[h["name"]] = [CONTROL_FLOOR + 24 * b["k"] for b in grid]
        elif h["method"] == "splitv":
            knobs: list[dict] = meta["knobs"][Path(h["policy"]).stem]
            lengths[h["name"]] = [k["fraction"] * TOKENS for k in knobs]
    targets: list[float] = [b["fraction"] * TOKENS for b in grids[0]]
    return {"split": lock["protocol"]["split"], "target_tokens": targets, "achieved_tokens": lengths,
            "residual_tokens": {key: [a - b for a, b in zip(v, targets, strict=True)] for key, v in lengths.items()}}


def residual_audit(calibration: list[dict], eligible: list[int]) -> dict[str, dict[str, float]]:
    """Separate the 392-token floor from residual errors on the declared comparison points."""
    result: dict[str, dict[str, float]] = {}
    for method in ("splitv", *CONTROLS):
        indices: list[int] = eligible if method in CONTROLS else list(range(len(TAUS)))
        values: Curve = np.array([row["residual_tokens"][f"{method}_s{s}"] for row in calibration for s in SEEDS])
        result[method] = {"max_abs_tokens_all_points": float(np.abs(values).max()),
                          "max_abs_tokens_compared": float(np.abs(values[:, indices]).max()),
                          "mean_signed_tokens_compared": float(values[:, indices].mean())}
    return result


def camera_code(stem: str) -> str:
    """Original HMDB51 filename metadata, counted from the right to allow underscores in titles."""
    fields: list[str] = stem.rsplit("_", 6)
    if len(fields) != 7 or fields[-5] not in ("cm", "nm"):
        raise ValueError(f"Unrecognized original camera-motion code in {stem}")
    return fields[-5]


def load_split(folder: Path, split: int) -> Predictions:
    meta: dict = read(folder / "joint.json")
    if (meta["phase"] != "final" or meta["protocol"] != protocol(split) or meta["n"] != TEST_SIZE
            or tuple(row["tau"] for row in meta["grid"]) != TAUS
            or meta["lock_sha256"] != digest(folder / "locked.json")):
        raise ValueError(f"Expected complete locked HMDB51 split {split} at {folder}")
    accuracy: dict[str, Curve] = {}
    tokens: dict[str, Curve] = {}
    costs: dict[str, Curve] = {}
    with np.load(folder / "joint.npz") as z:
        ids, labels = z["ids"], z["labels"]
        if (ids.shape != (TEST_SIZE,) or len(set(ids)) != TEST_SIZE
                or len(set(meta["calibration_ids"])) != 512 or set(ids).intersection(meta["calibration_ids"])):
            raise ValueError(f"Missing, repeated or leaked clips in {folder}")
        if labels.shape != (TEST_SIZE,) or not np.array_equal(np.bincount(labels), np.full(CLASSES, 30)):
            raise ValueError(f"Expected 30 videos in each of 51 classes in {folder}")
        for method in METHODS:
            suffixes: list[str] = [""] if method == "full" else [f"/t{i}" for i in range(len(TAUS))]
            shape = (len(SEEDS), len(suffixes))
            accuracy[method] = np.empty((*shape, TEST_SIZE), dtype=float)
            tokens[method] = np.empty((*shape, TEST_SIZE), dtype=float)
            costs[method] = np.empty(shape, dtype=float)
            for seed in SEEDS:
                for j, suffix in enumerate(suffixes):
                    key: str = f"{method}_s{seed}{suffix}"
                    pred, length, correct = z[key + "__pred"], z[key + "__tokens"], z[key + "__correct"]
                    if (pred.shape != labels.shape or pred.min() < 0 or pred.max() >= CLASSES
                            or not np.array_equal(correct, pred == labels)):
                        raise ValueError(f"Invalid paired predictions for {key} in {folder}")
                    lower: int = TOKENS if method == "full" else CONTROL_FLOOR if method in CONTROLS else 1
                    if length.shape != labels.shape or length.min() < lower or length.max() > TOKENS:
                        raise ValueError(f"Invalid token counts for {key} in {folder}")
                    setting: dict = meta["settings"][key]
                    if not np.isclose(setting["accuracy"], correct.mean()) or not np.isclose(setting["tokens"], length.mean()):
                        raise ValueError(f"Summary mismatch for {key} in {folder}")
                    accuracy[method][seed, j] = correct
                    tokens[method][seed, j] = length
                    costs[method][seed, j] = setting["gflops"]
    return Predictions(ids, labels, accuracy, tokens, costs)


def combine(parts: list[Predictions]) -> Predictions:
    ids: Identifiers = np.stack([p.ids for p in parts])
    labels: NDArray[np.int64] = np.stack([p.labels for p in parts])
    order = np.argsort(ids, axis=None)
    if np.any((np.diff(labels.ravel()[order]) != 0) & (ids.ravel()[order][1:] == ids.ravel()[order][:-1])):
        raise ValueError("A repeated HMDB51 video has conflicting class labels across official splits")
    return Predictions(ids, labels, {k: np.stack([p.accuracy[k] for p in parts]) for k in METHODS},
                       {k: np.stack([p.tokens[k] for p in parts]) for k in METHODS},
                       {k: np.stack([p.gflops[k] for p in parts]) for k in METHODS})


def metrics(data: Predictions, eligible: list[int]) -> dict[str, Curve]:
    """One value per split and clip. Keep comparisons paired before resampling any videos."""
    columns: dict[str, Curve] = {}
    for method in METHODS:
        accuracy: Curve = data.accuracy[method] * 100
        for i in range(accuracy.shape[2]):
            columns[f"{method}/t{i}"] = accuracy[:, :, i].mean(1)
    for control in ("rlt", *CONTROLS):
        indices: list[int] = eligible if control in CONTROLS else list(range(len(TAUS)))
        deltas: Curve = 100 * (data.accuracy["splitv"] - data.accuracy[control])
        reduced: Curve = deltas[:, :, indices, :].mean(2)
        columns[f"vs_{control}"] = reduced.mean(1)
        for seed in SEEDS:
            columns[f"vs_{control}/s{seed}"] = reduced[:, seed]
        for i in indices:
            columns[f"vs_{control}/t{i}"] = deltas[:, :, i].mean(1)
    return columns


def interval(mean: float, draws: Curve) -> Gap:
    lo, hi = np.percentile(draws, (2.5, 97.5))
    return Gap(mean=float(mean), lo=float(lo), hi=float(hi))


def clustered(ids: Identifiers, valid: Mask, columns: dict[str, Curve], seed: int) -> tuple[dict[str, Gap], Curve]:
    """Draw each unique video as a block, carrying its occurrence in every split into that replicate.

    Split means are normalized separately, even for groups of unequal size. Seeds and thresholds
    stay nested within videos. The returned replicate vector is the seven-point lead against RLT.
    """
    unique: Identifiers = np.unique(ids[valid])
    if not len(unique) or not valid.any(1).all():
        raise ValueError("A camera group is missing in at least one split")
    all_values: Curve = np.stack(list(columns.values()), axis=-1)
    per_split: list[Curve] = [v[m] for v, m in zip(all_values, valid, strict=True)]
    indices = [np.searchsorted(unique, row[m]) for row, m in zip(ids, valid, strict=True)]
    means: Curve = np.mean([values.mean(0) for values in per_split], axis=0)
    rng = np.random.default_rng(seed)
    draws: Curve = np.zeros((2000, len(columns)), dtype=float)
    n: int = len(unique)
    for first in range(0, len(draws), 40):
        selected = rng.integers(0, n, size=(40, n)) + np.arange(40)[:, None] * n
        weights: Curve = np.bincount(selected.ravel(), minlength=40 * n).reshape(40, n).astype(float)
        for idx, values in zip(indices, per_split, strict=True):
            w: Curve = weights[:, idx]
            denominator: Curve = w.sum(1, keepdims=True)
            if not np.all(denominator > 0):
                raise ValueError("A bootstrap draw has no observations for a split")
            draws[first:first + 40] += (w @ values) / denominator / len(per_split)
    estimates: dict[str, Gap] = {key: interval(means[j], draws[:, j]) for j, key in enumerate(columns)}
    return estimates, draws[:, list(columns).index("vs_rlt")]


def split_means(values: Curve, valid: Mask) -> Curve:
    """Mean over selected videos within each split, preserving seed and operating point axes."""
    return np.stack([row[..., mask].mean(-1) for row, mask in zip(values, valid, strict=True)])


def describe_group(data: Predictions, valid: Mask, eligible: list[int],
                   columns: dict[str, Curve], seed: int) -> tuple[dict, Curve]:
    estimates, draws = clustered(data.ids, valid, columns, seed)
    accuracy: dict[str, Curve] = {k: 100 * split_means(a, valid) for k, a in data.accuracy.items()}
    tokens: dict[str, Curve] = {k: split_means(a, valid) for k, a in data.tokens.items()}
    comparisons: dict[str, dict] = {}
    for control in ("rlt", *CONTROLS):
        indices: list[int] = eligible if control in CONTROLS else list(range(len(TAUS)))
        gap: Curve = (accuracy["splitv"] - accuracy[control])[:, :, indices].mean(2)
        ref: float = float(accuracy[control][:, :, indices].mean())
        retained: float = float(tokens["splitv"][:, :, indices].mean())
        baseline: float = float(tokens[control][:, :, indices].mean())
        comparisons[f"vs_{control}"] = {
            "tau": [TAUS[i] for i in indices], "gap_pp": estimates[f"vs_{control}"],
            "seed_gaps_pp": [estimates[f"vs_{control}/s{s}"] for s in SEEDS],
            "by_split_pp": gap.mean(1).tolist(), "split_seed_pp": gap.tolist(),
            "relative_gain_pct": float(100 * gap.mean() / ref) if ref else None,
            "splitv_tokens": retained, "control_tokens": baseline, "token_change_pct": 100 * (retained / baseline - 1)}
    curve: list[dict] = []
    for j, tau in enumerate(TAUS):
        row: dict = {"tau": tau, "control_eligible": j in eligible}
        for method in COMPRESSED:
            kept: float = float(tokens[method][:, :, j].mean())
            row[method] = {"top1_pct": estimates[f"{method}/t{j}"], "tokens": kept,
                           "reduction_pct": 100 * (1 - kept / TOKENS),
                           "seed_pct": accuracy[method][:, :, j].mean(0).tolist(),
                           "split_seed_pct": accuracy[method][:, :, j].tolist(),
                           "split_seed_tokens": tokens[method][:, :, j].tolist()}
        for control in ("rlt", *CONTROLS):
            if control == "rlt" or j in eligible:
                row[f"vs_{control}_pp"] = estimates[f"vs_{control}/t{j}"]
        curve.append(row)
    return {"n": int(valid.sum()), "unique_videos": int(len(np.unique(data.ids[valid]))),
            "split_counts": valid.sum(1).tolist(), "full": {"top1_pct": estimates["full/t0"],
            "split_seed_pct": accuracy["full"][:, :, 0].tolist()}, "curve": curve, **comparisons}, draws


def final_results(out: Path) -> None:
    lock: dict = read(out / "analysis_lock.json")
    data: Predictions = combine([load_split(out / f"split{split}", split) for split in SPLITS])
    eligible: list[int] = lock["control_indices"]
    columns: dict[str, Curve] = metrics(data, eligible)
    moving: Mask = np.array([[camera_code(str(stem)) == "cm" for stem in row] for row in data.ids])
    pooled, _ = describe_group(data, np.ones_like(moving), eligible, columns, 0)
    still, draws_nm = describe_group(data, ~moving, eligible, columns, 1)
    motion, draws_cm = describe_group(data, moving, eligible, columns, 2)
    difference: float = motion["vs_rlt"]["gap_pp"]["mean"] - still["vs_rlt"]["gap_pp"]["mean"]
    camera: dict = {"groups": {"still": still, "moving": motion},
                    "moving_minus_still_pp": interval(difference, draws_cm - draws_nm),
                    "codes": {"cm": "moving", "nm": "still"},
                    "interpretation": "Original video labels. Class composition and realized token spend can differ."}
    counts = np.unique(data.ids, return_counts=True)[1]
    result: dict = {**pooled, "dataset": "hmdb51", "splits": list(SPLITS), "seeds": list(SEEDS),
                    "repeated_videos": int((counts > 1).sum()), "camera": camera,
                    "split_overlap": [[int(np.intersect1d(a, b).size) for b in data.ids] for a in data.ids],
                    "gflops_by_point": {m: v.mean((0, 1)).tolist() for m, v in data.gflops.items()},
                    "calibration": lock["by_split"], "analysis_lock_sha256": digest(out / "analysis_lock.json"),
                    "calibration_audit": residual_audit(lock["by_split"], eligible),
                    "budget_note": "RLT uses all seven thresholds. Per-frame and no-reuse comparisons exclude "
                                   "targets below 392 tokens on any split's fitting subset. Inspect the retained "
                                   "tokens and calibration residuals. Per-frame counts are quantized in steps of 24.",
                    "bootstrap": "2,000 paired unique-video resamples. Preserve repeated split occurrences and "
                                 "average splits equally. Seeds 0, 1 and 2 for pooled, still and moving estimates. "
                                 "Intervals condition on these fitted models and fixed official splits."}
    frozen_json(out / "results.json", result)
    print(json.dumps({"hmdb51": pooled["vs_rlt"]["gap_pp"], "moving_minus_still_pp": camera["moving_minus_still_pp"]}))
