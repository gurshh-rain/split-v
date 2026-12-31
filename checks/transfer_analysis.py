"""SSv2 paired inference. Keep each video's training seeds and operating points together."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple, TypedDict

import numpy as np
from numpy.typing import NDArray

from splitv.budgets import SS_FRACTIONS
from splitv.camera_motion import MAX_PX
from splitv.video_vit import N_FULL

from .adapt_series import frozen_json
from .reproduction import Curve, Gap, bootstrap
from .series import SEEDS, read

COMPRESSED = ("rlt", "perframe", "splitv", "noreuse")
METHODS = ("full", *COMPRESSED)


class Observations(NamedTuple):
    ids: NDArray[np.str_]
    labels: NDArray[np.int64]
    accuracy: dict[str, Curve]
    tokens: dict[str, Curve]


class Effect(TypedDict):
    gap_pp: Gap
    seed_gaps_pp: list[Gap]
    relative_gain_pct: float | None
    token_difference: float
    token_change_pct: float


def load_joint(folder: Path, seeds: tuple[int, ...], phase: str, fraction: float) -> Observations:
    meta = read(folder / "joint.json")
    n: int = {"dev": 1740, "final": 24777}[phase]
    if meta["phase"] != phase or meta["protocol"] != {
            "corpus": "ssv2", "split": 1, "stride": 4, "holdout": True, "fraction": fraction}:
        raise ValueError(f"Wrong SSv2 protocol for {folder}")
    if meta["n"] != n or len(meta["grid"]) != len(SS_FRACTIONS):
        raise ValueError(f"Unexpected SSv2 sample size or budget grid in {folder}")
    if len(set(meta["calibration_ids"])) != 512:
        raise ValueError(f"Expected 512 distinct fitting clips for {folder}")
    accuracy: dict[str, Curve] = {}
    tokens: dict[str, Curve] = {}
    with np.load(folder / "joint.npz") as z:
        ids, labels = z["ids"], z["labels"]
        if ids.shape != (n,) or len(set(ids)) != n or set(ids).intersection(meta["calibration_ids"]):
            raise ValueError(f"Missing, repeated or leaked video IDs in {folder}")
        if labels.shape != (n,) or set(labels) != set(range(174)):
            raise ValueError(f"Unexpected SSv2 labels in {folder}")
        for method in METHODS:
            suffixes = [""] if method == "full" else [f"/t{i}" for i in range(len(SS_FRACTIONS))]
            keys = [[f"{method}_s{s}{suffix}" for suffix in suffixes] for s in seeds]
            for row in keys:
                for key in row:
                    pred, length = z[key + "__pred"], z[key + "__tokens"]
                    if not np.array_equal(z[key + "__correct"], pred == labels) or pred.shape != (n,):
                        raise ValueError(f"Incorrect prediction alignment at {key} in {folder}")
                    if length.shape != (n,) or length.min() < 1 or length.max() > N_FULL:
                        raise ValueError(f"Invalid token counts at {key} in {folder}")
                    if method == "full" and length.min() != N_FULL:
                        raise ValueError(f"Missing all-token baseline in {folder}")
            accuracy[method] = np.array([[z[k + "__correct"] for k in row] for row in keys], dtype=float)
            tokens[method] = np.array([[z[k + "__tokens"] for k in row] for row in keys], dtype=float)
    return Observations(ids, labels, accuracy, tokens)


def effect(a: Curve, b: Curve, tokens_a: Curve, tokens_b: Curve) -> Effect:
    """Input dimensions are seeds, calibrated targets, then videos. Report points and relative changes."""
    if a.shape != b.shape or a.shape != tokens_a.shape or a.shape != tokens_b.shape or a.ndim != 3:
        raise ValueError(f"Unpaired results: {a.shape}, {b.shape}, {tokens_a.shape}, {tokens_b.shape}")
    delta: Curve = 100 * (a - b)
    return Effect(gap_pp=bootstrap(delta.mean((0, 1))),
                  seed_gaps_pp=[bootstrap(d.mean(0)) for d in delta],
                  relative_gain_pct=float(delta.mean() / b.mean()) if b.mean() else None,
                  token_difference=float(tokens_a.mean() - tokens_b.mean()),
                  token_change_pct=float(100 * (tokens_a.mean() / tokens_b.mean() - 1)))


def compare(data: Observations, control: str) -> Effect:
    return effect(data.accuracy["splitv"], data.accuracy[control], data.tokens["splitv"], data.tokens[control])


def describe(acc: Curve, lengths: Curve) -> dict:
    return {"top1_pct": float(100 * acc.mean()), "top1_ci_pct": bootstrap(100 * acc.mean(0)),
            "seed_pct": (100 * acc.mean(1)).tolist(), "tokens": float(lengths.mean()),
            "seed_tokens": lengths.mean(1).tolist(), "reduction_pct": float(100 * (1 - lengths.mean() / N_FULL))}


def point(data: Observations, index: int) -> dict:
    by_method = {k: describe(data.accuracy[k][:, index], data.tokens[k][:, index]) for k in COMPRESSED}
    cropped = Observations(data.ids, data.labels,
                           {k: data.accuracy[k][:, index:index+1] for k in COMPRESSED},
                           {k: data.tokens[k][:, index:index+1] for k in COMPRESSED})
    return {"target": SS_FRACTIONS[index], **by_method,
            "vs_rlt": compare(cropped, "rlt"), "vs_perframe": compare(cropped, "perframe"),
            "vs_noreuse": compare(cropped, "noreuse")}


def movement_contrast(delta: Curve, still: NDArray[np.bool_], moving: NDArray[np.bool_]) -> Gap:
    """Difference in the paired lead across disjoint camera strata. Resample within each stratum."""
    a, b = delta[moving], delta[still]
    rng = np.random.default_rng(0)
    reps: Curve = np.concatenate([a[rng.integers(0, len(a), (50, len(a)))].mean(1) -
                                  b[rng.integers(0, len(b), (50, len(b)))].mean(1) for _ in range(40)])
    lo, hi = np.percentile(reps, (2.5, 97.5))
    return Gap(mean=float(a.mean() - b.mean()), lo=float(lo), hi=float(hi))


def camera_groups(folder: Path, data: Observations) -> dict:
    with np.load(folder / "motion_train.npz") as train, np.load(folder / "motion_views.npz") as view:
        if not np.array_equal(view["ids"], data.ids) or not np.array_equal(view["labels"], data.labels):
            raise ValueError(f"Motion metadata and SSv2 predictions are misaligned in {folder}")
        if len(set(train["ids"])) != 1000 or np.intersect1d(train["ids"], data.ids).size:
            raise ValueError(f"Camera calibration data and evaluation data overlap in {folder}")
        cuts: Curve = np.nanquantile(train["displacement"], [1/3, 2/3])
        if not np.array_equal(cuts, train["cuts"]) or not np.isfinite(cuts).all() or cuts[0] >= cuts[1]:
            raise ValueError(f"Invalid training-only camera thresholds at {folder}")
        cam, pairs = view["displacement"], view["pairs"]
        invalid_train = int((~np.isfinite(train["displacement"])).sum())
    valid: NDArray[np.bool_] = np.isfinite(cam)
    masks = {"still": valid & (cam <= cuts[0]), "middle": valid & (cam > cuts[0]) & (cam < cuts[1]),
             "moving": valid & (cam >= cuts[1])}
    groups: dict[str, dict] = {}
    for key, mask in masks.items():
        if not mask.any():
            raise ValueError(f"No valid clips for {key} in {folder}")
        sub = Observations(data.ids[mask], data.labels[mask],
                           {k: v[:, :, mask] for k, v in data.accuracy.items()},
                           {k: v[:, :, mask] for k, v in data.tokens.items()})
        groups[key] = {"n": int(mask.sum()), "median_px_step": float(np.median(cam[mask])),
                       "mean_pct": {k: float(v.mean() * 100) for k, v in sub.accuracy.items()},
                       "mean_tokens": {k: float(v.mean()) for k, v in sub.tokens.items()},
                       **compare(sub, "rlt"), "vs_noreuse": compare(sub, "noreuse"),
                       "vs_perframe": compare(sub, "perframe"),
                       "by_budget": [{"target": f,
                                      "top1_pct": {k: float(sub.accuracy[k][:, i].mean()*100) for k in COMPRESSED},
                                      "tokens": {k: float(sub.tokens[k][:, i].mean()) for k in COMPRESSED}}
                                     for i, f in enumerate(SS_FRACTIONS)]}
    delta: Curve = 100 * (data.accuracy["splitv"] - data.accuracy["rlt"]).mean((0, 1))
    return {"training_cuts_px_step": cuts.tolist(), "groups": groups,
            "invalid_training_clips": invalid_train, "invalid_evaluation_clips": int((~valid).sum()),
            "failed_pairs": int((~np.isfinite(pairs) | (pairs > MAX_PX)).sum()),
            "moving_minus_still_pp": movement_contrast(delta, masks["still"], masks["moving"]),
            "interpretation": "Global affine motion is a proxy. Group means may differ in class mix and token spend."}


def report(data: Observations, seeds: tuple[int, ...], phase: str) -> dict:
    return {"n": len(data.ids), "phase": phase, "seeds": list(seeds),
            "full": describe(data.accuracy["full"][:, 0], data.tokens["full"][:, 0]),
            **compare(data, "rlt"), "vs_perframe": compare(data, "perframe"),
            "vs_noreuse": compare(data, "noreuse"),
            "curve": [point(data, i) for i in range(len(SS_FRACTIONS))],
            "inference": "Paired video bootstrap, 2,000 draws, seed 0. Conditional on fitted models. "
                         "Subgroups and secondary contrasts are exploratory. Check achieved budgets."}


def pilot_results(folder: Path) -> None:
    data = load_joint(folder, (0,), "dev", 0.2)
    frozen_json(folder / "results.json", {**report(data, (0,), "dev"), "fraction": 0.2,
                                          "camera": camera_groups(folder, data),
                                          "status": "Single-seed development pilot. No confirmatory claim."})


def development_results(folder: Path, pilot_folder: Path) -> None:
    data = load_joint(folder, SEEDS, "dev", 1.0)
    pilot = load_joint(pilot_folder, (0,), "dev", 0.2)
    if not np.array_equal(data.ids, pilot.ids) or not np.array_equal(data.labels, pilot.labels):
        raise ValueError("Pilot and full development comparisons require the same held-out videos")
    paired = {k: effect(data.accuracy[k][:1], pilot.accuracy[k], data.tokens[k][:1], pilot.tokens[k])
              for k in METHODS}
    frozen_json(folder / "results.json", {**report(data, SEEDS, "dev"), "fraction": 1.0,
                                          "full_minus_pilot_seed0": paired,
                                          "status": "Same development videos and seed 0. Calibration pools differ."})


def final_results(folder: Path) -> None:
    data = load_joint(folder, SEEDS, "final", 1.0)
    results = report(data, SEEDS, "final")
    passed: bool = results["gap_pp"]["lo"] > 0.0
    frozen_json(folder / "results.json", {
        **results, "fraction": 1.0, "camera": camera_groups(folder, data), "passed": passed,
        "criterion": "Lower 95% bound of the four-budget lead over RLT exceeds zero",
        "next": "Report the generalization result" if passed else
                "Investigate camera-following reuse on development data before scaling"})
    print(json.dumps({"stage": 4, "passed": passed, "gap_pp": results["gap_pp"]}))
