"""CPU-only analysis of the locked UCF101 predictions. Run python -m checks.ucf_details."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .adapt_series import FINAL, frozen_json
from .job import digest
from .reproduction import REFERENCE, TAUS, Curve, Gap, bootstrap
from .series import SEEDS, read

CAMERA = REFERENCE.parent / "camera_motion.npz"
FIELDS = ("top1_pct", "tokens", "gflops")
N = 3783
Mask = NDArray[np.bool_]
IDs = NDArray[np.str_]


def costs(tokens: Curve, selection: float) -> Curve:
    """NumPy form of video_vit.gflops for ViT-S, validated against every stored setting."""
    d: int = 384
    embed: int = 1568 * 1536 * d + 392 * (1536 * d + 5 * d**2)
    layer: Curve = tokens * (12 * d**2) + 2 * tokens**2 * d
    return 2 * (embed + 12 * layer + 101 * d) / 1e9 + selection


def setting(z: np.lib.npyio.NpzFile, meta: dict, name: str) -> Curve:
    pred, correct, labels = z[name + "__pred"], z[name + "__correct"], z["labels"]
    tok: Curve = z[name + "__tokens"].astype(float)
    if (pred.shape != (meta["n"],) or not np.array_equal(correct, pred == labels) or tok.shape != pred.shape
            or tok.min() < 1 or tok.max() > 1568 or pred.min() < 0 or pred.max() >= 101):
        raise ValueError(f"Invalid paired arrays for {name}")
    g: Curve = costs(tok, meta["selection_gflops"][name.split("/")[0]])
    row: dict = meta["settings"][name]
    values: Curve = np.stack((100.0 * correct, tok, g))
    np.testing.assert_allclose(values.mean(1), [100 * row["accuracy"], row["tokens"], row["gflops"]],
                               atol=1e-8, rtol=1e-10, err_msg=name)
    return values


def camera(ids: IDs, labels: NDArray[np.int64], calibration: list[str]) -> tuple[Curve, Curve, int]:
    with np.load(CAMERA) as z:
        test = np.array([Path(p).stem for p in z["test_paths"]])
        train = np.array([Path(p).stem for p in z["train_paths"]])
        classes = {name.rsplit("_g", 1)[0]: label for name, label in zip(test, z["test_labels"], strict=True)}
        test_sources = {name.rsplit("_c", 1)[0] for name in test}
        if (len(set(ids)) != N or not np.array_equal(ids, test) or not np.array_equal(labels, z["test_labels"])
                or z["test_cam"].shape != (N,) or z["train_cam"].shape != (1000,)
                or len(classes) != 101 or set(classes.values()) != set(range(101))
                or any(classes.get(name.rsplit("_g", 1)[0]) != y
                       for name, y in zip([*test, *train], np.r_[labels, z["train_labels"]], strict=True))
                or len(set(train)) != 1000 or len(set(calibration)) != 512 or len(calibration) != 512
                or any(name.rsplit("_c", 1)[0] in test_sources for name in [*train, *calibration])):
            raise ValueError("UCF101 prediction IDs, labels or training-only camera/calibration sets do not align")
        cuts: Curve = np.nanquantile(z["train_cam"], [1 / 3, 2 / 3])
        if not np.isfinite(cuts).all() or cuts[0] >= cuts[1]:
            raise ValueError("Invalid training-only motion thresholds")
        return z["test_cam"].astype(float), cuts, int((~np.isfinite(z["train_cam"])).sum())


def group_interval(ids: IDs, gap: Curve) -> Gap:
    """Resample whole class/source groups and weight by the resulting clip counts."""
    groups, inv, sizes = np.unique([name.rsplit("_c", 1)[0] for name in ids], return_inverse=True, return_counts=True)
    if len(groups) != 707:
        raise ValueError("Expected 707 UCF101 split-1 source groups")
    draws = np.random.default_rng(0).integers(len(groups), size=(2000, len(groups)))
    totals: Curve = np.bincount(inv, weights=gap)
    lo, hi = np.percentile(totals[draws].sum(1) / sizes[draws].sum(1), (2.5, 97.5))
    return Gap(mean=float(gap.mean()), lo=float(lo), hi=float(hi))


def estimates(values: Curve) -> dict:
    """Input axes are classifier seed, metric and video. Shared resamples preserve all paired decisions."""
    return {key: {**bootstrap(values[:, i].mean(0)), "seeds": values[:, i].mean(1).tolist()}
            for i, key in enumerate(FIELDS)}


def paired(a: Curve, b: Curve) -> dict:
    delta: Curve = a - b
    stats: dict = estimates(delta)
    return {"gap_pp": {k: stats["top1_pct"][k] for k in ("mean", "lo", "hi")},
            "seed_gaps_pp": [bootstrap(v) for v in delta[:, 0]],
            "delta": stats, "splitv_tokens": float(a[:, 1].mean()), "control_tokens": float(b[:, 1].mean()),
            "token_change_pct": float(100 * delta[:, 1].mean() / b[:, 1].mean()),
            "equal_mean_tokens": bool(np.isclose(delta[:, 1].mean(), 0, atol=1e-9))}


def summarize(data: dict[str, Curve], mask: Mask, usable: list[int]) -> dict:
    """Keep the fitted threshold correspondence even if a subgroup spends different token counts."""
    subset: dict[str, Curve] = {key: values[..., mask] for key, values in data.items()}
    average: dict[str, Curve] = {k: v.mean(1) for k, v in subset.items()}
    points: list[dict] = []
    for i, tau in enumerate(TAUS):
        sv: Curve = subset["splitv"][:, i]
        row: dict = {"tau": tau, "perframe_eligible": i in usable,
                     **{k: estimates(v[:, i]) for k, v in subset.items() if k != "full"},
                     "vs_rlt": paired(sv, subset["rlt"][:, i])}
        if i in usable:
            row["vs_perframe"] = paired(sv, subset["perframe"][:, i])
        points.append(row)
    return {"n": int(mask.sum()), "methods": {k: estimates(v) for k, v in average.items()},
            "vs_rlt": paired(average["splitv"], average["rlt"]),
            "vs_perframe": paired(subset["splitv"][:, usable].mean(1), subset["perframe"][:, usable].mean(1)),
            "curve": points}


def camera_summary(data: dict[str, Curve], usable: list[int], gap: Curve, motion: Curve, cuts: Curve) -> dict:
    valid: Mask = np.isfinite(motion)
    masks: dict[str, Mask] = {"still": valid & (motion <= cuts[0]), "moving": valid & (motion >= cuts[1]),
                             "middle": valid & (motion > cuts[0]) & (motion < cuts[1])}
    if not all(mask.any() for mask in masks.values()):
        raise ValueError("Empty camera subgroup with the original training-only cut points")
    a, b = gap[masks["moving"]], gap[masks["still"]]
    rng = np.random.default_rng(0)
    reps: Curve = np.concatenate([a[rng.integers(0, len(a), (50, len(a)))].mean(1) -
                                  b[rng.integers(0, len(b), (50, len(b)))].mean(1) for _ in range(40)])
    lo, hi = np.percentile(reps, (2.5, 97.5))
    return {"groups": {k: {**summarize(data, m, usable), "median_px_step": float(np.median(motion[m]))}
                       for k, m in masks.items()},
            "training_cuts_px_step": cuts.tolist(), "invalid_evaluation_clips": int((~valid).sum()),
            "moving_minus_still_pp": Gap(mean=float(a.mean() - b.mean()), lo=float(lo), hi=float(hi)),
            "warning": "Training-set targets apply to the whole curve. Subgroup spending is unmatched. "
                       "Inspect token differences and account for class mix and imperfect affine motion estimates."}


def main() -> None:
    meta, result = read(FINAL / "joint.json"), read(FINAL / "results.json")
    if (meta["phase"] != "final" or meta["n"] != N or result["n"] != N or tuple(result["seeds"]) != SEEDS
            or meta["protocol"] != {"corpus": "ucf101", "split": 1, "stride": 4, "holdout": False, "fraction": 1.0}
            or tuple(row["tau"] for row in meta["grid"]) != TAUS or tuple(result["tau"]) != TAUS
            or result["lock_sha256"] != meta["lock_sha256"] or meta["lock_sha256"] != digest(FINAL / "locked.json")):
        raise ValueError("Inconsistent final UCF101 protocol, training thresholds or lock")
    usable: list[int] = [i for i, row in enumerate(meta["grid"]) if row["fraction"] >= 0.25]
    if not usable:
        raise ValueError("No UCF101 training targets above the per-frame token floor")
    data: dict[str, Curve] = {}
    with np.load(FINAL / "joint.npz") as z:
        ids = z["ids"]
        motion, cuts, invalid = camera(ids, z["labels"], meta["calibration_ids"])
        data["full"] = setting(z, meta, "full")[None, None, :, :]
        for method in ("rlt", "splitv", "perframe"):
            heads = ["rlt"] if method == "rlt" and not result["adapt"] else [f"{method}_s{s}" for s in SEEDS]
            data[method] = np.array([[setting(z, meta, f"{h}/t{i}") for i in range(len(TAUS))] for h in heads])
    expected_tokens = np.array([392 + 24 * row["k"] for row in meta["grid"]])
    if np.any(data["full"][:, :, 1] != 1568) or np.any(data["perframe"][:, :, 1] != expected_tokens[:, None]):
        raise ValueError("Unexpected full or per-frame token counts for the training grid")
    gap: Curve = (data["splitv"][:, :, 0] - data["rlt"][:, :, 0]).mean((0, 1))
    overall: dict = summarize(data, np.ones(N, dtype=bool), usable)
    for key in ("mean", "lo", "hi"):
        np.testing.assert_allclose(overall["vs_rlt"]["gap_pp"][key], result["lead_pp"]["pooled"][key],
                                   atol=1e-9, rtol=0, err_msg="Primary bootstrap mismatch")
    details: dict = {**overall, "seeds": list(SEEDS), "lock_sha256": meta["lock_sha256"],
                     "grid": meta["grid"], "adapt": result["adapt"],
                     "inputs_sha256": {f.name: digest(f) for f in (FINAL / "joint.json", FINAL / "joint.npz",
                                                                    FINAL / "results.json", CAMERA)},
                     "source_groups": 707, "source_group_gap_pp": group_interval(ids, gap),
                     "primary_verified": True, "perframe_tau": [TAUS[i] for i in usable],
                     "camera": {**camera_summary(data, usable, gap, motion, cuts), "invalid_training_clips": invalid},
                     "inference": "95% intervals from 2,000 paired clip draws with seed 0, conditional on fitted "
                                  "models. The sensitivity interval resamples source "
                                  "groups. Full and unadapted RLT have one shared model. The per-frame comparison "
                                  "excludes training targets below 392 tokens and retains discrete 24-token steps. "
                                  "Method means cover all reported operating points, including floor-limited points."}
    frozen_json(FINAL / "details.json", details)
    print(json.dumps({"output": str(FINAL / "details.json"), "gap_pp": details["vs_rlt"]["gap_pp"],
                      "source_group_gap_pp": details["source_group_gap_pp"]}))


if __name__ == "__main__":
    main()
