"""Paired development decisions with fixed seed and budget correspondence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .job import ROOT
from .reproduction import Curve, bootstrap
from .series import ARCH, DEV, RECIPES, SEEDS, read


def curve(file: Path, model: str, kind: str) -> Curve:
    with np.load(file.with_suffix(".npz")) as z:
        return np.stack([z[f"{model}/{kind}{i}__correct"] for i in range(7)]).astype(float)


def verify_dev(files: list[Path]) -> None:
    with np.load(files[0].with_suffix(".npz")) as z:
        ids: np.ndarray = z["ids"]
        labels: np.ndarray = z["labels"]
    if len(set(ids)) != 1584 or len(set(labels)) != 101:
        raise ValueError("Unexpected UCF101 development sample")
    for p in files:
        meta: dict = read(p.with_suffix(".json"))
        if meta["phase"] != "dev" or not meta["protocol"]["holdout"] or meta["protocol"]["corpus"] != "ucf101":
            raise ValueError(f"Invalid development source {p}")
        if set(ids).intersection(meta["calibration_ids"]):
            raise ValueError(f"Calibration includes development clips in {p}")
        with np.load(p.with_suffix(".npz")) as z:
            if not np.array_equal(ids, z["ids"]) or not np.array_equal(labels, z["labels"]):
                raise ValueError(f"Unpaired clips at {p}")


def paired(delta: Curve) -> dict:
    """Average over seeds and thresholds within each video, then bootstrap paired videos."""
    if delta.shape != (3, 7, 1584):
        raise ValueError(f"Wrong development tensor shape {delta.shape}")
    gap: Curve = delta * 100
    return {"pooled": bootstrap(gap.mean((0, 1))), "by_seed": [bootstrap(v.mean(0)) for v in gap],
            "by_threshold": [bootstrap(v.mean(0)) for v in gap.transpose(1, 0, 2)]}


def decision(folder: Path, result: dict) -> None:
    with (folder / "decision.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k in ("recipe", "architecture", "adapt", "passed")}))


def recipes() -> None:
    files: list[Path] = [DEV / f"recipes_s{s}" for s in SEEDS]
    verify_dev(files)
    reference: Curve = np.stack([curve(p, "rlt", "t") for p in files])
    scores: dict[str, Curve] = {
        key: np.stack([curve(p, f"{key}_s{s}", "t") for s, p in enumerate(files)]) for key in (*RECIPES, "frame")}
    winner: str = max(RECIPES, key=lambda r: (float(scores[r].sum()), r == "D"))
    decision(DEV, {"recipe": winner, "passed": winner == "D", "full_rlt_pct": float(reference.mean() * 100),
                   "versus_rlt": {k: paired(v - reference) for k, v in scores.items() if k in RECIPES},
                   "versus_D": {k: paired(scores[k] - scores["D"]) for k in ("A", "B")},
                   "mean_pct": {k: float(v.mean() * 100) for k, v in scores.items()},
                   "frame_note": "Per-frame SPLIT has a 392-token floor. Compare at its achieved costs."})


def architecture() -> None:
    out: Path = ROOT / "stage2"
    files: list[Path] = [out / f"arch_s{s}" for s in SEEDS]
    verify_dev(files)
    recipe: str = read(DEV / "decision.json")["recipe"]
    scores: dict[str, Curve] = {}
    residuals: dict[str, list[list[float]]] = {}
    for key in ARCH:
        stem: str = recipe if key == "base" else key
        scores[key] = np.stack([curve(p, f"{stem}_s{s}", "g") for s, p in enumerate(files)])
        residuals[key] = []
        for s, p in enumerate(files):
            data: dict = read(p.with_suffix(".json"))
            target: list[float] = data["compute_targets"]
            observed: list[dict] = data["knobs"][f"{stem}_s{s}"][7:]
            residuals[key].append([a["gflops"] - t for a, t in zip(observed, target, strict=True)])
    delta: dict = {k: paired(v - scores["base"]) for k, v in scores.items()}
    passing: list[str] = [k for k, v in delta.items() if v["pooled"]["mean"] >= .3
                          and all(row["mean"] > 0 for row in v["by_seed"])]
    winner: str = max(passing, key=lambda k: delta[k]["pooled"]["mean"]) if passing else "base"
    rlt: Curve = np.stack([curve(p, "rlt", "t") for p in files])
    decision(out, {"architecture": winner, "passed": passing, "vs_base": delta,
                   "vs_rlt": {k: paired(v - rlt) for k, v in scores.items()},
                   "mean_pct": {k: float(v.mean() * 100) for k, v in scores.items()},
                   "calibration_residual_gflops": residuals})


def main() -> None:
    tasks = {"recipes": recipes, "architecture": architecture}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tasks)
    args = parser.parse_args()
    tasks[args.stage]()


if __name__ == "__main__":
    main()
