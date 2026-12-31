"""Stage 4. Run check, pilot, fit and final in order, or use python -m checks.transfer run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np

from splitv.budgets import SS_FRACTIONS
from splitv.video_vit import N_FULL

from .adapt_series import (FINAL, STAGE3, Choice, Head, adapt, choice, freeze_joint, frozen_json, run_joint,
                           selection_hashes)
from .job import ROOT, digest, record
from .series import SEEDS, completed, evaluate, frame, read, splitv, train, verify_reproduction
from .transfer_analysis import development_results, final_results, pilot_results

STAGE4 = ROOT / "stage4"
PILOT = STAGE4 / "pilot"
FULL_DEV = STAGE4 / "full_dev"
FULL = STAGE4 / "full"
FIT_ARGS = ["--holdout", "--limit", "16", "--calib-clips", "512"]
Method = Literal["rlt", "perframe", "splitv", "noreuse"]


class Recipe(NamedTuple):
    policy: Choice
    adapt: bool


def recorded(path: Path, module: str, args: list[str]) -> None:
    name: str = path.relative_to(ROOT).as_posix()
    if not path.with_suffix(".json").exists():
        record(name, module, args)
    if completed(name)["argv"][2:] != [module, *args]:
        raise ValueError(f"A different run already exists at {path}")


def check() -> None:
    """One centre view of every SSv2 development clip before any local SSv2 training."""
    verify_reproduction()
    prefix: Path = STAGE4 / "pretrained"
    recorded(STAGE4 / "pretrained-eval", "splitv.study_eval",
             ["--pretrained-ssv2", "--phase", "dev", "--holdout", "--workers", "8", "--output", prefix.as_posix()])
    meta: dict = read(prefix.with_suffix(".json"))
    if (meta["phase"] != "dev" or meta["protocol"]["corpus"] != "ssv2" or meta["n"] != 1740 or
            meta["grid"] or meta["calibration_ids"] or set(meta["settings"]) != {"full"}):
        raise ValueError("Expected only the pretrained SSv2 model on held-out training clips")
    with np.load(prefix.with_suffix(".npz")) as z:
        if (len(set(z["ids"])) != 1740 or not np.all(np.bincount(z["labels"], minlength=174) == 10)
                or not np.all(z["full__tokens"] == N_FULL)
                or not np.array_equal(z["full__correct"], z["full__pred"] == z["labels"])):
            raise ValueError("Invalid SSv2 checkpoint predictions, tokens or class counts")
        top1: float = float(100 * z["full__correct"].mean())
    print(json.dumps({"pretrained_development_top1_pct": top1, "clips": 1740}))


def locked_recipe() -> Recipe:
    """Use only UCF101 development decisions. The UCF101 final score never enters selection."""
    verify_reproduction()
    current: Choice = choice()
    decision: dict = read(STAGE3 / "decision.json")
    result: dict = read(FINAL / "results.json")
    if (result["decision_sha256"] != digest(STAGE3 / "decision.json") or result["n"] != 3783
            or current != Choice(decision["recipe"], decision["architecture"])
            or decision["stages_sha256"] != selection_hashes() or decision["adapt"] != decision["passed"]):
        raise ValueError("Stage 3 is incomplete or its frozen recipe has changed")
    check()
    sources = [STAGE3 / "decision.json", FINAL / "results.json", STAGE4 / "pretrained.npz",
               Path("records/ssv2.json"), Path("data/raw/ssv2/labels/train.json"), Path("data/raw/ssv2/labels/labels.json")]
    frozen_json(STAGE4 / "recipe.json", {
        **current._asdict(), "adapt": decision["adapt"], "targets": list(SS_FRACTIONS),
        "seeds": list(SEEDS), "pilot_fraction": 0.2, "pilot_seed": 0, "calibration_clips": 512,
        "camera_training_clips": 1000, "camera_sampling_seed": 1234,
        "inputs": {p.as_posix(): digest(p) for p in sources}})
    return Recipe(current, decision["adapt"])


def data_options(fraction: float) -> list[str]:
    return ["--dataset", "ssv2", "--holdout", "--fraction", str(fraction)]


def adjusted(out: Path, name: Method, base: Path, selector: Path | None, source: Path, seed: int,
             recipe: Recipe, fraction: float) -> Head:
    """Tune every competing method for the same duration when the UCF101 adaptation gate passed."""
    method = "splitv" if name == "noreuse" else name
    folder: Path = out / name
    bb: Path = adapt(folder, base, source, selector, method, seed, recipe.policy.architecture, data_options(fraction))
    policy: Path | None = None
    temporal: list[Path] = []
    spatial: list[Path] = []
    stem: str = f"{name}_s{seed}"
    if method == "perframe":
        policy = frame(folder, stem, bb, seed, ["--holdout"])
        spatial = [policy]
    elif method == "splitv":
        options: list[str] = ["--holdout"]
        if name == "noreuse":
            options.append("--no-reuse")
        if recipe.policy.recipe == "D":
            options.extend(["--teacher", base.as_posix()])
        policy = splitv(folder, stem, bb, seed, *recipe.policy, options)
        temporal = [policy]
    fitted: Path = evaluate(folder, f"fit_s{seed}", bb, temporal, spatial, "fit", FIT_ARGS)
    return Head(stem, bb, fitted.with_suffix(".json"), policy, method)


def fit_seed(out: Path, seed: int, recipe: Recipe, fraction: float) -> list[Head]:
    suffix: str = f"_s{seed}"
    base: Path = train(out, "backbone" + suffix, "splitv.train_video", seed,
                       [*data_options(fraction), "--masks", "random", "--epochs", "3", "--bs", "4", "--accum", "1"])
    pf: Path = frame(out, "perframe" + suffix, base, seed, ["--holdout"])
    sv: Path = splitv(out, "splitv" + suffix, base, seed, *recipe.policy, ["--holdout"])
    nr: Path = splitv(out, "noreuse" + suffix, base, seed, *recipe.policy, ["--holdout", "--no-reuse"])
    grid: Path = evaluate(out, "fit" + suffix, base, [sv, nr], [pf], "fit", FIT_ARGS).with_suffix(".json")
    heads = [Head("full" + suffix, base, grid, None, "full")]
    selectors: dict[Method, Path | None] = {"rlt": None, "perframe": pf, "splitv": sv, "noreuse": nr}
    for name, policy in selectors.items():
        if recipe.adapt:
            heads.append(adjusted(out, name, base, policy, grid, seed, recipe, fraction))
        else:
            heads.append(Head(name + suffix, base, grid, policy, "splitv" if name == "noreuse" else name))
    return heads


def motion(folder: Path, task: Literal["thresholds", "views"], fraction: float) -> None:
    recorded(folder / f"motion_{task}-job", "splitv.study_motion",
             [task, "--folder", folder.as_posix(), "--fraction", str(fraction), "--workers", "4"])


def lock_motion(folder: Path) -> None:
    files = (STAGE4 / "recipe.json", folder / "locked.json", folder / "motion_train.npz")
    frozen_json(folder / "analysis_lock.json", {p.as_posix(): digest(p) for p in files})


def pilot() -> None:
    recipe: Recipe = locked_recipe()
    heads: list[Head] = fit_seed(PILOT, 0, recipe, 0.2)
    freeze_joint(PILOT, heads, "dev")
    motion(PILOT, "thresholds", 0.2)
    lock_motion(PILOT)
    run_joint(PILOT)
    motion(PILOT, "views", 0.2)
    pilot_results(PILOT)
    print(json.dumps({"pilot_development_gap_pp": read(PILOT / "results.json")["gap_pp"]}))


def fit() -> None:
    """Fit all seeds and lock final inference before the full-versus-pilot development comparison."""
    recipe: Recipe = locked_recipe()
    lock_motion(PILOT)
    pilot_summary = read(PILOT / "results.json")
    if (pilot_summary["seeds"] != [0] or pilot_summary["phase"] != "dev"
            or pilot_summary["n"] != 1740 or pilot_summary["fraction"] != 0.2):
        raise ValueError("An intact single-seed SSv2 development pilot is required")
    heads = [head for s in SEEDS for head in fit_seed(FULL, s, recipe, 1.0)]
    freeze_joint(FULL, heads, "final")
    motion(FULL, "thresholds", 1.0)
    lock_motion(FULL)
    freeze_joint(FULL_DEV, heads, "dev")
    run_joint(FULL_DEV)
    development_results(FULL_DEV, PILOT)


def final() -> None:
    """One joint official validation pass. A repeat invocation reads the existing predictions."""
    locked_recipe()
    if not (FULL / "analysis_lock.json").is_file():
        raise FileNotFoundError("Complete SSv2 fitting and freeze the camera thresholds before validation")
    lock_motion(FULL)
    dev = read(FULL_DEV / "results.json")
    active = read(FULL / "locked.json")
    if dev["seeds"] != list(SEEDS) or dev["phase"] != "dev" or dev["n"] != 1740:
        raise ValueError("Missing full-data development comparison")
    if active["phase"] != "final" or {**active, "phase": "dev"} != read(FULL_DEV / "locked.json"):
        raise ValueError("The final SSv2 model set diverges from the locked development comparison")
    run_joint(FULL)
    motion(FULL, "views", 1.0)
    final_results(FULL)


def run() -> None:
    pilot()
    fit()
    final()


def main() -> None:
    tasks = {"check": check, "pilot": pilot, "fit": fit, "final": final, "run": run}
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=tasks)
    args = ap.parse_args()
    tasks[args.step]()


if __name__ == "__main__":
    main()
