"""Transfer the frozen UCF101 recipe to all three official HMDB51 splits.

From the repository root after Stage 3, run `python -m checks.hmdb_series fit` and then
`python -m checks.hmdb_series final`. The combined command is `python -m checks.hmdb_series run`.
The fit step locks all nine training runs and their training-only calibrations before any testing.
See plans/5070_test_plan.pdf for the original-camera dataset and equal-tuning requirements.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal, NamedTuple

from .adapt_series import (STAGE3, Choice, Head, adapt, choice, freeze_joint, frozen_json, run_joint,
                           selection_hashes)
from .hmdb_analysis import (CLASSES, CONTROL_FLOOR, METHODS, SPLITS, TOKENS, calibration_summary,
                            final_results, protocol)
from .job import ROOT, digest
from .reproduction import TAUS
from .series import ARCH, RECIPES, SEEDS, evaluate, frame, read, splitv, train, verify_reproduction

HMDB = ROOT / "hmdb51"
INPUTS = Path("data/raw/hmdb51")
FIT_ARGS = ["--limit", "16", "--calib-clips", "512"]
Method = Literal["rlt", "perframe", "splitv", "noreuse"]


class Recipe(NamedTuple):
    policy: Choice
    adapt: bool


def configuration() -> dict:
    """Only development decisions enter this protocol. No UCF101 or HMDB51 test score is read."""
    verify_reproduction()
    selected: Choice = choice()
    path: Path = STAGE3 / "decision.json"
    decision: dict = read(path)
    if (decision["stages_sha256"] != selection_hashes() or decision["adapt"] != decision["passed"]
            or selected != Choice(decision["recipe"], decision["architecture"])):
        raise ValueError(f"Stage 3 choice inconsistent with earlier development decisions in {path}")
    manifest: Path = Path("records/hmdb51.json")
    source: dict = read(manifest)
    if (source["classes"] != CLASSES or source["video_files"] != 6766
            or source["length_table_sha256"] != digest(INPUTS / "frames.json")):
        raise ValueError("Verify HMDB51 intake and frame counts before starting training")
    return {**selected._asdict(), "adapt": decision["adapt"], "recipe_options": RECIPES[selected.recipe],
            "policy_options": ARCH[selected.architecture], "decision_sha256": digest(path),
            "intake_sha256": digest(manifest), "splits": list(SPLITS), "seeds": list(SEEDS),
            "epochs": 3, "adaptation_epochs": 1 if decision["adapt"] else 0,
            "initialization": "MCG-NJU/videomae-small-finetuned-kinetics",
            "calibration_clips": 512, "calibration_seed": 0, "tau": list(TAUS),
            "control_minimum_fraction": CONTROL_FLOOR / TOKENS,
            "primary": "Mean SPLIT-V minus RLT top-1 across seven thresholds, three seeds and three splits",
            "camera": "Moving minus static camera change in the primary lead. Use original cm and nm labels.",
            "bootstrap": "2,000 paired draws clustered on video stem with equal split weights"}


def data_args(split: int) -> list[str]:
    return ["--dataset", "hmdb51", "--split", str(split), "--stride", "4"]


def tune(folder: Path, name: Method, split: int, seed: int, recipe: Recipe, backbone: Path,
         grid: Path, selector: Path | None) -> Head:
    """Each architecture uses its own frozen selector, including the no-reuse ablation."""
    out: Path = folder / name
    method = "splitv" if name == "noreuse" else name
    bb: Path = adapt(out, backbone, grid, selector, method, seed, recipe.policy.architecture, data_args(split))
    stem: str = f"{name}_s{seed}"
    policy: Path | None = None
    temporal: list[Path] = []
    spatial: list[Path] = []
    if method == "perframe":
        policy = frame(out, stem, bb, seed, [])
        spatial = [policy]
    elif method == "splitv":
        options: list[str] = ["--no-reuse"] if name == "noreuse" else []
        teacher: list[str] = ["--teacher", backbone.as_posix()] if recipe.policy.recipe == "D" else []
        policy = splitv(out, stem, bb, seed, *recipe.policy, options + teacher)
        temporal = [policy]
    fit: Path = evaluate(out, f"fit_s{seed}", bb, temporal, spatial, "fit", FIT_ARGS)
    return Head(stem, bb, fit.with_suffix(".json"), policy, method)


def fit_seed(folder: Path, split: int, seed: int, recipe: Recipe) -> list[Head]:
    suffix: str = f"_s{seed}"
    base: Path = train(folder, "backbone" + suffix, "splitv.train_video", seed,
                       [*data_args(split), "--masks", "random", "--epochs", "3", "--bs", "4", "--accum", "1"])
    perframe: Path = frame(folder, "perframe" + suffix, base, seed, [])
    temporal: Path = splitv(folder, "splitv" + suffix, base, seed, *recipe.policy, [])
    noreuse: Path = splitv(folder, "noreuse" + suffix, base, seed, *recipe.policy, ["--no-reuse"])
    grid: Path = evaluate(folder, "fit" + suffix, base, [temporal, noreuse], [perframe],
                          "fit", FIT_ARGS).with_suffix(".json")
    heads: list[Head] = [Head("full" + suffix, base, grid, None, "full")]
    policies: dict[Method, Path | None] = {"rlt": None, "perframe": perframe, "splitv": temporal, "noreuse": noreuse}
    for name, policy in policies.items():
        if recipe.adapt:
            heads.append(tune(folder, name, split, seed, recipe, base, grid, policy))
        else:
            heads.append(Head(name + suffix, base, grid, policy, "splitv" if name == "noreuse" else name))
    return heads


def analysis_lock() -> dict:
    """Determine the attainable common support using only the 512 fitting videos in each split."""
    calibration: list[dict] = []
    hashes: dict[str, str] = {}
    for split in SPLITS:
        path: Path = HMDB / f"split{split}/locked.json"
        lock: dict = read(path)
        expected: set[str] = {f"{method}_s{s}" for method in METHODS for s in SEEDS}
        if (lock["phase"] != "final" or lock["protocol"] != protocol(split)
                or {h["name"] for h in lock["heads"]} != expected or len(lock["heads"]) != len(expected)):
            raise ValueError(f"Missing split-specific classifiers at {path}")
        calibration.append(calibration_summary(lock))
        hashes[path.as_posix()] = digest(path)
    indices: list[int] = [i for i in range(len(TAUS))
                          if all(row["target_tokens"][i] >= CONTROL_FLOOR for row in calibration)]
    if not indices:
        raise ValueError("No common training budget supports the per-frame and no-reuse controls")
    return {"recipe_sha256": digest(HMDB / "recipe.json"), "locks": hashes,
            "control_indices": indices, "by_split": calibration}


def fit() -> None:
    plan: dict = configuration()
    HMDB.mkdir(parents=True, exist_ok=True)
    frozen_json(HMDB / "recipe.json", plan)
    recipe = Recipe(Choice(plan["recipe"], plan["architecture"]), plan["adapt"])
    for split in SPLITS:
        folder: Path = HMDB / f"split{split}"
        heads: list[Head] = [h for seed in SEEDS for h in fit_seed(folder, split, seed, recipe)]
        freeze_joint(folder, heads, "final")
    frozen_json(HMDB / "analysis_lock.json", analysis_lock())


def final() -> None:
    """All split locks must exist and agree with the study design before loading the first test set."""
    if read(HMDB / "recipe.json") != configuration() or read(HMDB / "analysis_lock.json") != analysis_lock():
        raise ValueError("HMDB51 recipe, calibrations or model sets changed after fitting")
    for split in SPLITS:
        run_joint(HMDB / f"split{split}")
    final_results(HMDB)


def run() -> None:
    fit()
    final()


def main() -> None:
    tasks = {"fit": fit, "final": final, "run": run}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=tasks)
    args = parser.parse_args()
    print(json.dumps({"study": "hmdb51", "step": args.step, "out": str(HMDB)}), flush=True)
    tasks[args.step]()


if __name__ == "__main__":
    main()
