"""Stage 3. Run development, freeze, refit and final in sequence, from the repository root."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np

from .job import ROOT, digest, record
from .reproduction import TAUS, Curve, bootstrap
from .selection import curve, decision, paired, verify_dev
from .series import (ARCH, DEV, RECIPES, SEEDS, completed, evaluate, frame, read, splitv, train,
                     verify_reproduction)

STAGE2 = ROOT / "stage2"
STAGE3 = ROOT / "stage3"
FINAL = STAGE3 / "final"
ARMS = ("splitv", "rlt", "perframe", "random")


class Choice(NamedTuple):
    recipe: str
    architecture: str


class Head(NamedTuple):
    """An inference rule attached to a specific trained backbone and fitting-only calibration JSON."""

    name: str
    backbone: Path
    calibration: Path
    policy: Path | None
    method: Literal["full", "rlt", "splitv", "perframe"]


def frozen_json(path: Path, data: dict) -> None:
    """A repeated command may reuse an identical lock but must never replace a previous result."""
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Existing lock or result differs at {path}")
        return
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def freeze_joint(out: Path, models: list[Head], phase: Literal["dev", "final"]) -> None:
    """Lock every calibration and checkpoint before allowing the joint evaluation to read any labels."""
    if not models or len({m.name for m in models}) != len(models):
        raise ValueError("A nonempty set of uniquely named heads is required")
    inputs: set[Path] = {path for m in models for path in (m.backbone, m.calibration, m.policy) if path}
    hashes: dict[str, str] = {path.as_posix(): digest(path) for path in sorted(inputs)}
    reference: dict = read(models[0].calibration)
    protocol: dict = reference["protocol"]
    if phase == "final" and (protocol["fraction"] != 1 or
                             protocol["holdout"] != (protocol["corpus"] == "ssv2")):
        raise ValueError(f"Invalid final training population: {protocol}")
    if phase == "dev" and not protocol["holdout"]:
        raise ValueError("Development evaluation requires a held-out training population")
    heads: list[dict] = []
    for h in models:
        if not h.name.isidentifier() or (h.policy is None) != (h.method in ("rlt", "full")):
            raise ValueError(f"Invalid head {h}")
        source: dict = read(h.calibration)
        if source["phase"] != "fit" or source["compute_targets"] or any(
                source[k] != reference[k] for k in ("protocol", "calibration_ids", "grid")):
            raise ValueError(f"Expected a common fitting-only token calibration at {h.calibration}")
        meta: dict = completed(h.calibration.relative_to(ROOT).with_suffix("").as_posix() + "-eval")
        for path in (h.backbone, h.policy):
            if path and meta["inputs"].get(str(path)) != hashes[path.as_posix()]:
                raise ValueError(f"Calibration {h.calibration} does not match {path}")
        if h.policy:
            temporal: bool = h.policy.stem in source["knobs"]
            if temporal != (h.method == "splitv") or h.policy.stem not in source["parameters"]:
                raise ValueError(f"Policy type or calibration mismatch for {h.name}")
        heads.append({k: v.as_posix() if isinstance(v, Path) else v for k, v in h._asdict().items()})
    out.mkdir(parents=True, exist_ok=True)
    frozen_json(out / "locked.json", {"phase": phase, "protocol": protocol, "heads": heads,
                                       "sha256": hashes, "bs": 16, "workers": 8, "seed": 0})


def run_joint(out: Path) -> None:
    """Run the locked models in one pass, or load the completed evaluation without repeating it."""
    verify_reproduction()
    lock: Path = out / "locked.json"
    name: str = (out.relative_to(ROOT) / "joint-eval").as_posix()
    if not (out / "joint-eval.json").exists():
        record(name, "checks.adapt_analysis", ["--lock", lock.as_posix()])
    meta: dict = completed(name)
    if meta["inputs"].get(str(lock)) != digest(lock) or not (out / "joint.npz").is_file():
        raise ValueError(f"Joint evaluation does not match the lock at {lock}")
    if read(out / "joint.json")["lock_sha256"] != digest(lock):
        raise ValueError(f"Joint results do not match the lock at {lock}")


def adapt(out: Path, backbone: Path, grid: Path, selector: Path | None, method: str, seed: int,
          architecture: str, extra: list[str]) -> Path:
    """One epoch with the same generator seed, effective batch and frozen prefix in every arm."""
    if method not in ARMS or (selector is None) != (method == "rlt") or architecture not in ARCH:
        raise ValueError(f"Incompatible adaptation: {method}, {selector}, {architecture}")
    blocks: str = "4" if architecture == "feat4" else "1"
    options: list[str] = ["--init", backbone.as_posix(), "--masks", method, "--budget-grid", grid.as_posix(),
                          "--epochs", "1", "--bs", "4", "--accum", "1", "--freeze-blocks", blocks, *extra]
    policy: list[str] = ["--selector", selector.as_posix()] if selector else []
    return train(out, f"backbone_{method}_s{seed}", "splitv.train_video", seed, options + policy)


def choice() -> Choice:
    recipe: str = read(DEV / "decision.json")["recipe"]
    arch: dict = read(STAGE2 / "decision.json")
    kind: str = arch["architecture"]
    if recipe not in RECIPES or kind not in ARCH or (kind != "base" and kind not in arch["passed"]):
        raise ValueError(f"Unverified Stage 1 or 2 selection: {recipe}, {kind}")
    return Choice(recipe, kind)


def initial_policy(config: Choice, seed: int) -> Path:
    if config.architecture == "base":
        return DEV / f"{config.recipe}_s{seed}.pt"
    return STAGE2 / f"{config.architecture}_s{seed}.pt"


def tune(out: Path, method: str, base: Path, grid: Path, temporal: Path, spatial: Path,
         seed: int, config: Choice, extra: list[str]) -> tuple[Path, Path | None]:
    selector: Path | None = {"rlt": None, "perframe": spatial, "splitv": temporal, "random": temporal}[method]
    bb: Path = adapt(out, base, grid, selector, method, seed, config.architecture, extra)
    name: str = f"policy_{method}_s{seed}"
    if method == "rlt":
        return bb, None
    if method == "perframe":
        return bb, frame(out, name, bb, seed, extra)
    teacher: list[str] = ["--teacher", base.as_posix()] if config.recipe == "D" else []
    return bb, splitv(out, name, bb, seed, config.recipe, config.architecture, extra + teacher)


def development() -> None:
    config: Choice = choice()
    base: Path = DEV / "backbone.pt"
    completed("stage1/backbone")
    verify_dev([folder / f"{stem}_s{s}" for folder, stem in ((DEV, "recipes"), (STAGE2, "arch")) for s in SEEDS])
    for s in SEEDS:
        temporal: Path = initial_policy(config, s)
        spatial: Path = DEV / f"frame_s{s}.pt"
        grid: Path = STAGE2 / f"arch_s{s}.json"
        for checkpoint in (temporal, spatial):
            completed(checkpoint.relative_to(ROOT).with_suffix("").as_posix())
        for method in ARMS:
            bb, policy = tune(STAGE3, method, base, grid, temporal, spatial, s, config, ["--holdout"])
            evaluate(STAGE3, f"dev_{method}_s{s}", bb,
                     [policy] if policy and method != "perframe" else [],
                     [policy] if policy and method == "perframe" else [], "dev", ["--holdout"])


def selection_hashes() -> dict[str, str]:
    return {p.as_posix(): digest(p) for p in (DEV / "decision.json", STAGE2 / "decision.json")}


def refit_protocol() -> dict:
    return {"decision_sha256": digest(STAGE3 / "decision.json"), "seeds": list(SEEDS), "backbone_seed": 0,
            "recipe_options": RECIPES[choice().recipe], "architecture_options": ARCH[choice().architecture],
            "training_split": 1, "training_size": 9537, "epochs": 3, "tau": list(TAUS)}


def mean_accuracy(scores: Curve) -> dict:
    return {"mean": float(scores.mean() * 100), "by_seed": (scores.mean((1, 2)) * 100).tolist(),
            "by_threshold": (scores.mean((0, 2)) * 100).tolist()}


def freeze() -> None:
    """Compare lead growth against equally tuned RLT, then lock the UCF101 recipe before refitting."""
    config: Choice = choice()
    original: list[Path] = [STAGE2 / f"arch_s{s}" for s in SEEDS]
    spatial: list[Path] = [DEV / f"recipes_s{s}" for s in SEEDS]
    paths: dict[str, list[Path]] = {m: [STAGE3 / f"dev_{m}_s{s}" for s in SEEDS] for m in ARMS}
    files: list[Path] = original + spatial + [p for arm in paths.values() for p in arm]
    verify_dev(files)
    reference: dict = read(original[0].with_suffix(".json"))
    for p in files:
        completed(p.relative_to(ROOT).as_posix() + "-eval")
        meta: dict = read(p.with_suffix(".json"))
        if any(meta[k] != reference[k] for k in ("protocol", "calibration_ids", "grid")):
            raise ValueError(f"Development calibration inputs differ at {p}")
    before: dict[str, Curve] = {
        "splitv": np.stack([curve(p, initial_policy(config, s).stem, "t") for s, p in enumerate(original)]),
        "rlt": np.stack([curve(p, "rlt", "t") for p in original]),
        "perframe": np.stack([curve(p, f"frame_s{s}", "t") for s, p in enumerate(spatial)])}
    after: dict[str, Curve] = {
        m: np.stack([curve(p, "rlt" if m == "rlt" else f"policy_{m}_s{s}", "t") for s, p in enumerate(paths[m])])
        for m in ARMS}
    old_gap: Curve = before["splitv"] - before["rlt"]
    new_gap: Curve = after["splitv"] - after["rlt"]
    growth: dict = paired(new_gap - old_gap)
    passed: bool = all(v["mean"] >= 0.3 for v in growth["by_seed"])
    result: dict = {**config._asdict(), "adapt": passed, "passed": passed, "stages_sha256": selection_hashes(),
                    "seeds": list(SEEDS), "tau": list(TAUS), "adaptation_epochs": 1,
                    "before_pct": {k: mean_accuracy(v) for k, v in before.items()},
                    "after_pct": {k: mean_accuracy(v) for k, v in after.items()},
                    "change_pp": {k: paired(v - before["splitv" if k == "random" else k]) for k, v in after.items()},
                    "old_lead_pp": paired(old_gap), "new_lead_pp": paired(new_gap), "lead_growth_pp": growth,
                    "splitv_vs_shuffled_pp": paired(after["splitv"] - after["random"]),
                    "shuffled_vs_rlt_pp": paired(after["random"] - after["rlt"]),
                    "perframe_note": "Compare within method. Per-frame top-k has a 392-token minimum and discrete steps."}
    decision(STAGE3, result)


def refit() -> None:
    """Fit on the full training split. No final examples are accessible to fitting or calibration."""
    locked: dict = read(STAGE3 / "decision.json")
    config: Choice = choice()
    if locked["stages_sha256"] != selection_hashes() or config != Choice(locked["recipe"], locked["architecture"]):
        raise ValueError("Earlier stage selection changed after the Stage 3 decision")
    FINAL.mkdir(parents=True, exist_ok=True)
    frozen_json(FINAL / "recipe.json", refit_protocol())
    base: Path = train(FINAL, "backbone", "splitv.train_video", 0,
                       ["--masks", "random", "--bs", "4", "--accum", "1", "--epochs", "3"])
    temporal: list[Path] = [splitv(FINAL, f"initial_splitv_s{s}", base, s, *config, []) for s in SEEDS]
    spatial: list[Path] = [frame(FINAL, f"initial_perframe_s{s}", base, s, []) for s in SEEDS]
    grid: Path = evaluate(FINAL, "fit", base, temporal, spatial, "fit", ["--limit", "16"]).with_suffix(".json")
    heads: list[Head] = [Head("full", base, grid, None, "full")]
    if locked["adapt"]:
        for s in SEEDS:
            for method in ("splitv", "perframe", "rlt"):
                bb, policy = tune(FINAL, method, base, grid, temporal[s], spatial[s], s, config, [])
                fit: Path = evaluate(FINAL, f"fit_{method}_s{s}", bb,
                                     [policy] if policy and method == "splitv" else [],
                                     [policy] if policy and method == "perframe" else [],
                                     "fit", ["--limit", "16"])
                heads.append(Head(f"{method}_s{s}", bb, fit.with_suffix(".json"), policy, method))
    else:
        heads.append(Head("rlt", base, grid, None, "rlt"))
        for s in SEEDS:
            heads.append(Head(f"splitv_s{s}", base, grid, temporal[s], "splitv"))
            heads.append(Head(f"perframe_s{s}", base, grid, spatial[s], "perframe"))
    freeze_joint(FINAL, heads, "final")


def final() -> None:
    """Run the locked joint loader once, then derive all final contrasts from saved paired predictions."""
    locked: dict = read(STAGE3 / "decision.json")
    if locked["stages_sha256"] != selection_hashes() or read(FINAL / "recipe.json") != refit_protocol():
        raise ValueError("Earlier selections or training configuration changed after refitting")
    run_joint(FINAL)
    prefix: Path = FINAL / "joint"
    meta: dict = read(prefix.with_suffix(".json"))
    if meta["phase"] != "final" or meta["n"] != 3783 or meta["protocol"]["corpus"] != "ucf101":
        raise ValueError("Expected the complete locked UCF101 test set")
    scores: dict[str, Curve] = {
        m: np.stack([curve(prefix, "rlt" if m == "rlt" and not locked["adapt"] else f"{m}_s{s}", "t")
                     for s in SEEDS]) for m in ("rlt", "splitv", "perframe")}
    gaps: Curve = (scores["splitv"] - scores["rlt"]) * 100
    lead: dict = {"pooled": bootstrap(gaps.mean((0, 1))), "by_seed": [bootstrap(row.mean(0)) for row in gaps],
                  "by_threshold": [bootstrap(row.mean(0)) for row in gaps.transpose(1, 0, 2)]}
    result: dict = {"decision_sha256": digest(STAGE3 / "decision.json"), "lock_sha256": meta["lock_sha256"],
                    "n": meta["n"], "seeds": list(SEEDS), "tau": list(TAUS), "adapt": locked["adapt"],
                    "recipe": locked["recipe"], "architecture": locked["architecture"],
                    "full_pct": meta["settings"]["full"]["accuracy"] * 100,
                    "accuracy_pct": {k: mean_accuracy(v) for k, v in scores.items()}, "lead_pp": lead,
                    "rlt_backbones": len(SEEDS) if locked["adapt"] else 1,
                    "relative_to_rlt_pct": lead["pooled"]["mean"] / float(scores["rlt"].mean())}
    frozen_json(FINAL / "results.json", result)
    print(json.dumps({"results": str(FINAL / "results.json"), "lead_pp": lead["pooled"]}))


def main() -> None:
    steps = {"development": development, "freeze": freeze, "refit": refit, "final": final}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=steps)
    args = parser.parse_args()
    verify_reproduction()
    steps[args.step]()


if __name__ == "__main__":
    main()
