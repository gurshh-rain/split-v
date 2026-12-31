"""Sequential experiment commands. Start a stage only after verifying its prerequisites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .job import ROOT, digest, record

ORIG = Path("runs/phase2_ucf101")
DEV = ROOT / "stage1"
COMMON = ["--device", "cuda", "--amp", "--workers", "8"]
RECIPES = {"A": ["--reward", "ce", "--ws-tau", "0.1", "--ent-coef", "0.01"],
           "B": ["--reward", "ce", "--ws-tau", "0.1", "--ent-coef", "0.001"],
           "D": ["--reward", "kl", "--ws-tau", "0.2", "--ent-coef", "0.001"]}
ARCH = {"base": [], "wide": ["--width", "256"], "feat4": ["--feat-blocks", "4"],
        "roll8": ["--rollouts", "8"]}
SEEDS = (0, 1, 2)


def read(path: Path) -> dict:
    return json.loads(path.read_text("utf-8-sig"))


def verify_reproduction() -> None:
    if read(ROOT / "stage0/stage0-eval.json")["exit_code"] or not read(ROOT / "stage0/gate.json")["pass"]:
        raise RuntimeError("Stop. Stage 0 requires investigation.")


def completed(name: str) -> dict:
    meta: dict = read(ROOT / (name + ".json"))
    if meta.get("exit_code") != 0 or "outputs" not in meta:
        raise RuntimeError(f"Missing completion record for {name}")
    for path, sha256 in meta["outputs"].items():
        if digest(Path(path)) != sha256:
            raise ValueError(f"Checkpoint changed since {name}: {path}")
    return meta


def train(out: Path, stem: str, module: str, seed: int, options: list[str]) -> Path:
    verify_reproduction()
    name: str = (out.relative_to(ROOT) / stem).as_posix()
    path: Path = out / (stem + ".pt")
    args: list[str] = [*COMMON, "--seed", str(seed), "--out", out.as_posix(), "--name", path.name, *options]
    if (ROOT / (name + ".json")).exists():
        meta: dict = completed(name)
        if meta["argv"][2:] != [module, *args] or str(path) not in meta["outputs"]:
            raise ValueError(f"Existing experiment differs at {path}")
        return path
    if path.exists():
        raise FileExistsError(path)
    record(name, module, args)
    completed(name)
    return path


def splitv(out: Path, stem: str, backbone: Path, seed: int, recipe: str, architecture: str, extra: list[str]) -> Path:
    return train(out, stem, "splitv.train_splitv", seed,
                 ["--backbone", backbone.as_posix(), "--rho", "0.4", *RECIPES[recipe], *ARCH[architecture], *extra])


def frame(out: Path, stem: str, backbone: Path, seed: int, extra: list[str]) -> Path:
    return train(out, stem, "splitv.train_video_policy", seed,
                 ["--backbone", backbone.as_posix(), "--rho", "0.4", "--feat-blocks", "1", *extra])


def evaluate(out: Path, stem: str, backbone: Path, temporal: list[Path], spatial: list[Path],
             phase: str, extra: list[str]) -> Path:
    prefix: Path = out / stem
    name: str = prefix.relative_to(ROOT).as_posix() + "-eval"
    # The 512 + 16 fitting-only clips decode faster than spawning two Windows pools.
    workers: list[str] = [] if "--workers" in extra else ["--workers", "0" if phase == "fit" else "8"]
    args: list[str] = ["--phase", phase, "--backbone", backbone.as_posix(), "--output", prefix.as_posix(),
                       *workers, *extra]
    if temporal:
        args.extend(["--splitv", *(p.as_posix() for p in temporal)])
    if spatial:
        args.extend(["--perframe", *(p.as_posix() for p in spatial)])
    if (ROOT / (name + ".json")).exists():
        meta: dict = completed(name)
        if meta["argv"][2:] != ["splitv.study_eval", *args]:
            raise ValueError(f"Evaluation changed at {prefix}")
    else:
        record(name, "splitv.study_eval", args)
    if not prefix.with_suffix(".npz").is_file() or not prefix.with_suffix(".json").is_file():
        raise FileNotFoundError(f"Missing results for {prefix}")
    return prefix


def port() -> None:
    splitv(ROOT / "stage0", "splitv_cuda_test", ORIG / "backbone.pt", 0, "D", "base", [])


def development() -> None:
    completed("stage0/splitv_cuda_test")
    backbone: Path = train(DEV, "backbone", "splitv.train_video", 0,
                           ["--holdout", "--masks", "random", "--bs", "4", "--accum", "1", "--epochs", "3"])
    spatial: list[Path] = []
    temporal: list[Path] = []
    for s in SEEDS:
        spatial.append(frame(DEV, f"frame_s{s}", backbone, s, ["--holdout"]))
        for recipe in RECIPES:
            temporal.append(splitv(DEV, f"{recipe}_s{s}", backbone, s, recipe, "base", ["--holdout"]))
        evaluate(DEV, f"recipes_s{s}", backbone, temporal[-3:], spatial[-1:], "dev", ["--holdout"])


def architecture() -> None:
    choice: str = read(DEV / "decision.json")["recipe"]
    out: Path = ROOT / "stage2"
    backbone: Path = DEV / "backbone.pt"
    for s in SEEDS:
        base: Path = splitv(DEV, f"{choice}_s{s}", backbone, s, choice, "base", ["--holdout"])
        variants: list[Path] = [splitv(out, f"{kind}_s{s}", backbone, s, choice, kind, ["--holdout"])
                                for kind in ARCH if kind != "base"]
        evaluate(out, f"arch_s{s}", backbone, [base, *variants], [], "dev", ["--holdout", "--compute"])


def main() -> None:
    stages = {"port": port, "development": development, "architecture": architecture}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    args = parser.parse_args()
    verify_reproduction()
    stages[args.stage]()


if __name__ == "__main__":
    main()
