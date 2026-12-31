"""Short end-to-end fitting checks on the training/development partitions. Never load the test set."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .job import ROOT, record
from .series import RECIPES, completed, evaluate, verify_reproduction

OUT = ROOT / "integration"
PREFIX = ["--holdout", "--amp", "--device", "cuda", "--limit", "32", "--workers", "0", "--eval-clips", "8",
          "--seed", "0", "--out", OUT.as_posix()]
BB = OUT / "backbone.pt"


def fit(name: str, module: str, options: list[str]) -> None:
    path: str = "integration/" + name
    args: list[str] = [*PREFIX, "--name", name + ".pt", *options]
    if (OUT / (name + ".json")).exists():
        if completed(path)["argv"][2:] != [module, *args]:
            raise ValueError(f"Changed smoke protocol for {name}")
    else:
        record(path, module, args)


def verify_frozen(path: Path) -> None:
    a = torch.load(BB, map_location="cpu", weights_only=True)["model"]
    b = torch.load(path, map_location="cpu", weights_only=True)["model"]
    for key in a:
        if key.startswith(("patch.", "zero_mlp.", "agg.", "blocks.0.")) and not torch.equal(a[key], b[key]):
            raise ValueError(f"Selector input parameter changed: {key} in {path}")
    if torch.equal(a["blocks.1.qkv.weight"], b["blocks.1.qkv.weight"]):
        raise ValueError(f"Failed to update unfrozen block of {path}")


def main() -> None:
    verify_reproduction()
    completed("stage0/splitv_cuda_test")
    fit("backbone", "splitv.train_video", ["--bs", "4", "--accum", "2", "--epochs", "1", "--warmup", "2"])
    for name, module, opts in (("frame", "splitv.train_video_policy", []),
                               ("policy", "splitv.train_splitv", RECIPES["D"])):
        fit(name, module, ["--backbone", BB.as_posix(), "--bs", "8", "--ws-epochs", "1", "--rl-epochs", "1", *opts])
    temporal: Path = OUT / "policy.pt"
    frame: Path = OUT / "frame.pt"
    ev: Path = evaluate(OUT, "dev", BB, [temporal], [frame], "dev",
                        ["--holdout", "--calib-clips", "16", "--limit", "8", "--bs", "4", "--workers", "0", "--compute"])
    grid: str = ev.with_suffix(".json").as_posix()
    for name, selector in (("rlt", None), ("random", temporal), ("perframe", frame), ("splitv", temporal)):
        args: list[str] = ["--init", BB.as_posix(), "--bs", "4", "--epochs", "1", "--warmup", "2",
                           "--budget-grid", grid, "--masks", name]
        if selector:
            args.extend(["--selector", selector.as_posix()])
        fit(name, "splitv.train_video", args)
        verify_frozen(OUT / (name + ".pt"))
    fit("teacher", "splitv.train_splitv",
        ["--backbone", (OUT / "splitv.pt").as_posix(), "--teacher", BB.as_posix(),
         "--bs", "8", "--ws-epochs", "1", "--rl-epochs", "1", *RECIPES["D"]])
    print(json.dumps({"status": "pass", "masks": 4, "teacher": True, "test_clips": 0}))


if __name__ == "__main__":
    main()
