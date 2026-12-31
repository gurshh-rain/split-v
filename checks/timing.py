"""Stage 5 execution. Check the original checkpoint and per-segment isolation before any trial."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .job import ROOT, digest, record
from .series import ORIG, completed, read, verify_reproduction

OUT = ROOT / "stage5"
PARITY = OUT / "parity.json"
ORIGINAL = ORIG / "backbone.pt"
SV = ORIG / "splitv_rho0.4_kl.pt"
COMMON = ["--original", ORIG.as_posix(), "--calibration", (ROOT / "stage0/eval_cuda_repro.json").as_posix(),
          "--parity", PARITY.as_posix(), "--workers", "8"]


def verify_original() -> None:
    verify_reproduction()
    completed("stage0/splitv_cuda_test")
    manifest: list[dict[str, str]] = json.loads(Path("records/m5-inputs.json").read_text("utf-8-sig"))
    for item in manifest:
        if digest(ORIG / item["name"]) != item["sha256"]:
            raise ValueError(f"Changed original input {item['name']}")


def parity() -> None:
    record("stage5/check", "checks.packed", ["--backbone", ORIGINAL.as_posix(), "--policy", SV.as_posix(),
                                            "--out", PARITY.as_posix()])


def verify_parity() -> None:
    meta: dict = completed("stage5/check")
    for name in ("splitv/packed.py", "splitv/video_vit.py", "checks/packed.py"):
        if digest(Path(name)) != meta["source_sha256"][name]:
            raise RuntimeError(f"Rerun the parity check after changing {name}")
    if not read(PARITY):
        raise ValueError("No packed parity results")


def benchmark() -> None:
    verify_parity()
    record("stage5/timing", "splitv.cuda_benchmark", [*COMMON, "--output", (OUT / "trials.jsonl").as_posix()])


def profile() -> None:
    verify_parity()
    record("stage5/profile", "splitv.attention_profile", [*COMMON, "--output", (OUT / "attention.jsonl").as_posix()])


def main() -> None:
    tasks = {"parity": parity, "benchmark": benchmark, "profile": profile}
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=tasks)
    args = ap.parse_args()
    verify_original()
    tasks[args.step]()


if __name__ == "__main__":
    main()
