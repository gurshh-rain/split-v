"""Run each training-only distillation once and verify every fit against its inputs."""

from __future__ import annotations

import json
from pathlib import Path

from .job import ROOT, digest, record
from .lean_data import CASES
from .series import SEEDS, completed, read, verify_reproduction

CASES_BY_SPEED = ("ucf101", "hmdb51_1", "ssv2", "hmdb51_2", "hmdb51_3")
UNITS = tuple((case, seed) for seed in SEEDS for case in CASES_BY_SPEED)


def run_job(case: str, seed: int, step: str, module: str) -> None:
    stem = f"rapid/{case}/seed{seed}/{step}"
    args = [case, str(seed)]
    if not (ROOT / (stem + ".json")).exists():
        record(stem, module, args)
    info = completed(stem)
    code = module.replace(".", "/") + ".py"
    if info["argv"][2:] != [module, *args] or digest(Path(code)) != info["source_sha256"][code]:
        raise ValueError(f"Unexpected command or code in {stem}")


def verify(case: str, seed: int) -> None:
    path = ROOT / f"rapid/{case}/seed{seed}/locked.json"
    lock = read(path)
    if (lock["case"], lock["seed"]) != (case, seed):
        raise ValueError(f"Mismatched fit at {path}")
    for file, sha in lock["sha256"].items():
        if digest(Path(file)) != sha:
            raise ValueError(f"Changed fit dependency {file} in {path}")


def main() -> None:
    verify_reproduction()
    completed("rapid/probe1")
    if set(CASES_BY_SPEED) != set(CASES) or len(UNITS) != 15:
        raise ValueError("Inconsistent training order")
    for case, seed in UNITS:
        run_job(case, seed, "fit", "checks.rapid_fit")
        verify(case, seed)
        print(json.dumps({"fit_checked": case, "seed": seed}), flush=True)
    print(json.dumps({"fits_complete": len(UNITS)}))


if __name__ == "__main__":
    main()
