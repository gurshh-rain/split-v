"""Serialize matched timing jobs after all 15 batch-64 evaluations have passed the saved-file audit."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .batch64_series import verify_sources
from .batch64_stats import BASE
from .job import digest, record
from .rapid_train import UNITS
from .series import completed


def main() -> None:
    verify_sources()
    subprocess.run([sys.executable,"-m","checks.batch64_stats"],check=True)
    subprocess.run([sys.executable,"-m","checks.camera_audit","batch64"],check=True)
    src = Path("checks/batch64_timing.py")
    key = digest(src)
    total = 0
    for case,seed in UNITS:
        name = f"batch64/{case}/seed{seed}/matched"
        if digest(src)!=key:
            raise ValueError("Timing script changed during the study")
        if not (BASE/case/f"seed{seed}/matched.json").exists():
            record(name,"checks.batch64_timing",[case,str(seed)])
        info = completed(name)
        if info["source_sha256"][src.as_posix()]!=key or info["peak"][-1]["validated"]!=(84 if case=="ssv2" else 147):
            raise ValueError(f"Unexpected timing records in {name}")
        total += info["peak"][-1]["validated"]
    if total!=2016:
        raise ValueError(f"Expected 2016 timing records, got {total}")
    print(json.dumps({"validated":total,"complete":True}))


if __name__=="__main__":
    main()
