"""Run locked full-accuracy passes before interleaved RTX 5070 timings on the same inputs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .job import ROOT, digest
from .rapid_train import UNITS, run_job, verify
from .series import completed, read, verify_reproduction

RAW = ROOT / "rapid"


def lock_inputs() -> None:
    paths = [RAW / "design.json", *Path("splitv").glob("*.py"), Path("checks/parallel_load.ps1"),
             *Path("checks").glob("lean_*.py"), *Path("checks").glob("rapid_*.py"),
             Path("checks/job.py"), Path("checks/parallel_timing.py"), Path("checks/parallel.py"),
             *(RAW/case/f"seed{seed}/locked.json" for case,seed in UNITS)]
    hashes = {p.as_posix():digest(p) for p in paths}
    file = RAW / "sources.json"
    if not file.exists():
        with file.open("x",encoding="utf-8") as f:
            json.dump(hashes,f,indent=2)
    if read(file) != hashes:
        raise ValueError("Review changed study sources before evaluating")


def analyze(module: str) -> None:
    subprocess.run([sys.executable,"-m",module],check=True)


def main() -> None:
    print(json.dumps({"pid":os.getpid(),"stage":"verification"}),flush=True)
    verify_reproduction()
    for case,seed in UNITS:
        completed(f"rapid/{case}/seed{seed}/fit")
        verify(case,seed)
    for cohort in ("ucf101","hmdb51_1","ssv2"):
        gate = completed(f"rapid/gate_{cohort}")
        if gate["peak"][-1]["passed"] != cohort:
            raise ValueError(f"Training-only preflight result missing for {cohort}")
        for k,sha in gate["source_sha256"].items():
            if k.startswith("splitv/") or k in ("checks/rapid_infer.py","checks/rapid_gate.py","checks/rapid_timing.py"):
                if digest(Path(k)) != sha:
                    raise ValueError(f"Stale GPU checks for {k}")
    ordered = sorted(UNITS,key=lambda item:("ucf101","hmdb51_1","hmdb51_2","hmdb51_3","ssv2").index(item[0]))
    for case,seed in ordered:
        lock_inputs()
        run_job(case,seed,"test","checks.rapid_eval")
        meta = completed(f"rapid/{case}/seed{seed}/test")
        output = RAW / case / f"seed{seed}/accuracy.npz"
        if meta["peak"][-1]["sha256"] != digest(output):
            raise ValueError(f"Unexpected full evaluation archive at {output}")
        if seed==2:
            analyze("checks.rapid_stats")
    for case,seed in UNITS:
        lock_inputs()
        run_job(case,seed,"matched","checks.rapid_timing")
        identity = RAW / case / f"seed{seed}/timing_pairs.csv"
        if not identity.is_file():
            raise FileNotFoundError(identity)
        if seed==2 or (case,seed) in (("ucf101",0),("ssv2",0)):
            analyze("checks.rapid_summary")
    lock_inputs()
    print(json.dumps({"complete":True}),flush=True)


if __name__ == "__main__":
    main()
