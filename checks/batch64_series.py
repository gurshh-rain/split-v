"""Verify the archived design before each full evaluation in the independent batch-64 extension."""

from __future__ import annotations

import json
from pathlib import Path

from .job import ROOT, digest, record
from .rapid_train import UNITS
from .series import completed, read


def verify_sources() -> None:
    frozen = read(ROOT/"rapid/sources.json")
    original = frozen["splitv/rapid_pack.py"]
    if digest(ROOT/"sources"/f"{original}.py")!=original:
        raise ValueError("Missing historical packer snapshot")
    extension = read(ROOT/"batch64/extension.json")
    for path,sha in (frozen | extension).items():
        if digest(Path(path))!=sha:
            raise ValueError(f"Source changed since batch 32 at {path}")


def main() -> None:
    for case,seed in UNITS:
        verify_sources()
        name = f"batch64/{case}/seed{seed}/full"
        if not (ROOT/(name+".json")).exists():
            record(name,"checks.batch64_eval",[case,str(seed)])
        job = completed(name)
        path = (ROOT/name).parent/"accuracy.npz"
        if job["peak"][-1]["sha256"] != digest(path) or job["source_sha256"]["checks/batch64_eval.py"] != digest(Path("checks/batch64_eval.py")):
            raise ValueError(f"Batch-64 archive failed verification at {path}")
    print(json.dumps({"complete":True,"evaluated":len(UNITS)}))


if __name__=="__main__":
    main()
