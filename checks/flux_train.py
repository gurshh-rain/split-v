"""Run the remaining latency-aware fits after the SSv2 training-only end-to-end pilot."""

from __future__ import annotations

import json
from pathlib import Path

from .flux_fit import BASE
from .job import digest, record
from .rapid_train import UNITS
from .series import completed, read


def verify_fit(case: str, seed: int) -> None:
    rel = f"{case}/seed{seed}"
    job = completed(f"flux/{rel}/fit")
    path = BASE/rel/"locked.json"
    if digest(path)!=job["peak"][-1]["lock"]:
        raise ValueError(f"Different training lock in {rel}")
    for k,v in read(path)["sha256"].items():
        if digest(Path(k))!=v:
            raise ValueError(f"Training input changed at {k}")


def main() -> None:
    pilot = completed("flux/pilot_interleaved")
    if pilot["peak"][-1]["targets"]!=16 or len(read(BASE/"pilot.json")["records"])!=16:
        raise ValueError("SSv2 pilot is incomplete")
    for case,seed in UNITS:
        name = f"{case}/seed{seed}/fit"
        if not (BASE/(name+".json")).exists():
            record("flux/"+name,"checks.flux_fit",[case,str(seed)])
        verify_fit(case,seed)
        print(json.dumps({"verified":case,"seed":seed}),flush=True)
    print(json.dumps({"fitted":len(UNITS),"complete":True}))


if __name__=="__main__":
    main()
