"""Repeat complete affected blocks; leave the original trial data and inference settings untouched."""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from splitv.cuda_benchmark import utilization
from splitv.video_data import Normalizer

from .benchmark_analysis import Row, write_table
from .lean_data import spec
from .lean_timing import measure, record, trial_path
from .parallel import DEVICE
from .parallel_timing import observe_load
from .rapid_infer import build, methods
from .rapid_stats import OUT, SOURCE
from .rapid_summary import METRICS, csv_rows, identity, summarize
from .rapid_timing import check, cohort, decode, direct, schedule, staged
from .series import read

Block = tuple[int, int, int]


def affected() -> dict[tuple[str, int], set[Block]]:
    groups: dict[tuple[str,int],set[Block]] = defaultdict(set)
    rows = csv_rows(OUT/"trial_load.csv")
    if len(rows)!=6048:
        raise ValueError("Repeat scheduling requires the complete primary study")
    for row in rows:
        cpu = float(row["cpu_median_pct"])
        other = float(row["other_engine_median_pct"])
        if cpu>40 or other>5 or not (math.isfinite(cpu) and math.isfinite(other)):
            case,seed,index,bs,_,repeat = identity(row)
            groups[case,seed].add((bs,index,repeat))
    return groups


@torch.no_grad()
def replay(case: str, seed: int, blocks: set[Block]) -> None:
    s = spec(case,seed)
    study = cohort(s)
    dest = SOURCE/"sensitivity"/case/f"seed{seed}"
    for sub in ("timing","actions"):
        (dest/sub).mkdir(parents=True,exist_ok=True)
    extra = study._replace(folder=dest)
    pixels = decode(study)
    engine = build(s)
    plans = {bs:{(m.index,m.name):m for m in methods(engine,bs)} for bs in {b for b,_,_ in blocks}}
    norm = Normalizer(DEVICE)
    load = dest/f"engine_{time.time_ns()}_{os.getpid()}.csv"
    with observe_load(load), utilization() as gpu:
        for p in schedule(study):
            if (p.bs,p.index,p.repeat) not in blocks:
                continue
            path = trial_path(extra,p)
            original = read(trial_path(study,p))
            check(study,p,original)
            if path.exists():
                row = read(path)
            else:
                m = plans[p.bs][p.index,p.name]
                order = (direct,staged) if (p.index+p.repeat+seed)%2 else (staged,direct)
                runs = {step:measure(engine.model,m,pixels,p.bs,norm,step,gpu) for step in order}
                row = record(extra,p,load,runs[direct],runs[staged])
                tmp = path.with_suffix(".tmp")
                with tmp.open("x",encoding="utf-8") as f:
                    json.dump(row,f,allow_nan=False)
                tmp.rename(path)
            for key in ("predictions","lengths","mask_sha256","labels","ids","warmup_ids","tau",
                        "fraction","accuracy_sha256","source_sha256","staged_predictions","staged_lengths"):
                if row[key]!=original[key]:
                    raise ValueError(f"Replay disagreement in {key} at {path}")
            print(json.dumps({"case":case,"seed":seed,**p._asdict(),"ms_clip":row["ms_clip"]}))


def analyze(paths: list[Path]) -> None:
    readings: dict[Path,np.ndarray] = {}
    trials = {identity(r):r for r in csv_rows(OUT/"trials.csv")}
    audit: list[Row] = []
    for path in paths:
        row = read(path)
        key = identity(row)
        before = trials[key]
        file = path.parent.parent/row["load_file"]
        if file not in readings:
            readings[file] = np.loadtxt(file,delimiter=",",skiprows=1,ndmin=2)
        data = readings[file]
        w = data[(data[:,0]>=row["start_ns"]/1e6)&(data[:,0]<=row["end_ns"]/1e6)]
        cpu = w[w[:,5]>=0,5]
        audit.append({**{k:row[k] for k in ("case","seed","index","bs","name","repeat")},
                      "original_ms":before["ms_clip"],"repeat_ms":row["ms_clip"],"samples":len(w),
                      "cpu_median_pct":float(np.median(cpu)) if len(cpu) else math.nan,
                      "other_median_pct":float(np.median(w[:,2])) if len(w) else math.nan})
        trials[key] = {**before,**{k:str(row[k]) for k in METRICS}}
    if audit:
        write_table(OUT/"supplemental.csv",audit)
        _,rows = summarize(list(trials.values()),OUT)
        write_table(OUT/"sensitivity.csv",rows)


def main() -> None:
    jobs = affected()
    for (case,seed),blocks in jobs.items():
        replay(case,seed,blocks)
    paths = sorted((SOURCE/"sensitivity").glob("*/seed?/timing/*.json"))
    if len(paths)!=sum(map(len,jobs.values()))*7:
        raise ValueError("Missing or duplicate supplemental timing blocks")
    analyze(paths)
    print(json.dumps({"supplemental_trials":len(paths),"blocks":len(paths)//7}))


if __name__ == "__main__":
    main()
