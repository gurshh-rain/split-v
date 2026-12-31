"""Replay every method in load-flagged batch-64 blocks once, preserving the primary data."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from splitv.common import seed_all
from splitv.cuda_benchmark import utilization
from splitv.video_data import Normalizer

from .batch64_audit import EXPECTED, flagged, summarize
from .batch64_eval import BS
from .batch64_stats import BASE, OUT
from .batch64_timing import measure, plan, schedule
from .benchmark_analysis import Row, write_table
from .job import record as run_job
from .lean_data import CASES, batches, spec
from .lean_stats import SEEDS
from .lean_timing import Point, Record, Study, record, trial_path
from .parallel import DEVICE
from .parallel_timing import observe_load
from .rapid_infer import FAMILIES, build, methods
from .rapid_summary import IDENTITY, METRICS, csv_rows, identity, telemetry, validate_times
from .rapid_timing import direct, staged
from .rapid_train import UNITS
from .series import completed, read

EXTRA = BASE/"sensitivity"
Key = tuple[str,int,int,int]


def blocks() -> set[Key]:
    rows = csv_rows(OUT/"trial_load.csv")
    if len(rows)!=EXPECTED or len({identity(r) for r in rows})!=EXPECTED:
        raise ValueError("Complete the primary timing audit before assessing load")
    return {(r["case"],int(r["seed"]),int(r["index"]),int(r["repeat"])) for r in rows if flagged(r)}


def affected(case: str, seed: int, count: int, selected: set[Key]) -> list[Point]:
    return [p for p in schedule(seed,count) if (case,seed,p.index,p.repeat) in selected]


def validate(study: Study, p: Point, row: Record, file: Path, previous: int) -> None:
    orig = read(trial_path(study,p))
    for key in (*IDENTITY,"n","predictions","lengths","mask_sha256","staged_predictions","staged_lengths",
                "ids","labels","warmup_ids","tau","fraction","source_sha256","accuracy_sha256"):
        if orig[key]!=row[key]:
            raise ValueError(f"Supplemental trial differs in {key} at {file}")
    validate_times(row,file,previous)


@torch.no_grad()
def replay(case: str, seed: int) -> None:
    s = spec(case,seed)
    seed_all(seed)
    study,clips = plan(s)
    dest = EXTRA/case/f"seed{seed}"
    for sub in ("actions","timing"):
        (dest/sub).mkdir(parents=True,exist_ok=True)
    extra = study._replace(folder=dest)
    points = affected(case,seed,len(s.taus),blocks())
    if not points:
        raise ValueError(f"No affected trials in {dest}")
    frames = torch.empty((len(clips),16,224,224,3),dtype=torch.uint8)
    n = 0
    for x,_,_ in batches(s,clips,16,4):
        frames[n:n+len(x)].copy_(x)
        n += len(x)
    if n!=len(clips):
        raise ValueError(f"Decoded {n} of {len(clips)} clips")
    warm = [Path(path).stem for path,_ in clips[:2*BS]]
    engine = build(s)
    grid = {(m.index,m.name):m for m in methods(engine,BS)}
    norm = Normalizer(DEVICE)
    log = dest/f"engine_{time.time_ns()}_{os.getpid()}.csv"
    end = 0
    with observe_load(log),utilization() as gpu:
        for p in points:
            file = trial_path(extra,p)
            if file.exists():
                row = read(file)
                validate(study,p,row,file,end)
            else:
                m = grid[p.index,p.name]
                order = (direct,staged) if (p.index+p.repeat+seed)%2 else (staged,direct)
                runs = {step:measure(engine.model,m,frames,norm,step,gpu) for step in order}
                row = {**record(extra,p,log,runs[direct],runs[staged]),"warmup_ids":warm}
                validate(study,p,row,file,end)
                tmp = file.with_suffix(".tmp")
                with tmp.open("x",encoding="utf-8") as stream:
                    json.dump(row,stream,allow_nan=False)
                tmp.rename(file)
            end = int(row["end_ns"])
            print(json.dumps({**p._asdict(),"ms_clip":row["ms_clip"]}),flush=True)
    print(json.dumps({"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"validated":len(points)}))


def analyze(selected: set[Key]) -> None:
    original = {identity(r):r for r in csv_rows(OUT/"trials.csv")}
    observed: list[Row] = []
    for case,seed in UNITS:
        if not any(k[:2]==(case,seed) for k in selected):
            continue
        study,_ = plan(spec(case,seed))
        dest = EXTRA/case/f"seed{seed}"
        points = affected(case,seed,len(study.s.taus),selected)
        if len(list((dest/"timing").glob("*.json")))!=len(points):
            raise ValueError(f"Missing or extra load sensitivity trials in {dest}")
        rows: list[Row] = []
        end = 0
        for p in points:
            file = trial_path(study._replace(folder=dest),p)
            r = read(file)
            validate(study,p,r,file,end)
            end = int(r["end_ns"])
            rows.append({k:r[k] for k in (*IDENTITY,*METRICS,"start_ns","end_ns","load_file")})
        _,windows = telemetry(dest,rows,np.empty((0,7)))
        for row,w in zip(rows,windows,strict=True):
            key = identity(row)
            before = original[key]
            observed.append({**w,"original_ms":before["ms_clip"],"flagged":flagged(w),
                             **{k:row[k] for k in METRICS}})
            original[key] = {**before,**{k:str(row[k]) for k in METRICS}}
    if len(observed)!=len(selected)*len(FAMILIES):
        raise ValueError("Incomplete supplemental blocks")
    if observed:
        write_table(OUT/"supplemental.csv",observed)
        write_table(OUT/"sensitivity.csv",summarize(list(original.values()),OUT,BS))
    print(json.dumps({"blocks":len(selected),"trials":len(observed),"flagged":sum(map(flagged,observed)),
                      "complete":True}))


def main() -> None:
    selected = blocks()
    for case,seed in UNITS:
        n = sum(k[:2]==(case,seed) for k in selected)
        if n:
            name = f"batch64/sensitivity/{case}/seed{seed}/extra"
            if not (EXTRA/case/f"seed{seed}/extra.json").exists():
                run_job(name,"checks.batch64_repeat",[case,str(seed)])
            if completed(name)["peak"][-1]["validated"]!=n*len(FAMILIES):
                raise ValueError(f"Wrong supplemental count in {name}")
    analyze(selected)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case",choices=CASES,nargs="?")
    parser.add_argument("seed",type=int,choices=SEEDS,nargs="?")
    args = parser.parse_args()
    if args.case is None:
        main()
    elif args.seed is None:
        parser.error("A single-case replay requires a seed")
    else:
        replay(args.case,args.seed)
