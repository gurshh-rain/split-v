"""One genuine 64-clip forward per batch, retaining the exact 448 earlier measured identities."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from splitv.common import autocast, seed_all
from splitv.cuda_benchmark import utilization
from splitv.study_data import Item
from splitv.video_data import Normalizer
from splitv.video_vit import MixedVideoViT

from .batch64_eval import BASE, BS, dest
from .batch64_series import verify_sources
from .job import digest
from .lean_data import CASES, Spec, batches, evaluation, spec
from .lean_timing import N, PREFIX, REPEATS, Batch, Point, Record, Run, Study, read_mask, record, trial_path
from .parallel import DEVICE
from .parallel_timing import observe_load
from .rapid_infer import FAMILIES, Method, build, methods
from .rapid_summary import validate_times
from .rapid_timing import check_budget, cohort, direct, staged
from .series import SEEDS, completed, read

SHUFFLE = 507064
Step = Callable[[MixedVideoViT,Method,Tensor],Batch]


def schedule(seed: int, targets: int) -> Iterator[Point]:
    rng = random.Random(SHUFFLE + seed)
    for repeat in range(REPEATS):
        for i in rng.sample(range(targets),targets):
            for family in rng.sample(FAMILIES,len(FAMILIES)):
                yield Point(BS,i,family,repeat)


def plan(s: Spec) -> tuple[Study,list[Item]]:
    verify_sources()
    original = cohort(s)
    out = dest(s)
    signature = digest(out/"accuracy.npz")
    job = completed(f"batch64/{s.case}/seed{s.seed}/full")
    if job["peak"][-1]["sha256"]!=signature:
        raise ValueError(f"Changed batch-64 predictions in {out}")
    key = hashlib.sha256((original.source_sha256+digest(Path(__file__))+digest(BASE/"extension.json")).encode()).hexdigest()
    study = original._replace(folder=out,source_sha256=key,accuracy_sha256=signature)
    # Supplement the old 64 warmup IDs with 64 other unmeasured videos. Never shift the timed subset.
    used = set(original.ids)
    extra = [item for item in evaluation(s) if Path(item[0]).stem not in used][:2*BS-PREFIX]
    clips = extra+study.items
    measured = [Path(path).stem for path,_ in clips[2*BS:]]
    if (len(clips)!=N+2*BS or len({Path(k).stem for k,_ in clips})!=len(clips)
            or measured!=read(original.folder/"timing/32_0_quota_0.json")["ids"]):
        raise ValueError(f"Different timing cohort in {out}")
    return study,clips


def measure(model: MixedVideoViT, m: Method, frames: Tensor, norm: Normalizer,
            step: Step, gpu: Callable[[],int]) -> Run:
    start = time.time_ns()
    samples: list[Batch] = []
    readings: list[int] = []
    for k,pixels in enumerate(frames.split(BS)):
        if len(pixels)!=BS:
            raise ValueError("Partial timing batch")
        x = norm(pixels)[0]
        with autocast(DEVICE,True):
            result = step(model,m,x)
        if k>=2:
            samples.append(Batch(result.durations,result.pred,result.valid.clone()))
            readings.append(gpu())
    end = time.time_ns()
    masks = torch.cat([r.valid for r in samples]).cpu().numpy()
    if masks.shape!=(N,8,49,5) or masks.dtype!=np.bool_:
        raise ValueError(f"Malformed batch-64 output for {m.name}")
    return Run(start,end,np.asarray([r.durations for r in samples]),
               torch.cat([r.pred for r in samples]).tolist(),masks.sum((1,2,3)).tolist(),np.packbits(masks),readings)


def verify(study: Study, p: Point, row: Record, warm: list[str], previous: int) -> None:
    s = study.s
    if (any(row[k]!=v for k,v in p._asdict().items()) or row["case"]!=s.case or row["seed"]!=s.seed
            or row["fraction"]!=s.fractions[p.index] or row["tau"]!=s.taus[p.index]
            or row["source_sha256"]!=study.source_sha256 or row["accuracy_sha256"]!=study.accuracy_sha256
            or row["warmup_ids"]!=warm or row["ids"]!=study.ids[PREFIX:] or row["labels"]!=study.labels[PREFIX:]
            or not (study.folder/str(row["load_file"])).is_file()):
        raise ValueError(f"Different inputs at {study.folder} {p}")
    validate_times(row,trial_path(study,p),previous)
    check_budget(study,p,row)
    if any(row[k]!=row["staged_"+k] or len(row[k])!=N for k in ("lengths","predictions")):
        raise ValueError(f"Direct and staged predictions disagree at {p}")
    if p.repeat:
        first = read(trial_path(study,p._replace(repeat=0)))
        if any(first[k]!=row[k] for k in ("predictions","lengths","mask_sha256")):
            raise ValueError(f"Repeat drift at {study.folder} {p}")
    else:
        bits = read_mask(study,p)
        cells = np.unpackbits(bits).reshape(N,8,49,5)
        if (hashlib.sha256(bits.tobytes()).hexdigest()!=row["mask_sha256"]
                or cells.sum((1,2,3)).tolist()!=row["lengths"]
                or not (cells[:,0,:,:1]|cells[:,0,:,1:]).all()
                or np.any(cells[...,0] & cells[...,1:].any(-1))):
            raise ValueError(f"Invalid mask at {study.folder} {p}")


@torch.no_grad()
def run(s: Spec) -> None:
    seed_all(s.seed)
    study,clips = plan(s)
    for subdir in ("actions","timing"):
        (study.folder/subdir).mkdir(exist_ok=True)
    frames = torch.empty((len(clips),16,224,224,3),dtype=torch.uint8)
    warmed = [Path(path).stem for path,_ in clips[:2*BS]]
    n = 0
    for pixels,_,_ in batches(s,clips,16,4):
        frames[n:n+len(pixels)].copy_(pixels)
        n += len(pixels)
    if n!=len(clips):
        raise ValueError(f"Decoded only {n} of {len(clips)}")
    engine = build(s)
    grid = {(m.index,m.name):m for m in methods(engine,BS)}
    norm = Normalizer(DEVICE)
    log = study.folder/f"engine_{time.time_ns()}_{os.getpid()}.csv"
    previous = 0
    with observe_load(log),utilization() as gpu:
        for p in schedule(s.seed,len(s.taus)):
            path = trial_path(study,p)
            if path.exists():
                row = read(path)
                verify(study,p,row,warmed,previous)
            else:
                method = grid[p.index,p.name]
                order = (direct,staged) if (p.index+p.repeat+s.seed)%2 else (staged,direct)
                runs = {step:measure(engine.model,method,frames,norm,step,gpu) for step in order}
                row = {**record(study,p,log,runs[direct],runs[staged]),"warmup_ids":warmed}
                verify(study,p,row,warmed,previous)
                tmp = path.with_suffix(".tmp")
                with tmp.open("x",encoding="utf8") as sink:
                    json.dump(row,sink,allow_nan=False)
                tmp.rename(path)
            previous = int(row["end_ns"])
            print(json.dumps({**p._asdict(),"ms_clip":row["ms_clip"],"selection_ms":row["selection_ms"]}),flush=True)
    for i in range(len(s.taus)):
        masks = [read_mask(study,Point(BS,i,m,0)) for m in ("fine_rlt","rapid_rlt")]
        if not np.array_equal(*masks):
            raise ValueError(f"RLT masks changed in {study.folder} at {i}")
    print(json.dumps({"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                      "validated":len(grid)*REPEATS,"case":s.case,"seed":s.seed}))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case",choices=CASES)
    parser.add_argument("seed",type=int,choices=SEEDS)
    args = parser.parse_args()
    run(spec(args.case,args.seed))
