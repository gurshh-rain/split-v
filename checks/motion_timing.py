"""Time frozen policies on the same 128 clips at batches 1 and 64.

Run python -m checks.motion_timing run, then python -m checks.motion_timing summarize.
Only completed, validated trials are skipped when resuming. The diagnostic pass on
repeat 2 uses independent stage synchronization and is excluded from model times.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import subprocess
import time
from collections.abc import Callable, Iterator
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from splitv.common import autocast, seed_all
from splitv.cuda_benchmark import STEPS, utilization
from splitv.study_data import CLASSES
from splitv.video_data import Normalizer

from . import flux_cache, flux_infer, motion_policy
from .batch64_timing import Step
from .flux_fit import dest
from .flux_train import verify_fit
from .job import digest
from .lean_data import CASES, Spec, spec, timing
from .lean_timing import N, PREFIX, REPEATS, Batch, Point, Record
from .motion_cache import ROOT
from .motion_times import summarize
from .parallel import DEVICE
from .parallel_timing import observe_load
from .rapid_infer import Method
from .rapid_timing import direct, staged
from .series import SEEDS, read

COUNT = 128
BATCHES = (1,64)
SHUFFLE = 507066
# Pick independently of labels. Sorting preserves the original relative order.
POSITIONS = sorted(np.random.default_rng(SHUFFLE).choice(N,COUNT,replace=False).tolist())


class Plan(NamedTuple):
    s: Spec
    bs: int
    warm: list[str]
    ids: list[str]
    labels: list[int]
    signature: str
    folder: Path


def plan(s: Spec, bs: int) -> Plan:
    prior = read(dest(s)/"timing"/f"{bs}_0_flux_0.json")
    items = timing(s)
    measured = [Path(p).stem for p,_ in items[PREFIX:]]
    warm = prior["warmup_ids"]
    labels = [label for _,label in items[PREFIX:]]
    if (measured!=prior["ids"] or labels!=prior["labels"] or len(measured)!=N
            or len(warm)!=2*bs or len(set(warm+measured))!=N+2*bs):
        raise ValueError(f"Unexpected timing cohort for {s.case}, seed {s.seed}, batch {bs}")
    inputs = [Path(__file__),ROOT/"locked.json",flux_cache.MANIFEST/f"{s.case}.json",
              *[Path("checks")/name for name in ("motion_policy.py","motion_features.py","rapid_timing.py",
                                                "parallel_load.ps1","parallel_timing.py","flux_cache.py")]]
    key = hashlib.sha256((flux_infer.signature(s)+"".join(digest(p) for p in inputs)).encode()).hexdigest()
    return Plan(s,bs,warm,[measured[i] for i in POSITIONS],[labels[i] for i in POSITIONS],key,
                ROOT/s.case/f"seed{s.seed}"/"timing")


def frames(job: Plan) -> Tensor:
    """Validate cached source chunks against the original decode and select by delivered ID."""
    chunks,ids,labels = flux_cache.load(job.s)
    lookup = {name:i for i,name in enumerate(ids)}
    if [labels[lookup[name]] for name in job.ids]!=job.labels:
        raise ValueError(f"Wrong labels in the cache for {job.s.case}")
    chosen = [lookup[k] for k in job.warm+job.ids]
    data = torch.empty((len(chosen),*flux_cache.SHAPE),dtype=torch.uint8)
    for i,chunk in enumerate(chunks):
        selections = [(k,j%flux_cache.CHUNK) for k,j in enumerate(chosen) if j//flux_cache.CHUNK==i]
        if selections:
            decoded = flux_cache.pixels(chunk)
            for k,j in selections:
                data[k].copy_(decoded[j])
            del decoded
    return data


def names(bs: int) -> tuple[str,str,str]:
    return ("rapid_rlt" if bs==1 else "fused_rlt","flux","candidate")


def schedule(job: Plan) -> Iterator[Point]:
    rng = random.Random(SHUFFLE+job.s.seed*100+job.bs)
    targets = range(len(job.s.taus))
    for index in rng.sample(targets,len(targets)):
        for repeat in range(REPEATS):
            for name in rng.sample(names(job.bs),3):
                yield Point(job.bs,index,name,repeat)


def file(job: Plan, p: Point) -> Path:
    return job.folder/f"{p.bs}_{p.index}_{p.name}_{p.repeat}.json"


def metadata(job: Plan, p: Point) -> Record:
    return {**p._asdict(),"case":job.s.case,"seed":job.s.seed,"tau":job.s.taus[p.index],
            "fraction":job.s.fractions[p.index],"warmup_ids":job.warm,"ids":job.ids,
            "labels":job.labels,"source_sha256":job.signature}


def measure(runner: flux_infer.Runner, method: Method, norm: Normalizer, data: Tensor, bs: int,
            step: Step, gpu: Callable[[],int]) -> Record:
    samples: list[Batch] = []
    activity: list[int] = []
    start = time.time_ns()
    for i,pixels in enumerate(data.split(bs)):
        x = norm(pixels)[0]
        with autocast(DEVICE,True):
            result = step(runner.model,method,x)
        if i>=2:
            samples.append(Batch(result.durations,result.pred,result.valid.clone()))
            activity.append(gpu())
    end = time.time_ns()
    valid = torch.cat([sample.valid for sample in samples]).cpu().numpy()
    if (valid.shape!=(COUNT,8,49,5) or valid.dtype!=np.bool_
            or not (valid[:,0,:,:1] | valid[:,0,:,1:]).all()):
        raise ValueError(f"Invalid action or missing initial coverage for {method.name} at {method.index}")
    if method.name in ("candidate","flux") and (not (valid[...,1:]==valid[...,1:2]).all()
                                                or (valid[...,0] & valid[...,1]).any()):
        raise ValueError(f"Inconsistent coarse/fine actions at {method.name} target {method.index}")
    return {"start_ns":start,"end_ns":end,"batch_s":[r.durations for r in samples],
            "predictions":torch.cat([r.pred for r in samples]).tolist(),
            "lengths":valid.sum((1,2,3)).tolist(),"mask_sha256":hashlib.sha256(np.packbits(valid)).hexdigest(),
            "gpu_pct":activity}


def verify(job: Plan, p: Point, row: Record, previous: int) -> None:
    path = file(job,p)
    if any(row[key]!=v for key,v in metadata(job,p).items()):
        raise ValueError(f"Different sources, clips or settings at {path}")
    log = Path(str(row["load_file"]))
    if log.name!=str(log) or not (ROOT/log).is_file():
        raise ValueError(f"Missing load samples for {path}")
    primary = read(file(job,p._replace(repeat=0)))["direct"] if p.repeat else row["direct"]
    keys = ["direct","staged"] if p.repeat==REPEATS-1 else ["direct"]
    for key in keys:
        part = row[key]
        y = np.asarray(part["predictions"])
        tokens = np.asarray(part["lengths"])
        times = np.asarray(part["batch_s"])
        gpu = np.asarray(part["gpu_pct"])
        if (y.shape!=(COUNT,) or y.dtype.kind not in "iu" or y.min()<0 or y.max()>=CLASSES[job.s.protocol.corpus]
                or tokens.shape!=(COUNT,) or tokens.dtype.kind not in "iu" or tokens.min()<49 or tokens.max()>1568
                or not previous<=part["start_ns"]<part["end_ns"]
                or times.shape!=(COUNT//p.bs,1 if key=="direct" else len(STEPS))
                or not np.isfinite(times).all() or times.min()<=0
                or gpu.shape!=(COUNT//p.bs,) or not ((gpu>=0)&(gpu<=100)).all()):
            raise ValueError(f"Invalid {key} data at {path}")
        if any(part[field]!=primary[field] for field in ("predictions","lengths","mask_sha256")):
            raise ValueError(f"Repeated or staged outputs changed at {path}")
        previous = part["end_ns"]
    if not np.isclose(row["ms_clip"],np.sum(row["direct"]["batch_s"])*1000/COUNT,rtol=1.e-10,atol=0):
        raise ValueError(f"Model time inconsistent with individual batches at {path}")


def remaining(job: Plan) -> list[Point]:
    points = list(schedule(job))
    if set(job.folder.glob(f"{job.bs}_*.json"))-{file(job,p) for p in points}:
        raise ValueError(f"Unexpected trial records in {job.folder} for batch {job.bs}")
    pending: list[Point] = []
    previous = 0
    for p in points:
        path = file(job,p)
        if not path.exists():
            pending.append(p)
            continue
        if pending:
            raise ValueError(f"Noncontiguous replay schedule before {path}")
        row = read(path)
        verify(job,p,row,previous)
        previous = row.get("staged",row["direct"])["end_ns"]
    return pending


def block(runner: flux_infer.Runner, job: Plan, points: list[Point], data: Tensor,
          gpu: Callable[[],int], log: Path, hardware: Record) -> None:
    index = points[0].index
    norm = Normalizer(DEVICE)
    methods = motion_policy.comparison(runner,job.bs,index)
    if [(m.name,m.index) for m in methods]!=[(k,index) for k in names(job.bs)]:
        raise ValueError(f"Unexpected comparison methods for {job.s.case} target {index}")
    grid = {m.name:m for m in methods}
    previous = 0
    for p in points:
        primary = measure(runner,grid[p.name],norm,data,p.bs,direct,gpu)
        row = {**metadata(job,p),**hardware,"load_file":log.name,"direct":primary,
               "ms_clip":float(np.sum(primary["batch_s"])*1000/COUNT)}
        if p.repeat==REPEATS-1:
            row["staged"] = measure(runner,grid[p.name],norm,data,p.bs,staged,gpu)
        verify(job,p,row,previous)
        path = file(job,p)
        tmp = path.with_suffix(f".{time.time_ns()}.tmp")
        with tmp.open("x",encoding="utf8") as out:
            json.dump(row,out,allow_nan=False)
        tmp.rename(path)
        previous = row.get("staged",primary)["end_ns"]
        print(json.dumps({**p._asdict(),"case":job.s.case,"seed":job.s.seed,"ms_clip":row["ms_clip"]}),flush=True)


@torch.no_grad()
def run(cases: tuple[str,...], seeds: tuple[int,...], batches: tuple[int,...]) -> None:
    log = ROOT/f"engine_{time.time_ns()}.csv"
    device = torch.cuda.get_device_name(DEVICE)
    if "RTX 5070" not in device or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Expected the BF16 RTX 5070, got {device}")
    driver = subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=driver_version",
                                      "--format=csv,noheader"],text=True).strip()
    hardware: Record = {"device":device,"driver":driver,"torch":str(torch.__version__),
                        "cuda":torch.version.cuda,"precision":"BF16 autocast"}
    with observe_load(log), utilization() as gpu:
        for case in cases:
            master = plan(spec(case,0),64)
            data = None
            for seed in seeds:
                seed_all(seed)
                s = spec(case,seed)
                verify_fit(case,seed)
                runner = None
                for bs in batches:
                    job = plan(s,bs)
                    if (job.warm!=master.warm[-2*bs:] or job.ids!=master.ids or job.labels!=master.labels):
                        raise ValueError(f"Different sample order in {case}, seed {seed}, batch {bs}")
                    job.folder.mkdir(parents=True,exist_ok=True)
                    pending = remaining(job)
                    if not pending:
                        continue
                    if data is None:
                        data = frames(master)
                    if runner is None:
                        runner = flux_infer.build(s)
                    for _,group in groupby(pending,key=lambda p:p.index):
                        block(runner,job,list(group),data[-(COUNT+2*bs):],gpu,log,hardware)
                        torch.cuda.synchronize()
                        gc.collect()
                    if remaining(job):
                        raise ValueError(f"Incomplete timing at {job.folder} for batch {bs}")
                del runner
                gc.collect()
                torch.cuda.empty_cache()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    execute = sub.add_parser("run")
    execute.add_argument("--case",choices=CASES)
    execute.add_argument("--seed",choices=SEEDS,type=int)
    execute.add_argument("--batch",choices=BATCHES,type=int)
    sub.add_parser("summarize")
    args = parser.parse_args()
    if args.command=="run":
        run(CASES if args.case is None else (args.case,),SEEDS if args.seed is None else (args.seed,),
            BATCHES if args.batch is None else (args.batch,))
    else:
        plans = [plan(spec(c,i),b) for c in CASES for i in SEEDS for b in BATCHES]
        if any(remaining(job) for job in plans):
            raise ValueError("The full timing grid is incomplete")
        summarize([file(job,p) for job in plans for p in schedule(job)])
