"""Evaluate locked selectors at batch 64. Keep the original batch-32 archives read-only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from splitv.common import autocast, seed_all
from splitv.video_data import Normalizer

from .job import ROOT, digest
from .lean_data import CASES, Spec, batches, evaluation, spec, training
from .parallel import DEVICE
from .parallel_audit import synthetic
from .rapid_eval import Bits, score
from .rapid_fit import RESERVE, count, folder
from .rapid_gate import validate
from .rapid_infer import FAMILIES, build, methods
from .series import SEEDS, read

BS = 64
BASE = ROOT/"batch64"


def dest(s: Spec) -> Path:
    return BASE/s.case/f"seed{s.seed}"


@torch.no_grad()
def evaluate(s: Spec) -> None:
    seed_all(s.seed)
    out = dest(s)
    out.mkdir(parents=True,exist_ok=True)
    target = out/"accuracy.npz"
    if target.exists():
        raise FileExistsError(target)
    ref = folder(s)
    lock = read(ref/"locked.json")
    old = ref/"accuracy.npz"
    if digest(old) != read(ref/"test.json")["peak"][-1]["sha256"]:
        raise ValueError(f"Changed reference at {old}")
    items = evaluation(s)
    names = [Path(path).stem for path,_ in items]
    held = lock["train_ids"]+lock["calibration_ids"]+lock["validation_ids"]
    if len(set(names))!=len(items) or set(names).intersection(held):
        raise ValueError(f"Duplicate or overlapping clip IDs in {s.case}")
    with np.load(old) as archived:
        if (archived["ids"].tolist()!=names or archived["labels"].tolist()!=[y for _,y in items]
                or archived["families"].tolist()!=list(FAMILIES)
                or not np.array_equal(archived["fractions"],s.fractions)
                or not np.array_equal(archived["taus"],s.taus)):
            raise ValueError(f"Reference order or grid mismatch at {old}")
    engine = build(s)
    norm = Normalizer(DEVICE)
    tail = len(items)%BS
    grids = {b:methods(engine,b) for b in sorted({BS,tail,7}-{0})}
    order = [(i,name) for i in range(len(s.taus)) for name in FAMILIES]
    if any([(m.index,m.name) for m in grid]!=order for grid in grids.values()):
        raise ValueError("Unexpected method order")
    held_items = training(s,count(s)+RESERVE)[-BS:]
    probe,_,ids = next(batches(s,held_items,BS,0))
    if list(ids)!=lock["validation_ids"][-BS:]:
        raise ValueError("Unexpected training-only verification IDs")
    with autocast(DEVICE,True):
        for group in (probe,synthetic(),probe[:tail]):
            if len(group):
                print(json.dumps({"preflight":validate(engine,grids[len(group)],norm(group)[0])}),flush=True)
        score(engine,grids[BS],norm(probe)[0])
    print(json.dumps({"capacity_pass":s.case,"seed":s.seed,"allocated":torch.cuda.max_memory_allocated(),
                      "reserved":torch.cuda.max_memory_reserved()}),flush=True)
    pred: list[Tensor] = []
    lengths: list[Tensor] = []
    margins: list[Tensor] = []
    masks: list[Bits] = []
    delivered: list[str] = []
    labels: list[Tensor] = []
    for frames,y,ids in batches(s,items,BS,3):
        with autocast(DEVICE,True):
            p,l,m,a = score(engine,grids[len(frames)],norm(frames)[0])
        pred.append(p)
        lengths.append(l)
        margins.append(m)
        masks.append(a)
        delivered.extend(ids)
        labels.append(y)
        if len(delivered)%512==0 or len(delivered)==len(items):
            print(json.dumps({"verified":len(delivered),"total":len(items)}),flush=True)
    if names!=delivered:
        raise ValueError("Delivered clip IDs differ from the archived order")
    tmp = target.with_suffix(".tmp")
    with tmp.open("xb") as stream:
        np.savez_compressed(stream,ids=delivered,labels=torch.cat(labels).numpy(),families=FAMILIES,
                            predictions=torch.cat(pred,2).numpy(),lengths=torch.cat(lengths,2).numpy(),
                            margins=torch.cat(margins,2).numpy(),masks=np.concatenate(masks,axis=2),
                            lock=digest(ref/"locked.json"),code=digest(Path(__file__)),batch=BS,
                            historical=digest(old),taus=s.taus,fractions=s.fractions)
    tmp.rename(target)
    print(json.dumps({"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                      "sha256":digest(target),"completed":s.case,"seed":s.seed}))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case",choices=CASES)
    parser.add_argument("seed",type=int,choices=SEEDS)
    args = parser.parse_args()
    evaluate(spec(args.case,args.seed))
