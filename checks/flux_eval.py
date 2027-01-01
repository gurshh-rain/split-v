"""Evaluate native batch sizes on matching held-out clips. Exclude all training probes from outputs."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from splitv import lean_features, rapid_policy
from splitv.common import autocast, seed_all
from splitv.fast_features import log_changes
from splitv.packed import forward_packed
from splitv.video_data import Normalizer

from . import flux_pack
from .flux_cache import MANIFEST, Chunk, load, pixels
from .flux_fit import BASE, dest
from .flux_infer import Runner, build, choices, methods, signature
from .flux_stats import BATCHES, FAMILIES
from .flux_train import verify_fit
from .flux_transform import fused
from .job import digest
from .lean_data import CASES, Spec, batches, spec, training
from .parallel import DEVICE
from .parallel_audit import synthetic
from .rapid_fit import RESERVE, count
from .rapid_gate import same_batch
from .rapid_infer import Method
from .series import SEEDS, completed, read

GROUP = {64:1,32:2,8:4,1:7}
Grid = list[list[Method]]


class Scores(NamedTuple):
    predictions: NDArray[np.int32]
    margins: NDArray[np.float32]
    lengths: NDArray[np.int32]
    masks: NDArray[np.uint8]


def score(grid: Grid, x: Tensor) -> Scores:
    # Only duplicate embeddings are shared. Timings run each method independently.
    raw = grid[0][0].embed(x)
    dense = grid[0][2].embed(x)
    masks: list[Tensor] = []
    scores: list[Tensor] = []
    for row in grid:
        for m in row:
            emb = dense if m.name=="lean" else raw
            valid = m.select(x,emb)
            scores.append(m.classify(m.pack(emb,valid)).float())
            masks.append(valid)
    shape = len(grid),len(FAMILIES),len(x)
    logits = torch.stack(scores).view(*shape,-1).transpose(0,1)
    margins = -logits.topk(2,3).values.diff(dim=3).squeeze(3)
    valid = torch.stack(masks).view(*shape,-1).transpose(0,1)
    counts = valid.sum(-1,dtype=torch.int32)
    if (not torch.isfinite(logits).all() or not torch.equal(valid[0],valid[1])
            or not torch.equal(counts[-2],counts[-1])):
        raise ValueError("Nonfinite logits, changed RLT masks or different bucket assignments")
    return Scores(logits.argmax(-1).int().cpu().numpy(),margins.cpu().numpy(),counts.cpu().numpy(),
                  np.packbits(valid.cpu().numpy(),axis=-1))


def verify(r: Runner, row: list[Method], x: Tensor) -> None:
    """Require the replayed decisions to agree with ordinary ranking, packing and classification."""
    e = r.e
    t = row[0].index
    rule = r.rules[t]
    inputs = row[0].embed(x)
    avg,spread = rapid_policy.features(e.pool,inputs[1],e.weights.coarse_pos)
    diff = log_changes(lean_features.motion(e.ref.motion,x))
    menu = torch.tensor([list(rule.low),list(rule.high)],device=DEVICE,dtype=torch.int32)
    selected,_ = choices(rule,diff,menu)
    dispatch = read(BASE/"dispatch.json")
    for m,net,price in ((row[-2],e.student,e.prices[t]),(row[-1],r.student,rule.price)):
        logits = net(avg,spread,diff)
        expected = flux_pack.check(r.ops,e.weights,x,inputs[1],logits,selected,price)
        valid = m.select(x,inputs)
        if not torch.equal(valid,flux_pack.route(r.ops,logits,selected,price).valid):
            raise ValueError(f"Graph changed the selected regions at {t}, {m.name}")
        actual = m.pack(inputs,valid)
        same_batch(actual,expected,m.name)
        base = (fused(r.norm,e.cached,expected) if len(x) in dispatch["fused"]
                else forward_packed(e.cached,expected))
        torch.testing.assert_close(m.classify(actual),base,rtol=0,atol=0)


def grid_for(r: Runner, bs: int, group: tuple[int,...]) -> Grid:
    grid = [methods(r,bs,t) for t in group]
    if any(tuple(m.name for m in row)!=FAMILIES for row in grid):
        raise ValueError("Unexpected classifier ordering")
    return grid


def run_group(r: Runner, norm: Normalizer, chunks: list[Chunk], held: Tensor,
              group: tuple[int,...], b: int, root: Path, key: str) -> None:
    tail = chunks[-1].count%b
    grid = grid_for(r,b,group)
    with autocast(DEVICE,True):
        x = norm(held[:b])[0]
        for row in grid:
            verify(r,row,x)
        score(grid,x)
    print(json.dumps({"preflight":b,"targets":group,"checks":2*b*len(group)}),flush=True)
    for i,chunk in enumerate(chunks):
        target = root/f"{group[0]}_{i}.npz"
        if target.exists():
            with np.load(target) as old:
                if (str(old["signature"])!=key or str(old["chunk"])!=chunk.sha256
                        or tuple(old["targets"])!=group or int(old["batch"])!=b):
                    raise ValueError(f"Unmatched partial results at {target}")
            continue
        frames = pixels(chunk)
        pieces: list[Scores] = []
        for x0 in frames.split(b):
            if len(x0)!=b:
                if len(x0)!=tail or i!=len(chunks)-1:
                    raise ValueError(f"Bad tail at {chunk.path}")
                del grid
                torch.cuda.synchronize()
                gc.collect()
                grid = grid_for(r,tail,group)
                with autocast(DEVICE,True):
                    for row in grid:
                        verify(r,row,norm(held[:tail])[0])
                print(json.dumps({"tail_preflight":tail,"targets":group}),flush=True)
            with autocast(DEVICE,True):
                pieces.append(score(grid,norm(x0)[0]))
        tmp = target.with_suffix(".tmp")
        values = {k:np.concatenate([getattr(part,k) for part in pieces],axis=2) for k in Scores._fields}
        with tmp.open("xb") as f:
            np.savez_compressed(f,signature=key,chunk=chunk.sha256,targets=group,batch=b,**values)
        tmp.rename(target)
        print(json.dumps({"targets":group,"done":i+1,"chunks":len(chunks),"batch":b}),flush=True)


def collect(chunks: list[Chunk], groups: list[tuple[int,...]], root: Path, key: str,
            b: int, labels: list[int]) -> Scores:
    shape = (len(FAMILIES),sum(map(len,groups)),len(labels))
    result = Scores(np.empty(shape,np.int32),np.empty(shape,np.float32),
                    np.empty(shape,np.int32),np.empty((*shape,245),np.uint8))
    for group in groups:
        offset = 0
        for i,chunk in enumerate(chunks):
            path = root/f"{group[0]}_{i}.npz"
            with np.load(path,allow_pickle=False) as z:
                if (str(z["signature"])!=key or str(z["chunk"])!=chunk.sha256
                        or tuple(z["targets"])!=group or int(z["batch"])!=b):
                    raise ValueError(f"Partial result changed at {path}")
                for k,array in zip(Scores._fields,result,strict=True):
                    array[:,group[0]:group[-1]+1,offset:offset+chunk.count] = z[k]
            offset += chunk.count
        if offset!=len(labels):
            raise ValueError("Incomplete cohort")
    return result


@torch.no_grad()
def evaluate(s: Spec, b: int) -> None:
    seed_all(s.seed)
    verify_fit(s.case,s.seed)
    key = signature(s)
    path = MANIFEST/f"{s.case}.json"
    if digest(path)!=completed(f"flux/pixels/{s.case}-decode")["peak"][-1]["sha256"]:
        raise ValueError(f"Changed pixel manifest at {path}")
    chunks,ids,labels = load(s)
    lock = read(dest(s)/"locked.json")
    if set(ids).intersection(lock["calibration_ids"]+lock["train_ids"]+lock["validation_ids"]):
        raise ValueError("Evaluation includes training IDs")
    out = dest(s)/f"accuracy_{b}.npz"
    if out.exists():
        raise FileExistsError(out)
    root = dest(s)/f"parts_{b}"
    root.mkdir(exist_ok=True)
    clips = training(s,count(s)+RESERVE)[-64:]
    held,_,names = next(batches(s,clips,64,0))
    if names!=lock["validation_ids"][-64:]:
        raise ValueError("Training-only probe IDs differ from lock")
    runner = build(s)
    norm = Normalizer(DEVICE)
    group_size = GROUP[b]
    groups = [tuple(range(i,min(i+group_size,len(s.taus)))) for i in range(0,len(s.taus),group_size)]
    if b==64:
        with autocast(DEVICE,True):
            probe = norm(synthetic())[0]
            for t in range(len(s.taus)):
                verify(runner,methods(runner,len(probe),t),probe)
        print(json.dumps({"synthetic":len(probe),"checks":2*len(s.taus)*len(probe)}),flush=True)
    for group in groups:
        run_group(runner,norm,chunks,held,group,b,root,key)
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
    data = collect(chunks,groups,root,key,b,labels)
    if signature(s)!=key:
        raise ValueError(f"Study changed during {out}")
    tmp = out.with_suffix(".tmp")
    with tmp.open("xb") as stream:
        np.savez_compressed(stream,batch=b,ids=ids,labels=labels,families=FAMILIES,signature=key,
                            taus=s.taus,fractions=s.fractions,**data._asdict())
    tmp.rename(out)
    print(json.dumps({"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                      "peak_reserved_bytes":torch.cuda.max_memory_reserved(),"sha256":digest(out),
                      "case":s.case,"seed":s.seed,"batch":b,"clips":len(ids),"signature":key}))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case",choices=CASES)
    parser.add_argument("seed",type=int,choices=SEEDS)
    parser.add_argument("bs",type=int,choices=BATCHES)
    args = parser.parse_args()
    evaluate(spec(args.case,args.seed),args.bs)
