"""Validate packing and classification on training-only, partial and adversarial inputs."""

from __future__ import annotations

import argparse
import json
import random
from statistics import median

import torch
from torch import Tensor

from splitv import fast_features as feat
from splitv import rapid_embed as emb
from splitv import rapid_policy as policy
from splitv.common import autocast, seed_all
from splitv.lean_student import actions
from splitv.packed import Packed, forward_packed, pack
from splitv.splitv_policy import actions_to_valid
from splitv.video_data import Normalizer
from splitv.video_tokens import rlt, rlt_diff

from .lean_data import FINAL_SIZE, Spec, batches, spec, training
from .parallel import DEVICE
from .parallel_audit import synthetic
from .rapid_fit import RESERVE, count
from .rapid_infer import Engine, Method, build, methods
from .rapid_probe import quota_reference
from .rapid_timing import direct, staged


def same_batch(a: Packed, b: Packed, name: str) -> None:
    for key, x, y in zip(a._fields, a, b, strict=True):
        if not (torch.equal(x,y) if isinstance(x,Tensor) else x == y):
            raise ValueError(f"Packed {key} differs for {name}")
    if a.cover.sum() != 1568 * (len(a.offsets)-1):
        raise ValueError(f"Missing coverage for {name}")


def slow_sparse(e: Engine, x: Tensor, raw: Tensor, fine: Tensor, mask: Tensor) -> Packed:
    rows = torch.where(mask[...,0].flatten())[0]
    active = emb.selected(e.weights,x,raw,rows.int())
    parent = x.new_zeros(len(x)*392,384).index_copy(0,rows,active)
    return pack(parent.view(len(x),8,49,384),fine,mask)


def reference(e: Engine, x: Tensor, raw: Tensor, both: tuple[Tensor, Tensor]) -> dict[tuple[str,int], Tensor]:
    old = e.ref
    student = e.student
    pooled, disp = policy.features(e.pool,raw,e.weights.coarse_pos)
    scores = student(pooled,disp,feat.log_changes(rlt_diff(x)))
    inputs = feat.features(e.model,old.weights,old.cos,x,both)
    logits = old.teacher.parallel_mode(inputs,0.)[0].log_softmax(-1)
    grid: dict[tuple[str,int], Tensor] = {}
    for i, tau in enumerate(e.spec.taus):
        p, v = old.prices[i], e.prices[i]
        grid["rapid_rlt",i] = rlt(x,tau)
        grid["rapid_full",i] = actions_to_valid(actions(logits,student.cost,logits.new_tensor(p)))
        grid["sparse",i] = actions_to_valid(actions(scores,student.cost,scores.new_tensor(v)))
        grid["quota",i] = quota_reference(scores,v,e.quotas[i])
        grid["quota_full",i] = quota_reference(logits,p,e.full_quotas[i])
    return grid


def validate(e: Engine, plan: list[Method], x: Tensor) -> dict[str,int]:
    raw = emb.raw_fine(e.weights,x)
    both = emb.both(e.weights,x)
    if not torch.equal(emb.add_fine(e.weights,raw),both[1]):
        raise ValueError("Rapid fine and dense embeddings differ")
    grid = reference(e,x,raw,both)
    count_ops = 0
    for m in plan:
        if m.name in ("fine_rlt","lean"):
            continue
        values = m.embed(x)
        mask = m.select(x,values)
        expected = grid[m.name,m.index]
        if not torch.equal(mask,expected):
            raise ValueError(f"Selection error at {m.name}, index {m.index}, bs {len(x)}, "
                             f"{int((mask!=expected).any(-1).sum())} different regions")
        if not (mask[:,0,:,:1] | mask[:,0,:,1:]).all() or (mask[...,0] & mask[...,1:].any(-1)).any():
            raise ValueError(f"Inconsistent mixed token coverage in {m.name}")
        basic = (slow_sparse(e,x,raw,both[1],mask) if m.name in ("quota","sparse")
                 else pack(*both,mask))
        actual = m.pack(values,mask)
        same_batch(actual,basic,m.name)
        y = m.classify(actual)
        expected_y = forward_packed(e.model,basic)
        torch.testing.assert_close(y,expected_y,rtol=0.,atol=0.)
        count_ops += len(x)
    for m in reversed(plan):
        if (m.name,m.index) in grid and not torch.equal(m.select(x,m.embed(x)),grid[m.name,m.index]):
            raise ValueError(f"Persistent graph state changed a mask at {m.name}, {m.index}")
    return {"bs":len(x), "verified_mask_packing_logits":count_ops}


def pilot(e: Engine, plan: list[Method], x: Tensor) -> None:
    """Explore stage costs on training clips. Isolate fixed-shape classifier graph launch savings."""
    index = 2 if len(e.spec.taus) == 7 else 1
    candidates = [m for m in plan if m.index==index]
    q = next(m for m in candidates if m.name=="quota")
    candidates.append(q._replace(name="quota_eager",classify=lambda batch:forward_packed(e.cached,batch)))
    fast = next(m for m in candidates if m.name=="rapid_rlt")
    candidates.append(fast._replace(name="rlt_uncached",classify=lambda batch:forward_packed(e.model,batch)))
    records: dict[str,list[float]] = {m.name: [] for m in candidates}
    for r in range(7):
        for m in random.Random(812+r).sample(candidates,len(candidates)):
            out = direct(e.model,m,x)
            if r >= 2:
                records[m.name].append(out.durations[0]*1000/len(x))
    for m in candidates:
        detail = staged(e.model,m,x)
        print(json.dumps({"pilot":m.name,"bs":len(x),"index":index,"samples_ms":records[m.name],
                          "median_ms":median(records[m.name]),"tokens":float(detail.valid.sum())/len(x),
                          "stage_ms":[v*1000/len(x) for v in detail.durations]}))


@torch.no_grad()
def gate(s: Spec) -> None:
    seed_all(s.seed)
    e = build(s)
    norm = Normalizer(DEVICE)
    items = training(s,count(s)+RESERVE)[-RESERVE:]
    clips = torch.cat([a for a,_,_ in batches(s,items,32,2)])
    grid = {b:methods(e,b) for b in (1,8,32)}
    n = FINAL_SIZE[s.protocol.corpus] % 32
    if n and n not in grid:
        grid[n] = methods(e,n)
    if 7 not in grid:
        grid[7] = methods(e,7)
    with autocast(DEVICE, True):
        for bs in (1,8,32):
            x = norm(clips[:bs])[0]
            print(json.dumps(validate(e,grid[bs],x)))
            pilot(e,grid[bs],x)
        if n:
            print(json.dumps({"partial":validate(e,grid[n],norm(clips[-n:])[0])}))
        print(json.dumps({"synthetic":validate(e,grid[7],norm(synthetic())[0])}))
        for frames in clips[32:].split(32):
            print(json.dumps(validate(e,grid[32],norm(frames)[0])))
    print(json.dumps({"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                      "peak_reserved_bytes":torch.cuda.max_memory_reserved(),"passed":s.case}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case")
    args = parser.parse_args()
    gate(spec(args.case,0))
