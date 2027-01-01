"""Compare exact-size graph replay against the same eager classifier on held-out SSv2 training data."""

from __future__ import annotations

import json
import random
from functools import partial
from statistics import median

import torch
from torch import Tensor

from splitv import lean_features, rapid_policy
from splitv.common import autocast, seed_all
from splitv.fast_features import log_changes
from splitv.packed import forward_packed
from splitv.video_data import Normalizer

from . import flux_pack
from .flux_fit import BASE, dest
from .flux_infer import (Runner, build, candidates, choices, controls, graph_bank, replay)
from .flux_transform import fused
from .lean_data import batches, spec, training
from .parallel import DEVICE
from .rapid_fit import RESERVE, count
from .rapid_gate import same_batch
from .rapid_timing import direct, staged
from .series import read


def verify(r: Runner, x: Tensor, t: int) -> int:
    rule = r.rules[t]
    e = r.e
    m = candidates(r,len(x),t,partial(forward_packed,e.cached))[-1]
    inp = m.embed(x)
    a,d = rapid_policy.features(e.pool,inp[1],e.weights.coarse_pos)
    diff = log_changes(lean_features.motion(e.ref.motion,x))
    menu = torch.tensor([list(rule.low),list(rule.high)],device=DEVICE,dtype=torch.int32)
    selected,k = choices(rule,diff,menu)
    logits = r.student(a,d,diff)
    expected = flux_pack.check(r.ops,e.weights,x,inp[1],logits,selected,rule.price)
    valid = m.select(x,inp)
    actual = m.pack(inp,valid)
    same_batch(actual,expected,"routed preflight")
    reference = flux_pack.route(r.ops,logits,selected,rule.price)
    if not torch.equal(valid,reference.valid):
        raise ValueError(f"Graph routing differs at target {t} batch {len(x)}")
    return int(k)


def trial(r: Runner, x: Tensor, t: int) -> dict[str,object]:
    b = len(x)
    e = r.e
    torch.cuda.reset_peak_memory_stats()
    active = verify(r,x,t)
    classify = partial(fused,r.norm,e.cached) if b>=32 else partial(forward_packed,e.cached)
    bank = graph_bank(r.rules[t],b,classify,r.model.head.out_features)
    vs = controls(r,b,t)
    a,m = candidates(r,b,t,classify)
    graph = m._replace(name="graph",classify=partial(replay,bank))
    variants = [*vs[:2],vs[-1],a,m,graph]
    rng = random.Random(6001+t+b)
    values: dict[str,list[float]] = {q.name:[] for q in variants}
    stages: dict[str,list[list[float]]] = {q.name:[] for q in variants}
    counts: dict[str,float] = {}
    for rep in range(6):
        results: dict[str,Tensor] = {}
        for v in rng.sample(variants,len(variants)):
            d = direct(e.model,v,x)
            results[v.name] = d.pred
            if rep>=2:
                y = staged(e.model,v,x)
                if not torch.equal(y.valid,d.valid) or not torch.equal(y.pred,d.pred):
                    raise ValueError(f"Unstable outputs for {v.name}, {t}, {b}")
                values[v.name].append(1000*d.durations[0]/b)
                stages[v.name].append([1000*t0/b for t0 in y.durations])
                counts[v.name] = d.valid.sum().item()/b
        if not torch.equal(results["graph"],results["flux"]):
            raise ValueError(f"Graph predictions differ at {t}, {b}")
    # Reverse batch order to check for stale per-clip offsets. Also exercise single-bucket batches.
    uniform = x[:1].expand_as(x).permute(0,1,3,4,2).contiguous().permute(0,1,4,2,3)
    for v in (x.flip(0),uniform):
        inputs = m.embed(v)
        data = m.pack(inputs,m.select(v,inputs))
        torch.testing.assert_close(graph.classify(data),m.classify(data),rtol=0,atol=0)
    times = {k:median(v) for k,v in values.items()}
    print(json.dumps({"batch":b,"target":t,"large":active,"ms":{k:round(v,4) for k,v in times.items()},
                      "peak":torch.cuda.max_memory_allocated()}),flush=True)
    return {"bs":b,"target":t,"large":active,"ms":values,"staged_ms":stages,"tokens":counts,
            "peak":torch.cuda.max_memory_allocated()}


@torch.no_grad()
def main() -> None:
    seed_all(0)
    s = spec("ssv2",0)
    r = build(s)
    norm = Normalizer(DEVICE)
    items = training(s,count(s)+RESERVE)[-RESERVE:]
    frames,_,ids = next(batches(s,items,64,0))
    if ids!=read(dest(s)/"locked.json")["validation_ids"][:64]:
        raise ValueError("Unexpected pilot identities")
    rows = []
    with autocast(DEVICE,True):
        for b in (64,32,8,1):
            x = norm(frames[:b])[0]
            for t in (3,0,2,1):
                rows.append(trial(r,x,t))
    with (BASE/"pilot.json").open("x",encoding="utf8") as f:
        json.dump({"training_ids":ids,"records":rows},f,allow_nan=False)
    print(json.dumps({"peak_allocated_bytes":max(int(r["peak"]) for r in rows),"targets":len(rows)}))


if __name__=="__main__":
    main()
