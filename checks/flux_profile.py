"""Measure the 5070 cost curve on SSv2 training clips before fixing any new policy."""

from __future__ import annotations

import json
import random
from functools import partial
from statistics import median

import torch
from torch import Tensor

from splitv import rapid_pack as packing
from splitv.common import autocast, seed_all
from splitv.packed import Packed, forward_packed
from splitv.rapid_policy import allocation
from splitv.video_data import Normalizer

from .job import ROOT
from .lean_data import batches, spec, training
from .parallel import DEVICE
from .rapid_fit import RESERVE, count
from .rapid_infer import (Classifier, Engine, Method, build, capture, child_score, children, classifier,
                          policy_graph, select, threshold)
from .rapid_timing import direct, staged

BASE = ROOT/"flux"


def fixed(e: Engine, b: int, n: int) -> Classifier:
    batch = Packed(torch.zeros(b*n,384,device=DEVICE),torch.arange(b+1,device=DEVICE,dtype=torch.int32)*n,
                   n,torch.ones(b*n,device=DEVICE,dtype=torch.long),torch.ones(b*n,device=DEVICE))
    replay = capture(e,(batch.tokens,batch.ell,batch.cover,batch.offsets),partial(forward_packed,e.cached,batch))
    return partial(classifier,replay)


def measure(e: Engine, x: Tensor, t: int) -> dict[str,object]:
    b = len(x)
    score = partial(child_score,policy_graph(e,b,e.student))
    embed = partial(children,e.weights)
    eager = partial(forward_packed,e.cached)
    q = e.quotas[t]
    choose = partial(select,e.decisions,score,e.prices[t])
    main = Method("eager",t,embed,partial(choose,q),partial(packing.sparse,e.ops,e.weights,q),eager)
    alt = allocation(q.tokens*.88/1568,q.split*.88)
    shift = allocation(q.tokens/1568,q.split+min(16,q.parents//4))
    options = [main,main._replace(name="replay",classify=fixed(e,b,q.tokens)),
               Method("rapid_rlt",t,embed,partial(threshold,e,e.spec.taus[t]),
                      partial(packing.fine_only,e.ops,e.weights),eager)]
    for name,quota in (("reduced",alt),("fewer_parents",shift)):
        options.append(Method(name,t,embed,partial(choose,quota),partial(packing.sparse,e.ops,e.weights,quota),eager))
    times = {m.name:[] for m in options}
    stages = {m.name:[] for m in options}
    rng = random.Random(70901+t+b)
    counts: dict[str,list[float]] = {}
    for rep in range(6):
        classes: dict[str,Tensor] = {}
        for m in rng.sample(options,len(options)):
            a = direct(e.model,m,x)
            classes[m.name] = a.pred
            if rep>=2:
                times[m.name].append(1000*a.durations[0]/b)
                detail = staged(e.model,m,x)
                if not torch.equal(detail.pred,a.pred) or not torch.equal(detail.valid,a.valid):
                    raise ValueError(f"Stage mismatch in {m.name} at {t}, {b}")
                stages[m.name].append([1000*v/b for v in detail.durations])
                counts[m.name] = [a.valid.sum().item()/b,a.valid[...,0].sum().item()/b]
        if not torch.equal(classes["eager"],classes["replay"]):
            raise ValueError(f"Replayed classes changed at {t}, {b}")
    result = {"index":t,"batch":b,"direct_ms":times,"stage_ms":stages,"counts":counts}
    print(json.dumps({"batch":b,"target":t,"ms":{k:round(median(v),4) for k,v in times.items()},
                      "peak":torch.cuda.max_memory_allocated()}),flush=True)
    return result


@torch.no_grad()
def main() -> None:
    seed_all(0)
    s = spec("ssv2",0)
    e = build(s)
    norm = Normalizer(DEVICE)
    clips = training(s,count(s)+RESERVE)[-64:]
    frames,_,ids = next(batches(s,clips,64,0))
    rows = []
    with autocast(DEVICE,True):
        for b in (64,32,8,1):
            x = norm(frames[:b])[0]
            for t in (3,0,2,1):
                rows.append(measure(e,x,t))
    with (BASE/"profile.json").open("x",encoding="utf8") as stream:
        json.dump({"training_ids":ids,"records":rows},stream,allow_nan=False)
    print(json.dumps({"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"settings":len(rows)}))


if __name__=="__main__":
    main()
