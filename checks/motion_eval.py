"""Native batch-64 predictions, separate training/edge checks and original ordered clip identities."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from splitv import lean_features, rapid_policy
from splitv.common import autocast, seed_all
from splitv.fast_features import log_changes
from splitv.packed import forward_packed
from splitv.video_data import Normalizer

from . import flux_cache, flux_pack, motion_policy
from .benchmark_analysis import Row, write_table
from .flux_fit import motion_score
from .flux_infer import Runner, build, signature
from .flux_train import verify_fit
from .flux_transform import fused
from .job import digest
from .lean_data import CASES, spec
from .motion_cache import ROOT
from .motion_features import OUT, Bounds, development, protected_groups, signals
from .parallel import DEVICE
from .parallel_audit import synthetic
from .rapid_gate import same_batch
from .rapid_infer import Method
from .series import read


def inputs() -> Tensor:
    """Cuts, flicker, static clips, a single changing child and one moving region."""
    t = torch.arange(16)[:,None,None,None]
    p = torch.arange(224)
    w = torch.maximum(p[:,None],p[None,:])[None,:,:,None]
    blocks = [((t//2)%2*255*(w<k)).expand(-1,-1,-1,3).byte() for k in (16,32)]
    return torch.cat((synthetic(),torch.stack(blocks)))


def verify(r: Runner, method: Method, x: Tensor) -> None:
    """Independent per-clip ranking, parent gather and reference transformer."""
    t = method.index
    rule = r.rules[t]
    bounds,options = motion_policy.frozen(r,t)
    hand = method.embed(x)
    avg,spread = rapid_policy.features(r.e.pool,hand[1],r.e.weights.coarse_pos)
    changes = lean_features.motion(r.e.ref.motion,x)
    diff = log_changes(changes)
    rows = motion_policy.guarded(changes,diff,rule,bounds)
    if not torch.equal(rows>=2,motion_score(diff,rule.log_tau)>rule.cut):
        raise ValueError("A clip crossed the original upper boundary")
    if ((rows==0)&~protected_groups(changes,bounds)["calm"]).any():
        raise ValueError("Protected clip assigned a smaller budget")
    chosen = torch.tensor(options,dtype=torch.int32,device=DEVICE).index_select(0,rows)
    kind = read(ROOT/"locked.json")["cases"][r.e.spec.case]["ranking"]
    logits = motion_policy.priority(r.student(avg,spread,diff),diff,rows,rule,kind)
    packed = flux_pack.check(r.ops,r.e.weights,x,hand[1],logits,chosen,rule.price)
    valid = method.select(x,hand)
    ref = flux_pack.route(r.ops,logits,chosen,rule.price).valid
    if not torch.equal(ref,valid):
        raise ValueError(f"Captured selection changed at {t}")
    batch = method.pack(hand,valid)
    same_batch(batch,packed,"motion")
    expected = fused(r.norm,r.e.cached,packed) if len(x)==64 else forward_packed(r.e.cached,packed)
    torch.testing.assert_close(method.classify(batch),expected,rtol=0,atol=0)


def group_batch(r: Runner, x: Tensor, bounds: Bounds) -> dict[str,Tensor]:
    raw = lean_features.motion(r.e.ref.motion,x)
    diff = log_changes(raw)
    scores = torch.stack([motion_score(diff,rule.log_tau) for rule in r.rules],1)
    return {**signals(raw)._asdict(),**protected_groups(raw,bounds),"score":scores}


def predict(row: list[Method], x: Tensor) -> tuple[Tensor,Tensor]:
    hand = row[0].embed(x)
    valid: list[Tensor] = []
    values: list[Tensor] = []
    for method in row:
        actions = method.select(x,hand)
        valid.append(actions)
        values.append(method.classify(method.pack(hand,actions)).float())
    logits = torch.stack(values)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite prediction")
    return logits.argmax(-1).int().cpu(),torch.stack(valid).flatten(2).cpu()


def grid(r: Runner, frames: Tensor, norm: Normalizer) -> list[Method]:
    methods = [motion_policy.candidate(r,len(frames),i) for i in range(len(r.rules))]
    with autocast(DEVICE,True):
        x = norm(frames)[0]
        for m in methods:
            verify(r,m,x)
    return methods


@torch.no_grad()
def evaluate(case: str, seed: int) -> Row:
    start = time.perf_counter()
    seed_all(seed)
    s = spec(case,seed)
    verify_fit(case,seed)
    key = signature(s)
    cfg = ROOT/"locked.json"
    lock = digest(cfg)
    for path,checksum in read(cfg)["sources"].items():
        if digest(Path(path))!=checksum:
            raise ValueError(f"Decision code changed after selection at {path}")
    chunks,ids,labels = flux_cache.load(s)
    tail = len(ids)%64
    out = ROOT/case/f"seed{seed}"
    out.mkdir(exist_ok=True,parents=True)
    path = out/"accuracy_64.npz"
    meta = out/"eval.json"
    if meta.exists():
        stamp = read(meta)
        if (stamp["sha256"],stamp["lock"],stamp["source"])!=(digest(path),lock,key):
            raise ValueError(f"Unexpected previous predictions for {s}")
        return stamp
    r = build(s)
    norm = Normalizer(DEVICE)
    bounds,_ = motion_policy.frozen(r,0)
    probe = development(case,8)
    checks = inputs()
    group_data: list[dict[str,Tensor]] = []
    if seed==0:
        with autocast(DEVICE,True):
            raw = lean_features.motion(r.e.ref.motion,norm(checks)[0])
            flags = protected_groups(raw,bounds)
            if flags["calm"][[3,4,6,7,8]].any() or not flags["calm"][[0,1,2,5]].all():
                raise ValueError("Synthetic cut, flicker, foreground or static protection failed")
        grid(r,checks,norm)
        grid(r,probe[:1],norm)
    methods = grid(r,probe,norm)
    outputs: list[tuple[Tensor,Tensor]] = []
    for i,chunk in enumerate(chunks):
        frames = flux_cache.pixels(chunk)
        for raw in frames.split(64):
            if len(raw)!=64:
                if i+1!=len(chunks) or len(raw)!=tail:
                    raise ValueError(f"Unexpected tail at {case} {i}")
                methods = grid(r,probe[:tail],norm)
            with autocast(DEVICE,True):
                x = norm(raw)[0]
                if seed==0:
                    group_data.append(group_batch(r,x,bounds))
                outputs.append(predict(methods,x))
        if i%10==0:
            print(json.dumps({"case":case,"seed":seed,"chunk":i+1,"chunks":len(chunks)}),flush=True)
    if seed==0:
        columns = {name:torch.cat([g[name] for g in group_data]).cpu().numpy() for name in group_data[0]}
        np.savez_compressed(out.parent/"groups.npz",ids=ids,labels=labels,**{**columns,"score":columns["score"].T})
    pred = torch.cat([v for v,_ in outputs],dim=1).numpy()
    actions = torch.cat([v for _,v in outputs],dim=1).numpy()
    if pred.shape!=(len(s.taus),len(ids)) or signature(s)!=key or digest(cfg)!=lock:
        raise ValueError(f"Evaluation shape or configuration changed at {out}")
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as f:
        np.savez_compressed(f,ids=ids,labels=labels,seed=seed,batch=64,taus=s.taus,fractions=s.fractions,source=key,
                            lock=lock,predictions=pred,masks=np.packbits(actions,axis=-1),
                            lengths=actions.sum(-1,dtype=np.int32))
    temporary.replace(path)
    record: Row = {"case":case,"seed":seed,"batch":64,"clips":len(ids),"targets":len(s.taus),
                   "training_checks":len(s.taus)*(64+tail+int(seed==0)),
                   "synthetic_checks":len(s.taus)*len(checks) if seed==0 else 0,"tail":tail,"source":key,
                   "lock":lock,"sha256":digest(path),"seconds":time.perf_counter()-start}
    meta.write_text(json.dumps(record,indent=2))
    print(json.dumps(record),flush=True)
    return record


if __name__=="__main__":
    result: list[Row] = []
    for name in CASES:
        for k in range(3):
            result.append(evaluate(name,k))
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
    write_table(OUT/"evaluations.csv",result)
