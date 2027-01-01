"""Check coverage and ranking at the same upper quota against full-token training outputs."""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from splitv import lean_features, rapid_policy, rapid_pack
from splitv.common import autocast, seed_all
from splitv.fast_features import log_changes
from splitv.video_data import Normalizer
from . import flux_pack
from .benchmark_analysis import Row, write_table
from .flux_infer import Runner, build
from .flux_transform import fused
from .lean_data import spec
from .motion_cache import DATA, ROOT
from .motion_features import Bounds, OUT, development, signals
from .motion_policy import menu, priority, tier
from .parallel import DEVICE
from .rapid_infer import children
from .series import read

VARIANTS = (("base","base"),("cover","base"),("detail","base"),("base","change"),("base","density"),
            ("cover","change"))


def probe(r: Runner, x: Tensor, y: Tensor, cuts: Bounds) -> Tensor:
    inp = children(r.e.weights,x)
    raw = inp[1]
    avg,spread = rapid_policy.features(r.e.pool,raw,r.e.weights.coarse_pos)
    move = lean_features.motion(r.e.ref.motion,x)
    diff = log_changes(move)
    logits = r.student(avg,spread,diff)
    fine = torch.ones((len(x),8,49,5),dtype=torch.bool,device=DEVICE)
    fine[...,0] = False
    full = fused(r.norm,r.e.cached,rapid_pack.fine_only(r.e.ops,r.e.weights,inp,fine)).float()
    source = F.softmax(full/2,dim=1)
    data: list[Tensor] = []
    for rule in r.rules:
        branch = tier(move,diff,rule,cuts)
        for moving,kind in VARIANTS:
            options = menu(rule,"base",moving)
            selected = torch.tensor(options,dtype=torch.int32,device=DEVICE).index_select(0,branch)
            plan = flux_pack.route(r.ops,priority(logits,diff,branch,rule,kind),selected,rule.price)
            active,split = selected.unbind(1)
            sizes = active+3*split
            n,p,k = torch.stack((sizes.sum(),(active-split).sum(),sizes.max())).tolist()
            batch = flux_pack.emit(r.ops,r.e.weights,x,raw,plan,n,p,k)
            z = fused(r.norm,r.e.cached,batch).float()
            kl = F.kl_div(F.log_softmax(z/2,dim=1),source,reduction="none").sum(1)
            data.append(torch.stack((z.argmax(1).eq(y).float(),F.cross_entropy(z,y,reduction="none"),kl,sizes)))
    return torch.stack(data).reshape(len(r.rules),len(VARIANTS),4,len(y))


@torch.no_grad()
def rank(seed: int) -> list[Row]:
    seed_all(seed)
    case = "ucf101"
    with np.load(ROOT/case/"train.npz") as z:
        cuts = Bounds(*map(int,z["bounds"]))
        busy = signals(torch.from_numpy(z["raw"])).total>=cuts.busy
    with np.load(ROOT/"camera_train.npz") as z:
        high = (z["displacement"]>=z["high"])[busy.numpy()]
    items = read(DATA/case/"manifest.json")
    y = torch.tensor(items["labels"])[busy].to(DEVICE)
    r = build(spec(case,seed))
    norm = Normalizer(DEVICE)
    inputs = torch.cat([development(case,i)[b] for i,b in enumerate(busy.split(64))])
    with autocast(DEVICE,True):
        data = torch.cat([probe(r,norm(x)[0],t,cuts) for x,t in zip(inputs.split(64),y.split(64),strict=True)],-1)
    if not torch.isfinite(data).all() or (data[:,:,3,:]!=data[:,0:1,3,:]).any():
        raise ValueError("Nonfinite ranking metrics or unequal token budgets")
    np.savez_compressed(ROOT/case/f"rank{seed}.npz",values=data.cpu().numpy(),variants=VARIANTS,
                        ids=np.array(items["ids"])[busy.numpy()],high=high)
    rows: list[Row] = []
    for name,m in (("busy",np.ones_like(high)),("busy_high_camera",high)):
        scores = data.cpu().numpy()[...,m].mean((0,3),dtype=float)
        for j,(moving,kind) in enumerate(VARIANTS):
            acc,nll,kl,n = scores[j]
            rows.append({"seed":seed,"group":name,"n":int(m.sum()),"composition":moving,"ranking":kind,
                         "top1":100*acc,"tokens":n,"loss":nll,"kl":kl,"gap_pp":100*(acc-scores[0,0]),
                         "loss_delta":nll-scores[0,1],"kl_delta":kl-scores[0,2]})
    print(json.dumps({"seed":seed,"complete":True}),flush=True)
    return rows


if __name__=="__main__":
    write_table(OUT/"ranking.csv",[row for seed in range(3) for row in rank(seed)])
