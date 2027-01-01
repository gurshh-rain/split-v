"""Matched ablations on training pixels. No dataset evaluation files enter the selection criterion."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from splitv import lean_features, rapid_policy
from splitv.common import autocast, seed_all
from splitv.fast_features import log_changes
from splitv.video_data import Normalizer
from . import flux_pack
from .benchmark_analysis import Row, write_table
from .flux_fit import motion_score
from .flux_infer import Runner, build
from .flux_transform import fused
from .job import digest
from .lean_data import CASES, spec
from .motion_cache import ROOT, DATA
from .motion_features import Bounds, OUT, development, groups, signals
from .motion_policy import menu, tier
from .parallel import DEVICE
from .rapid_infer import children
from .series import read

TRIM = (("base","base"),("coarse","base"),("reuse","base"),("mild","base"))
MOVE = (("base","cover"),("base","detail"),("reuse","cover"),("reuse","detail"))


def probe(r: Runner, inputs: Tensor, y: Tensor, cuts: Bounds, variants: tuple[tuple[str,str],...]) -> Tensor:
    x,raw = children(r.e.weights,inputs)
    avg,spread = rapid_policy.features(r.e.pool,raw,r.e.weights.coarse_pos)
    change = lean_features.motion(r.e.ref.motion,x)
    diff = log_changes(change)
    logits = r.student(avg,spread,diff)
    records: list[Tensor] = []
    for rule in r.rules:
        branch = tier(change,diff,rule,cuts)
        if not torch.equal(branch>=2,motion_score(diff,rule.log_tau)>rule.cut):
            raise ValueError("Changed original upper route")
        for trim,move in variants:
            options = menu(rule,trim,move)
            selected = torch.tensor(options,dtype=torch.int32,device=DEVICE).index_select(0,branch)
            plan = flux_pack.route(r.ops,logits,selected,rule.price)
            active,split = selected.unbind(1)
            sizes = active+3*split
            n,p,k = torch.stack((sizes.sum(),(active-split).sum(),sizes.max())).tolist()
            batch = flux_pack.emit(r.ops,r.e.weights,x,raw,plan,n,p,k)
            z = fused(r.norm,r.e.cached,batch).float()
            records.append(torch.stack((z.argmax(1).eq(y).float(),torch.nn.functional.cross_entropy(z,y,reduction="none"),
                                        sizes,active,split,branch)))
    return torch.stack(records).reshape(len(r.rules),len(variants),6,len(y))


@torch.no_grad()
def run(case: str, seed: int) -> None:
    seed_all(seed)
    s = spec(case,seed)
    folder = ROOT/case
    manifest = DATA/case/"manifest.json"
    doc = read(manifest)
    variants = TRIM+MOVE if case=="ucf101" else TRIM
    with np.load(folder/"train.npz") as z:
        cuts = Bounds(*map(int,z["bounds"]))
        if str(z["manifest"])!=digest(manifest):
            raise ValueError(f"Changed training identities at {manifest}")
    start = time.perf_counter()
    runner = build(s)
    norm = Normalizer(DEVICE)
    y = torch.tensor(doc["labels"],device=DEVICE)
    output: list[Tensor] = []
    for i in range(len(doc["hashes"])):
        x = norm(development(case,i))[0]
        with autocast(DEVICE,True):
            output.append(probe(runner,x,y[i*64:(i+1)*64],cuts,variants))
        print(json.dumps({"case":case,"seed":seed,"batch":i,"elapsed":time.perf_counter()-start}),flush=True)
    results = torch.cat(output,dim=-1).cpu().numpy()
    if not np.isfinite(results).all():
        raise ValueError(f"Nonfinite training comparison {case} {seed}")
    np.savez_compressed(folder/f"pilot{seed}.npz",values=results,variants=variants,ids=doc["ids"])


def summary(case: str, seed: int) -> list[Row]:
    folder = ROOT/case
    with np.load(folder/"train.npz") as z:
        masks = {k:v.numpy() for k,v in groups(signals(torch.from_numpy(z["raw"])),Bounds(*z["bounds"])).items()}
    with np.load(folder/f"pilot{seed}.npz") as z:
        data = z["values"]
        variants = z["variants"].tolist()
        if z["ids"].tolist()!=read(DATA/case/"manifest.json")["ids"]:
            raise ValueError(f"Training identity mismatch for {case}")
    rows: list[Row] = []
    idx = np.arange(data.shape[-1])
    if case=="ucf101":
        with np.load(ROOT/"camera_train.npz") as z:
            masks["high_camera"] = z["displacement"]>=z["high"]
    for cohort,subset in (("calibration",idx<512),("probe",idx>=512),("training",idx>=0)):
        for name,mask in {"all":idx>=0,**masks}.items():
            selected = mask&subset
            if not selected.any():
                continue
            acc,loss,tokens,active,split,_ = data[...,selected].mean((0,3),dtype=np.float64).T
            for v,(trim,move) in enumerate(variants):
                rows.append({"case":case,"seed":seed,"cohort":cohort,"group":name,"n":int(selected.sum()),
                             "trim":trim,"moving":move,"accuracy":100*acc[v],"gap_pp":100*(acc[v]-acc[0]),
                             "loss":loss[v],"delta_loss":loss[v]-loss[0],"tokens":tokens[v],
                             "delta_tokens":tokens[v]-tokens[0],"reuse":392-active[v],
                             "coarse":active[v]-split[v],"split":split[v]})
    return rows


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    units = [(case,0) for case in CASES]+[("ucf101",1),("ucf101",2)]
    for case,seed in units:
        run(case,seed)
    write_table(OUT/"development.csv",[row for c,i in units for row in summary(c,i)])
