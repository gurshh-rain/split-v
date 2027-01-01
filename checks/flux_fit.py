"""Training-only latency-aware distillation and two per-clip operating points per budget."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from splitv.common import seed_all
from splitv.lean_student import Student, actions, calibrate
from splitv.rapid_policy import allocation
from splitv.train_video import load_video_backbone

from .flux_profile import BASE
from .job import digest
from .lean_data import CASES, Spec, spec
from .lean_fit import Examples, imitate, take, teacher_policy
from .parallel import DEVICE
from .rapid_fit import RESERVE, cache, folder
from .rapid_train import verify
from .series import SEEDS, completed, read

EPOCHS = 10
PROFILE = BASE/"profile.json"


def dest(s: Spec) -> Path:
    return BASE/s.case/f"seed{s.seed}"


def coefficients() -> list[float]:
    """Fit measured 32/64 transformer time to retained fraction and its square."""
    data = read(PROFILE)["records"]
    design: list[list[float]] = []
    times: list[float] = []
    for row in data:
        if row["batch"] in (32,64):
            for name in ("eager","reduced","fewer_parents"):
                fraction = row["counts"][name][0]/1568
                design.append([1.,fraction,fraction**2])
                times.append(median(r[3] for r in row["stage_ms"][name]))
    coef,_,rank,_ = np.linalg.lstsq(design,times,rcond=None)
    if rank!=3 or len(times)!=24 or coef[1]<=0 or coef[1]+2*coef[2]<=0:
        raise ValueError(f"Invalid measured latency curve {coef}, {len(times)} points")
    return coef.tolist()


def motion_score(log_diff: Tensor, threshold: float) -> Tensor:
    """Combine overall change with concentrated motion on a small part of the frame."""
    counts = (log_diff[:,1:]>threshold).sum((1,3),dtype=torch.int32)
    return counts.sum(1,dtype=torch.int32)+counts.amax(1)*4


def cutoffs(data: Examples, s: Spec) -> tuple[list[float],list[int]]:
    logs = [float(np.log(tau+.001)) for tau in s.taus]
    values = [motion_score(data.diff,t) for t in logs]
    return logs,[int(x.median()) for x in values]


def train(net: Student, data: Examples, prices: Tensor, log_tau: Tensor, cuts: Tensor,
          target: Tensor, curve: list[float]) -> list[float]:
    """Fine-tune the student with a measured latency overrun loss on soft allocations."""
    _,linear,quadratic = curve
    optimizer = torch.optim.AdamW(net.parameters(),lr=3.e-4,weight_decay=.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,EPOCHS,eta_min=2.e-5)
    losses: list[float] = []
    for epoch in range(EPOCHS):
        epoch_loss: list[Tensor] = []
        for idx in torch.randperm(len(data.parent),device=DEVICE).split(32):
            batch = take(data,idx)
            k = torch.randint(len(prices),(len(idx),),device=DEVICE)
            mu = prices[k]
            pred = net(batch.parent,batch.cos,batch.diff)
            raw = (batch.diff[:,1:]>log_tau[k,None,None,None]).sum((1,3),dtype=torch.int32)
            light = raw.sum(1,dtype=torch.int32)+raw.amax(1)*4<=cuts[k]
            budget = target[k,light.logical_not().long()]
            soft = ((pred-mu[:,None,None,None]*net.cost)*2).softmax(-1)
            work = (soft*net.cost).sum(-1).mean((1,2))/4
            extra = (work-budget)*(linear+quadratic*(work+budget))
            penalty = F.relu(extra).square().mean()
            reuse = F.smooth_l1_loss((pred[...,0]-pred[...,1])[:,1:],
                                     (batch.teacher[...,0]-batch.teacher[...,1])[:,1:],beta=.25)
            split = F.smooth_l1_loss(pred[...,2]-pred[...,1],batch.teacher[...,2]-batch.teacher[...,1],beta=.25)
            loss = imitate(pred,batch.teacher,net.cost,mu)+.08*(reuse+split)+.075*penalty
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            epoch_loss.append(loss.detach())
        schedule.step()
        losses.append(float(torch.stack(epoch_loss).mean()))
        print(json.dumps({"epoch":epoch+1,"loss":losses[-1]}),flush=True)
    return losses


def run(s: Spec) -> None:
    verify(s.case,s.seed)
    seed_all(s.seed)
    old = folder(s)
    lock = read(old/"locked.json")
    curve = coefficients()
    if completed("flux/pilot_cost")["peak"][-1]["settings"]!=16:
        raise ValueError("Incomplete training latency data")
    out = dest(s)
    out.mkdir(exist_ok=True,parents=True)
    model = load_video_backbone(s.backbone,DEVICE)
    data = cache(s,model,teacher_policy(s))
    if data.ids!=lock["calibration_ids"]+lock["train_ids"]+lock["validation_ids"]:
        raise ValueError(f"Changed training identities for {s.case}")
    net = Student().to(DEVICE)
    net.load_state_dict(torch.load(old/"student.pt",map_location=DEVICE,weights_only=True))
    logs,cuts = cutoffs(data.cal,s)
    # Match the original upper budget. Reduce work on the quieter half, more at low budgets.
    # Keep 80-86% on that branch. The increment is shared across clips for exact graph sizing.
    menus = [[round(f*1568*(.78+.10*f)),round(f*1568)] for f in s.fractions]
    budgets = net.cost.new_tensor(menus)/1568
    prices = net.cost.new_tensor(lock["prices"])
    losses = train(net,data.train,prices,net.cost.new_tensor(logs),net.cost.new_tensor(cuts),budgets,curve)
    net.eval()
    with torch.no_grad():
        c = data.cal
        scores = net(c.parent,c.cos,c.diff)
        mu,achieved = calibrate(scores,net.cost,s.fractions)
        buckets = []
        rates = []
        for i,pair in enumerate(menus):
            light = motion_score(c.diff,logs[i])<=cuts[i]
            rates.append(float(light.float().mean()))
            if min(rates[-1],1-rates[-1])<.15:
                raise ValueError(f"Collapsed training buckets {s.case} {i} {rates[-1]}")
            quotas = []
            for n,subset in zip(pair,(light,~light),strict=True):
                # Use a calibrated split fraction for each branch, subject to exact token coverage.
                sub = scores[subset]
                lo,hi = -64.,64.
                for _ in range(22):
                    midpoint = (lo+hi)/2
                    a = actions(sub,net.cost,net.cost.new_tensor(midpoint))
                    if float(net.cost[a].sum((1,2)).float().mean())>n:
                        lo = midpoint
                    else:
                        hi = midpoint
                split = float((a==2).sum((1,2)).float().mean())
                q = allocation(n/1568,split)
                if q.tokens!=n:
                    raise ValueError(f"Wrong integer count at {n}")
                quotas.append(q._asdict())
            buckets.append(quotas)
    path = out/"student.pt"
    with path.open("xb") as stream:
        torch.save(net.state_dict(),stream)
    inputs = [old/"locked.json",old/"student.pt",s.backbone,path,PROFILE,Path(__file__),
              Path("checks/rapid_fit.py"),Path("checks/flux_profile.py")]
    frozen = {"case":s.case,"seed":s.seed,"curve_ms":curve,"epochs":EPOCHS,"losses":losses,
              "prices":mu,"achieved":achieved,"buckets":buckets,"cuts":cuts,"log_tau":logs,
              "low_rates":rates,"taus":s.taus,"fractions":s.fractions,"calibration_ids":data.ids[:512],
              "train_ids":data.ids[512:-RESERVE],"validation_ids":data.ids[-RESERVE:],
              "sha256":{p.as_posix():digest(p) for p in inputs}}
    with (out/"locked.json").open("x",encoding="utf8") as f:
        json.dump(frozen,f,allow_nan=False,indent=2)
    print(json.dumps({"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"buckets":buckets,
                      "low_rates":rates,"fit":s.case,"seed":s.seed,"lock":digest(out/"locked.json")}))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case",choices=CASES)
    parser.add_argument("seed",type=int,choices=SEEDS)
    args = parser.parse_args()
    run(spec(args.case,args.seed))
