"""Training-only patch projection, ranking and precision checks, before starting any new fit."""

from __future__ import annotations

import json
from statistics import median

import torch
from torch import Tensor

from splitv import rapid_embed as emb
from splitv import rapid_policy as policy
from splitv.common import autocast, seed_all
from splitv.cuda_benchmark import stamp
from splitv.lean_features import fine_embed
from splitv.lean_student import actions
from splitv.splitv_policy import actions_to_valid
from splitv.train_video import load_video_backbone
from splitv.video_data import Normalizer
from splitv.video_vit import N_FULL

from .lean_data import batches, spec, training
from .parallel import DEVICE
from .parallel_audit import synthetic


def error(a: Tensor, b: Tensor) -> dict[str, float]:
    delta = (a-b).abs()
    return {"max": float(delta.max()), "rms": float(delta.square().mean().sqrt()),
            "change": float((delta != 0).float().mean())}


def quota_reference(scores: Tensor, mu: float, q: policy.Quota) -> Tensor:
    reuse, parent, child = scores.flatten(1, 2).unbind(-1)
    utility = torch.maximum(parent-mu, child-4*mu) - reuse
    utility[:, :49] = 1.e20
    keep = utility.argsort(descending=True, stable=True).argsort() < q.active
    prefer = (child-parent).masked_fill(~keep, -1.e20)
    fine = prefer.argsort(descending=True, stable=True).argsort() < q.split
    return actions_to_valid((keep.long() + fine.long()).view(-1, 8, 49))


@torch.no_grad()
def main() -> None:
    seed_all(0)
    s = spec("ucf101", 0)
    model = load_video_backbone(s.backbone, DEVICE)
    w = emb.prepare(model)
    pool, ops = policy.compile_pool(), policy.compile_decisions()
    clips, _, _ = next(batches(s, training(s, 32), 32, 0))
    for frames in (clips[:1], synthetic(), clips[:8], clips):
        x = Normalizer(DEVICE)(frames)[0]
        b = len(x)
        with autocast(DEVICE, True):
            c, f = model.embed(x)
            parent, fine = emb.both(w,x)
            raw = emb.raw_fine(w,x)
            if not torch.equal(emb.add_fine(w,raw),fine):
                raise ValueError("Rapid children differ by projection path")
            idx = torch.randperm(b*392, device=DEVICE, dtype=torch.int32)[:b*217]
            sub = emb.selected(w,x,raw,idx)
            sd = error(sub, parent.view(-1,384)[idx.long()])
            cd, fd = error(c,parent),error(f,fine)
            print(json.dumps({"bs":b, "coarse":cd,"fine":fd,"subset":sd}))
            if any(not torch.isfinite(z).all() for z in (parent,fine,sub)):
                raise ValueError("Nonfinite projection")
            if cd["rms"] > 0.025 or fd["rms"] > 0.025 or sd["rms"] > 0.02:
                raise ValueError("Large projection drift, inspect patch order")
            avg, disp = policy.features(pool,raw,w.coarse_pos)
            y = raw.float().view(b,8,49,4,384)
            torch.testing.assert_close(avg, y.mean(-2)+w.coarse_pos, rtol=0.,atol=1e-6)
            ideal = (y-y.mean(-2,keepdim=True)).square().sum((-1,-2)) / y.square().sum((-1,-2)).clamp_min(1e-8)
            torch.testing.assert_close(disp,ideal,rtol=1e-5,atol=1e-6)
            for logits in (torch.randn(b,8,49,3,device=DEVICE), torch.zeros(b,8,49,3,device=DEVICE)):
                logits[:,0,:,0] = -1.e4
                for t, price in zip(s.fractions, s.prices, strict=True):
                    q = policy.allocation(t,t*230)
                    a = policy.decide(ops,logits,price,q)
                    r = policy.decide(ops,logits,price,None)
                    torch.testing.assert_close(a,quota_reference(logits,price,q))
                    torch.testing.assert_close(r,actions_to_valid(actions(logits,logits.new_tensor([0,1,4]),logits.new_tensor(price))))
                    if (a.sum((1,2,3)) != round(N_FULL*t)).any():
                        raise ValueError("Quota count drift")
            keys = {"full":lambda:model.embed(x), "fine":lambda:fine_embed(model,x),
                    "rapid_full":lambda:emb.both(w,x), "rapid_fine":lambda:emb.raw_fine(w,x),
                    "proxy":lambda:policy.features(pool,raw,w.coarse_pos),
                    "quota":lambda:policy.decide(ops,logits,price,q)}
            readings: dict[str,float] = {}
            for name,fn in keys.items():
                for _ in range(3):
                    fn()
                values: list[float] = []
                for _ in range(9):
                    start = stamp()
                    for _ in range(4):
                        fn()
                    values.append((stamp()-start)*250/b)
                readings[name] = median(values)
            print(json.dumps({"bs":b,"ms":readings,"peak_mib":torch.cuda.max_memory_allocated()/2**20}))


if __name__ == "__main__":
    main()
