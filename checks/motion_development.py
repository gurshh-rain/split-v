"""Audit the locked allocation on development data without repeating model selection.

For the composite rows, reuse each training clip's measured output from the
corresponding intervention. These estimates describe choices, not timing.
Actual full-set predictions always use a new packed forward pass.
"""
from __future__ import annotations

import numpy as np
import torch

from .benchmark_analysis import Row, write_table
from .flux_fit import BASE
from .lean_data import CASES
from .motion_cache import ROOT
from .motion_features import Bounds, OUT, foreground, protected_groups
from .series import read


def comparisons(case: str,seed: int) -> list[Row]:
    cfg = read(ROOT/"locked.json")["cases"][case]
    if (cfg["moving"],cfg["ranking"])!=("base","base"):
        raise ValueError("This comparison covers unchanged upper ranking only")
    fractions = read(BASE/case/f"seed{seed}"/"locked.json")["fractions"]
    with np.load(ROOT/case/"train.npz") as z:
        raw = torch.from_numpy(z["raw"])
        groups = protected_groups(raw,Bounds(*cfg["bounds"]))
        small = foreground(raw).numpy()
    with np.load(ROOT/case/f"pilot{seed}.npz") as z:
        arms = z["variants"].tolist()
        x = z["values"]
    reference = x[:,0]
    if not np.array_equal(x[:,:,5],np.broadcast_to(x[:,0:1,5],x[:,:,5].shape)):
        raise ValueError(f"Different original routing among interventions in {case}")
    chosen = np.stack([x[t,arms.index([name,"base"])] for t,name in enumerate(cfg["trim"])])
    experiments = {name:x[:,arms.index([name,"base"])] for name in ("base","mild","reuse","coarse")}
    experiments.update({"scheduled":chosen,"guarded":np.where(small[None,None,:],reference,chosen)})
    idx = np.arange(len(small))
    rows: list[Row] = []
    for cohort,d in (("calibration",idx<512),("probe",idx>=512),("training",idx>=0)):
        for group,m in (("all",idx>=0),("calm",groups["calm"].numpy()),("strong_child",small)):
            sel = d&m
            for variant,data in experiments.items():
                for i in range(-1,len(fractions)):
                    k = slice(None) if i<0 else slice(i,i+1)
                    avg = data[k][:,:,sel].mean((0,2),dtype=float)
                    ref = reference[k][:,:,sel].mean((0,2),dtype=float)
                    acc,loss,tokens,active,split,_ = avg
                    rows.append({"case":case,"seed":seed,"cohort":cohort,"group":group,
                                 "target":"pooled" if i<0 else str(i),"variant":variant,"clips":int(sel.sum()),
                                 "top1":acc*100,"gap_pp":(acc-ref[0])*100,"loss":loss,"loss_change":loss-ref[1],
                                 "tokens":tokens,"delta_tokens":tokens-ref[2],"reuse":392-active,
                                 "coarse":active-split,"split":split})
    return rows


if __name__=="__main__":
    write_table(OUT/"development_by_target.csv",
                [v for c in CASES for i in (range(3) if c=="ucf101" else [0]) for v in comparisons(c,i)])
