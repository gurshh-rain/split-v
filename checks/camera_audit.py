"""Pair camera subgroups from the initial RTX report with predictions from the frozen CUDA study."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from .benchmark_analysis import Row, write_table
from .hmdb_analysis import camera_code
from .job import ROOT, digest
from .lean_stats import HMDB, SEEDS, bootstrap, interval
from .rapid_summary import FAMILIES
from .reproduction import Curve
from .series import read
from .ucf_details import FINAL, IDs, Mask, camera

COHORTS = {"ucf101":(("ucf101",FINAL),),
           "hmdb51":tuple((c,ROOT/f"hmdb51/split{c[-1]}") for c in HMDB),
           "ssv2":(("ssv2",ROOT/"stage4/full"),)}
NAMES = ("previous_rlt","recurrent",*FAMILIES)


class Split(NamedTuple):
    ids: IDs
    groups: dict[str,Mask]
    values: Curve
    fractions: Curve


def strata(case: str, src: Path, ids: IDs, y: NDArray[np.int64]) -> dict[str,Mask]:
    if case in HMDB:
        moving = np.array([camera_code(str(k))=="cm" for k in ids])
        return {"still":~moving,"moving":moving}
    if case=="ucf101":
        motion,cuts,_ = camera(ids,y,read(src/"joint.json")["calibration_ids"])
    else:
        with np.load(src/"motion_views.npz") as val, np.load(src/"motion_train.npz") as train:
            if not np.array_equal(ids,val["ids"]) or not np.array_equal(y,val["labels"]):
                raise ValueError("Mismatched SSv2 camera evaluation IDs")
            cuts = np.nanquantile(train["displacement"],[1/3,2/3])
            if (not np.array_equal(cuts,train["cuts"]) or len(set(train["ids"]))!=1000
                    or np.intersect1d(ids,train["ids"]).size):
                raise ValueError("Invalid SSv2 training boundaries")
            motion = val["displacement"]
    valid = np.isfinite(motion)
    return {"low":valid & (motion<=cuts[0]),"high":valid & (motion>=cuts[1]),
            "middle":valid & (motion>cuts[0]) & (motion<cuts[1])}


def split(base: Path, case: str, src: Path) -> Split:
    n = 4 if case=="ssv2" else 7
    values: list[Curve] = []
    grid: list[Curve] = []
    with np.load(src/"joint.npz") as old:
        ids,y = old["ids"],old["labels"]
        groups = strata(case,src,ids,y)
        for seed in SEEDS:
            directory = base/case/f"seed{seed}"
            path = directory/"accuracy.npz"
            job = "test.json" if base.name=="rapid" else "full.json"
            if digest(path)!=read(directory/job)["peak"][-1]["sha256"]:
                raise ValueError(f"Changed predictions in {path}")
            with np.load(path) as z:
                if (not np.array_equal(ids,z["ids"]) or not np.array_equal(y,z["labels"])
                        or z["families"].tolist()!=list(FAMILIES) or len(set(ids))!=len(ids)):
                    raise ValueError(f"Unmatched videos in {directory}")
                grid.append(z["fractions"])
                legacy = ("rlt" if case=="ucf101" else f"rlt_s{seed}",f"splitv_s{seed}")
                pred = np.stack([[old[f"{k}/t{t}__pred"] for t in range(n)] for k in legacy])
                tok = np.stack([[old[f"{k}/t{t}__tokens"] for t in range(n)] for k in legacy])
                values.append(np.stack((100.*(np.concatenate((pred,z["predictions"]))==y),
                                        np.concatenate((tok,z["lengths"])))))
    if any(not np.array_equal(g,grid[0]) for g in grid):
        raise ValueError(f"Target mismatch in {case}")
    return Split(ids,groups,np.mean(values,axis=0),grid[0])


def analyze(case: str, splits: list[Split], group: str) -> list[Row]:
    selected = [s.groups[group] for s in splits]
    ids = [s.ids[m] for s,m in zip(splits,selected,strict=True)]
    keys = [[k.rsplit("_c",1)[0] if case=="ucf101" else k for k in row] for row in ids]
    unique,index = np.unique(np.concatenate(keys),return_inverse=True)
    inv = np.split(index,np.cumsum([len(row) for row in ids])[:-1])
    cols = [s.values[...,m] for s,m in zip(splits,selected,strict=True)]
    scores,tokens = np.mean([v.mean(-1) for v in cols],axis=0)
    # Reuse the same resampled groups in each split, preserving recurring HMDB videos.
    draws = np.mean([bootstrap((v[0]/100.)[None],idx[None],len(unique))
                     for v,idx in zip(cols,inv,strict=True)],axis=0)
    targets = np.mean([s.fractions for s in splits],axis=0)
    out: list[Row] = []
    for label,t in [("pooled",slice(None)),*((str(i),slice(i,i+1)) for i in range(len(targets)))]:
        acc = scores[:,t].mean(1)
        costs = tokens[:,t].mean(1)
        sample = draws[:,:,t].mean(-1)
        old_gap = acc[1]-acc[0]
        old_draw = sample[:,1]-sample[:,0]
        for name in ("recurrent","lean","rapid_full","sparse","quota","quota_full"):
            i = NAMES.index(name)
            j = 0 if name=="recurrent" else NAMES.index("rapid_rlt")
            reps = sample[:,i]-sample[:,j]
            lo,hi = interval(reps)
            change_lo,change_hi = interval(reps-old_draw)
            out.append({"case":case,"group":group,"observations":sum(map(len,ids)),
                        "videos":len(set(np.concatenate(ids))),"clusters":len(unique),
                        "target":label,"fraction":targets[t].mean(),"family":name,"control":NAMES[j],
                        "top1":acc[i],"rlt_top1":acc[j],"gap_pp":acc[i]-acc[j],"lo_pp":lo,"hi_pp":hi,
                        "tokens":costs[i],"rlt_tokens":costs[j],"token_pct":100*(costs[i]/costs[j]-1),
                        "change_in_gap_pp":acc[i]-acc[j]-old_gap,
                        "change_lo_pp":change_lo,"change_hi_pp":change_hi})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("study",choices=("rapid","batch64"))
    args = parser.parse_args()
    out = Path("reports")/(args.study+"_study")/"camera.csv"
    rows: list[Row] = []
    for name,settings in COHORTS.items():
        parts = [split(ROOT/args.study,case,path) for case,path in settings]
        for group in parts[0].groups:
            rows.extend(analyze(name,parts,group))
    out.parent.mkdir(exist_ok=True,parents=True)
    write_table(out,rows)


if __name__=="__main__":
    main()
