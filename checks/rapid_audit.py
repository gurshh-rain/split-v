"""Trace classification changes to matched masks and compare timing cohorts at each actual batch size."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .benchmark_analysis import Row, write_table
from .job import digest
from .lean_stats import HMDB, SEEDS, bootstrap
from .rapid_stats import CONTROLS, OUT, PRIOR, SOURCE, read_result
from .rapid_summary import AGGREGATES, FAMILIES, N
from .series import read

Bits = NDArray[np.uint8]
POPCOUNT = np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1,dtype=np.uint8)
PAIRS = (("fine_rlt","rapid_rlt"),("lean","rapid_full"),("rapid_full","sparse"),
         ("sparse","quota"),("rapid_full","quota_full"),("quota_full","quota"))


def changed_regions(a: Bits, b: Bits) -> int:
    return int(np.unpackbits(a ^ b,axis=1).reshape(len(a),392,5).any(axis=2).sum())


def full(path: Path, case: str, seed: int) -> list[Row]:
    prior = PRIOR/case/f"seed{seed}"/"accuracy.npz"
    read_result(path,case)
    with np.load(path) as saved:
        if (str(saved["historical"]) != digest(prior) or str(saved["lock"]) != digest(path.parent/"locked.json")
                or str(saved["code"]) != digest(Path("checks/rapid_eval.py"))):
            raise ValueError(f"Evaluation inputs differ at {path}")
        families = tuple(saved["families"].tolist())
        pred,y,lengths,masks,margin = (saved[k] for k in ("predictions","labels","lengths","masks","margins"))
    if (families != FAMILIES or masks.shape != (*pred.shape,245) or masks.dtype != np.uint8
            or margin.shape != pred.shape or not np.isfinite(margin).all() or margin.min()<0):
        raise ValueError(f"Malformed mask or margin records at {path}")
    rows: list[Row] = []
    lock = read(path.parent/"locked.json")
    excluded = set(lock["calibration_ids"]+lock["train_ids"]+lock["validation_ids"])
    with np.load(path) as z:
        if excluded.intersection(z["ids"]):
            raise ValueError(f"Overlapping development and evaluation IDs at {path}")
    for t,target in enumerate(lock["fractions"]):
        parents: list[NDArray[np.int64]] = []
        for i,family in enumerate(families):
            if not np.array_equal(POPCOUNT[masks[i,t]].sum(1),lengths[i,t]):
                raise ValueError(f"Saved lengths disagree at {path} {family} target {t}")
            bits = np.unpackbits(masks[i,t],axis=1).reshape(-1,8,49,5)
            if (not (bits[:,0,:,:1] | bits[:,0,:,1:]).all()
                    or (bits[...,0] & bits[...,1:].any(-1)).any()):
                raise ValueError(f"Invalid mask coverage at {path}, {family}, target {t}")
            parents.append(bits[...,0].sum((1,2),dtype=np.int64))
            if family in ("quota","quota_full"):
                rule = lock[family][t]
                if (not np.all(lengths[i,t]==round(target*1568))
                        or not np.all(parents[-1]==rule["active"]-rule["split"])):
                    raise ValueError(f"Fixed-budget error at {path}, {family}, target {t}")
        for baseline,name in PAIRS:
            j,i = families.index(baseline),families.index(name)
            m1,m2 = masks[j,t],masks[i,t]
            same = (m1==m2).all(1)
            changed = pred[j,t]!=pred[i,t]
            if baseline=="fine_rlt" and not same.all():
                raise ValueError(f"RLT changed its selection at {path}")
            rows.append({"case":case,"seed":seed,"target":t,"fraction":target,
                         "baseline":baseline,"family":name,"clips":len(y),"regions":len(y)*392,
                         "different_regions":changed_regions(m1,m2),"different_masks":int((~same).sum()),
                         "different_predictions":int(changed.sum()),
                         "different_predictions_same_mask":int((same & changed).sum()),
                         "different_lengths":int((lengths[j,t]!=lengths[i,t]).sum()),
                         "parents":int(parents[i].sum()),"baseline_parents":int(parents[j].sum()),
                         "only_family_correct":int(((pred[i,t]==y)&changed).sum()),
                         "only_baseline_correct":int(((pred[j,t]==y)&changed).sum())})
    return rows


def timed(case: str, bs: int) -> tuple[list[Row],list[Row]]:
    splits = HMDB if case=="hmdb51" else (case,)
    count = 4 if case=="ssv2" else 7
    outcomes = np.zeros((len(splits),3,len(FAMILIES),count,N),dtype=bool)
    sources: list[list[str]] = []
    drift: list[Row] = []
    for d,split in enumerate(splits):
        names: list[str] = []
        for seed in SEEDS:
            folder = SOURCE/split/f"seed{seed}"
            with np.load(folder/"accuracy.npz") as z:
                lookup = {name:i for i,name in enumerate(z["ids"])}
                y,pred,lengths,masks = (z[key] for key in ("labels","predictions","lengths","masks"))
            for i,family in enumerate(FAMILIES):
                for t in range(count):
                    key = f"{bs}_{t}_{family}"
                    r = read(folder/"timing"/f"{key}_0.json")
                    if not names:
                        names = r["ids"]
                    idx = [lookup[k] for k in names]
                    with np.load(folder/"actions"/f"{key}.npz") as saved:
                        if r["ids"]!=names or saved["ids"].tolist()!=names or y[idx].tolist()!=r["labels"]:
                            raise ValueError(f"Misaligned timing subset at {folder}/{key}")
                        packed = saved["packed"].reshape(N,245)
                    outcomes[d,seed,i,t] = y[idx]==r["predictions"]
                    drift.append({"case":split,"seed":seed,"bs":bs,"family":family,"target":t,
                                  "clips":N,"changed_predictions":int((pred[i,t,idx]!=r["predictions"]).sum()),
                                  "changed_lengths":int((lengths[i,t,idx]!=r["lengths"]).sum()),
                                  "changed_masks":int((masks[i,t,idx]!=packed).any(1).sum())})
        sources.append([key.rsplit("_c",1)[0] if case=="ucf101" else key for key in names])
    unique,inv = np.unique(np.asarray(sources).ravel(),return_inverse=True)
    draws = bootstrap(outcomes,inv.reshape(len(splits),N),len(unique)).mean(axis=1)
    means = outcomes.mean((0,1,4))*100
    rows: list[Row] = []
    for i,family in enumerate(FAMILIES):
        for baseline in CONTROLS:
            if family==baseline:
                continue
            j = FAMILIES.index(baseline)
            for t in range(count):
                lo,hi = np.percentile(draws[:,i,t]-draws[:,j,t],[2.5,97.5])
                rows.append({"case":case,"bs":bs,"family":family,"target":t,"baseline":baseline,
                             "clips_per_split":N,"groups":len(unique),"top1_pct":means[i,t],
                             "baseline_pct":means[j,t],"gap_pp":means[i,t]-means[j,t],"lo_pp":lo,"hi_pp":hi})
    return rows,drift


def main() -> None:
    pairs = [r for case in ("ucf101",*HMDB,"ssv2") for seed in SEEDS
             for r in full(SOURCE/case/f"seed{seed}/accuracy.npz",case,seed)]
    write_table(OUT/"verified_masks.csv",pairs)
    repeated = [timed(case,bs) for case in AGGREGATES for bs in (1,8,32)]
    write_table(OUT/"timed_accuracy.csv",[r for rows,_ in repeated for r in rows])
    write_table(OUT/"batch_drift.csv",[r for _,rows in repeated for r in rows])
    print(json.dumps({"mask_pairs":len(pairs),"completed":True}))


if __name__ == "__main__":
    main()
