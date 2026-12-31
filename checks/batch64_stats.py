"""Recalculate all batch-64 accuracy intervals and compare regrouped predictions by identity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .benchmark_analysis import Row, write_table
from .job import ROOT, digest
from .lean_stats import CASES, HMDB, SEEDS, Result
from .rapid_stats import SOURCE, Tables, summarize
from .rapid_summary import FAMILIES
from .series import completed, read

BASE = ROOT/"batch64"
OUT = Path("reports/batch64_study")


def load(case: str, seed: int) -> tuple[Result,list[Row]]:
    ref = SOURCE/case/f"seed{seed}"
    run = BASE/case/f"seed{seed}"
    file = run/"accuracy.npz"
    lock = read(ref/"locked.json")
    logs = completed(f"batch64/{case}/seed{seed}/full")
    if digest(file)!=logs["peak"][-1]["sha256"]:
        raise ValueError(f"Changed predictions at {file}")
    rows: list[Row] = []
    with np.load(file) as z,np.load(ref/"accuracy.npz") as old:
        if (int(z["batch"])!=64 or str(z["code"])!=digest(Path("checks/batch64_eval.py"))
                or str(z["lock"])!=digest(ref/"locked.json") or str(z["historical"])!=digest(ref/"accuracy.npz")
                or tuple(z["families"])!=FAMILIES or any(not np.array_equal(z[k],old[k])
                for k in ("ids","labels","families","taus","fractions"))):
            raise ValueError(f"Archive identity or model mismatch at {file}")
        result = Result(z["ids"],z["labels"],FAMILIES,z["predictions"],z["lengths"],z["taus"],z["fractions"])
        masks,old_masks = z["masks"],old["masks"]
        before,counts = old["predictions"],old["lengths"]
        if (masks.shape!=old_masks.shape or masks.dtype!=np.uint8 or not np.isfinite(z["margins"]).all()
                or result.predictions.shape!=before.shape or result.predictions.min()<0
                or result.predictions.max()>result.labels.max() or result.lengths.shape!=counts.shape
                or not np.array_equal(masks[0],masks[2])):
            raise ValueError(f"Malformed predictions or changed RLT masks in {file}")
        for i,method in enumerate(FAMILIES):
            for t,fraction in enumerate(result.fractions):
                a = np.unpackbits(masks[i,t],axis=1).reshape(-1,8,49,5)
                if (not (a[:,0,:,:1]|a[:,0,:,1:]).all() or (a[...,0]&a[...,1:].any(-1)).any()
                        or not np.array_equal(a.sum((1,2,3)),result.lengths[i,t])):
                    raise ValueError(f"Invalid coverage, overlap or lengths at {file}, {method}, target {t}")
                if method in ("quota","quota_full"):
                    q = lock[method][t]
                    if (not np.all(result.lengths[i,t]==round(fraction*1568))
                            or not np.all(a[...,0].sum((1,2))==q["active"]-q["split"])):
                        raise ValueError(f"Fixed count error at {file}, {method}, target {t}")
                diff = result.predictions[i,t]!=before[i,t]
                drift = (masks[i,t]!=old_masks[i,t]).any(-1)
                delta = (result.predictions[i,t]==result.labels).mean()-(before[i,t]==result.labels).mean()
                rows.append({"case":case,"seed":seed,"family":method,"target":t,"n":len(result.ids),
                             "different_masks":int(drift.sum()),"different_predictions":int(diff.sum()),
                             "different_predictions_same_mask":int((diff & ~drift).sum()),
                             "different_counts":int((result.lengths[i,t]!=counts[i,t]).sum()),
                             "batch64_minus_32_pp":100*delta})
    return result,rows


def main() -> None:
    results = {(d,s):load(d,s) for d in CASES for s in SEEDS}
    tables: list[Tables] = []
    for case in (*CASES,"hmdb51"):
        names = HMDB if case=="hmdb51" else (case,)
        tables.append(summarize(case,SEEDS,[[results[d,s][0] for s in SEEDS] for d in names]))
    OUT.mkdir(parents=True,exist_ok=True)
    for name,columns in zip(Tables._fields,zip(*tables,strict=True),strict=True):
        write_table(OUT/f"{name}.csv",[r for group in columns for r in group])
    drift = [r for _,rows in results.values() for r in rows]
    write_table(OUT/"regrouping.csv",drift)
    print(json.dumps({"evaluations":len(results),"verified_settings":len(drift)}))


if __name__=="__main__":
    main()
