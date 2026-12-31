"""Compare Table 1 and the common UCF101 timing cohort from the earlier 29-page study with the fixed policy."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from checks.benchmark_analysis import Row, write_table
from checks.lean_stats import SEEDS, bootstrap, clusters, interval
from checks.rapid_stats import OUT, SOURCE

ARCHIVE = SOURCE.parent
PAIRS = {
    "ucf101": (("ucf101","stage3/final"),),
    "hmdb51": tuple((f"hmdb51_{i}",f"hmdb51/split{i}") for i in (1,2,3)),
    "ssv2": (("ssv2","stage4/full"),)
}


def accuracy(case: str) -> Row:
    n = 4 if case == "ssv2" else 7
    old, new, names, labels = [], [], [], []
    for run, directory in PAIRS[case]:
        with np.load(ARCHIVE/directory/"joint.npz") as earlier:
            names.append(earlier["ids"])
            labels.append(earlier["labels"])
            old.append(np.stack([[earlier[f"splitv_s{s}/t{i}__pred"] for i in range(n)] for s in SEEDS]))
        current = []
        for seed in SEEDS:
            with np.load(SOURCE/run/f"seed{seed}/accuracy.npz") as z:
                if not np.array_equal(names[-1],z["ids"]) or not np.array_equal(labels[-1],z["labels"]):
                    raise ValueError(f"Different evaluation order in {run}, seed {seed}")
                current.append(z["predictions"][z["families"].tolist().index("quota")])
        new.append(np.stack(current))
    y = np.stack(labels)
    groups, total = clusters(case,np.stack(names),y)
    correct = np.stack((np.stack(old), np.stack(new)),axis=2) == y[:,None,None,None,:]
    base, now = correct.mean((0,1,3,4))*100
    draws = bootstrap(correct,groups,total).mean((1,3))
    lo,hi = interval(draws[:,1]-draws[:,0])
    return {"case":case,"groups":total,"original_recurrent_pct":base,"compact_fixed_pct":now,
            "difference_pp":now-base,"lo_pp":lo,"hi_pp":hi}


def rows(file: Path) -> list[dict[str,str]]:
    with file.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def timing() -> list[Row]:
    history = ARCHIVE/"stage5"
    ids = [r["id"] for r in rows(history/"timing_ids.csv") if r["common"]=="True"]
    if len(ids)!=448 or len(set(ids))!=448:
        raise ValueError("Missing historical timing identities")
    prior = rows(history/"common_clip_trials.csv")
    result: list[Row] = []
    for r in rows(OUT/"comparison.csv"):
        if r["case"]!="ucf101" or r["family"] not in ("quota","rapid_rlt"):
            continue
        old = ("splitv_" if r["family"]=="quota" else "rlt_")+r["tau"]
        cohort = [k for k in prior if k["method"]==old and k["bs"]==r["bs"] and k["layout"]=="packed"]
        if len(cohort)!=3:
            raise ValueError(f"Missing prior records for {old}, batch {r['bs']}")
        for s in SEEDS:
            path = SOURCE/"ucf101"/f"seed{s}"/"timing"/f"{r['bs']}_{r['target']}_{r['family']}_0.json"
            if json.loads(path.read_bytes())["ids"]!=ids:
                raise ValueError(f"Different timing cohort in {path}")
        previous = median(float(k["ms_clip"]) for k in cohort)
        result.append({"bs":r["bs"],"tau":r["tau"],"original":old,"current":r["family"],
                       "old_tokens":median(float(k["tokens"]) for k in cohort),"new_tokens":r["timed_tokens"],
                       "old_selection_ms":median(float(k["selection_ms"]) for k in cohort),
                       "new_selection_ms":r["selection_ms"],"old_staged_ms":previous,"new_staged_ms":r["staged_ms"],
                       "staged_saved_pct":100*(1-float(r["staged_ms"])/previous),"new_direct_ms":r["ms_clip"]})
    if len(result)!=42:
        raise ValueError("Expected 42 historical comparisons")
    return result


if __name__=="__main__":
    write_table(OUT/"historical_accuracy.csv",[accuracy(c) for c in PAIRS])
    write_table(OUT/"historical_timing.csv",timing())
