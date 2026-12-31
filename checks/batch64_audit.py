"""Audit the independent batch-64 extension against the saved full and matched cohorts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, quantiles

import numpy as np
from numpy.typing import NDArray

from splitv.study_data import CLASSES

from .batch64_eval import BS
from .batch64_stats import BASE, OUT
from .batch64_timing import plan, schedule, verify
from .benchmark_analysis import Row, write_table
from .job import digest
from .lean_data import FINAL_SIZE, spec
from .lean_stats import HMDB, SEEDS, bootstrap, interval
from .lean_timing import N, PREFIX, Point, Study, read_mask, trial_path
from .rapid_audit import PAIRS, changed_regions
from .rapid_stats import CONTROLS, SOURCE
from .rapid_summary import (AGGREGATES, FAMILIES, IDENTITY, METRICS, REPEATS, Item, accuracy_key,
                            compare, csv_rows, desktop_logs, identity, mean_median, paired_times, telemetry)
from .rapid_train import UNITS
from .series import completed, read

Bits = NDArray[np.uint8]
Outcomes = NDArray[np.bool_]
EXPECTED = 2016


def probes(study: Study) -> list[Row]:
    """Report only independent reference checks, separately from all evaluation predictions."""
    s = study.s
    lines = (study.folder/"full.log").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line)["preflight"] for line in lines if line.startswith('{"preflight"')]
    expected = [BS,7,FINAL_SIZE[s.protocol.corpus]%BS]
    if [v["bs"] for v in records]!=expected or any(
            v["verified_mask_packing_logits"]!=v["bs"]*5*len(s.taus) for v in records):
        raise ValueError(f"Missing or incomplete preflight at {study.folder}")
    return [{"case":s.case,"seed":s.seed,"input":name,**record}
            for name,record in zip(("held_out_training","synthetic","training_tail"),records,strict=True)]


def regroup(study: Study, point: Point, bits: Bits, predictions: list[int], lengths: list[int]) -> Row:
    """Match every earlier timed batch by identity and quantify drift from batch 32."""
    prior = study._replace(folder=SOURCE/study.s.case/f"seed{study.s.seed}")
    for b in (1,8,32):
        old = read(trial_path(prior,point._replace(bs=b)))
        if old["ids"]!=study.ids[PREFIX:] or old["labels"]!=study.labels[PREFIX:]:
            raise ValueError(f"Cohorts differ at {prior.folder}, {b}, {point}")
    mask = read_mask(prior,point._replace(bs=32)).reshape(N,245)
    if hashlib.sha256(mask.tobytes()).hexdigest()!=old["mask_sha256"]:
        raise ValueError(f"Batch-32 mask changed at {prior.folder}, {point}")
    return {"vs32_changed_masks":int((mask!=bits).any(1).sum()),
            "vs32_changed_predictions":int(np.count_nonzero(np.asarray(predictions)!=old["predictions"])),
            "vs32_changed_lengths":int(np.count_nonzero(np.asarray(lengths)!=old["lengths"]))}


def consume(study: Study, warm: list[str], previous: int) -> tuple[list[Row],list[Row],Outcomes]:
    s = study.s
    folder = study.folder
    plans = list(schedule(s.seed,len(s.taus)))
    if (len(list((folder/"timing").glob("*.json")))!=len(plans)
            or len(list((folder/"actions").glob("*.npz")))!=len(plans)//len(REPEATS)):
        raise ValueError(f"Missing or extra primary files at {folder}")
    with np.load(folder/"accuracy.npz",allow_pickle=False) as z:
        lookup = {key:i for i,key in enumerate(z["ids"])}
        idx = [lookup[k] for k in study.ids[PREFIX:]]
        if (len(lookup)!=len(z["ids"]) or len(idx)!=N or z["labels"][idx].tolist()!=study.labels[PREFIX:]
                or tuple(z["families"])!=FAMILIES):
            raise ValueError(f"Cannot align timed samples at {folder}")
        masks = z["masks"][:,:,idx]
        pred = z["predictions"][:,:,idx]
        counts = z["lengths"][:,:,idx]
    correct = np.empty_like(pred,dtype=np.bool_)
    parents: dict[tuple[str,int],float] = {}
    rows: list[Row] = []
    drift: list[Row] = []
    for order,p in enumerate(plans):
        path = trial_path(study,p)
        r = read(path)
        verify(study,p,r,warm,previous)
        previous = int(r["end_ns"])
        if (r["n"]!=N or min(r["predictions"])<0 or max(r["predictions"])>=CLASSES[s.protocol.corpus]
                or len(r["direct_gpu_pct"])!=N//BS or len(r["staged_gpu_pct"])!=N//BS):
            raise ValueError(f"Invalid class or timing array at {path}")
        i,t = FAMILIES.index(p.name),p.index
        if p.repeat==0:
            bits = read_mask(study,p).reshape(N,245)
            parents[p.name,t] = float(np.unpackbits(bits,axis=1)[:,::5].sum()/N)
            correct[i,t] = np.asarray(r["predictions"])==r["labels"]
            drift.append({"case":s.case,"seed":s.seed,"bs":BS,"family":p.name,"target":t,"clips":N,
                          "changed_predictions":int((pred[i,t]!=r["predictions"]).sum()),
                          "changed_lengths":int((counts[i,t]!=r["lengths"]).sum()),
                          "changed_masks":int((masks[i,t]!=bits).any(1).sum()),
                          **regroup(study,p,bits,r["predictions"],r["lengths"])})
        base: Row = {k:r[k] for k in (*IDENTITY,"tau","fraction",*METRICS,"gpu_pct","load_file",
                                     "start_ns","end_ns","source_sha256","accuracy_sha256","mask_sha256")}
        rows.append({**base,"order":order,"tokens":mean(r["lengths"]),"parents":parents[p.name,t],
                     "timed_top1_pct":100*float(correct[i,t].mean())})
    for t in range(len(s.taus)):
        if not np.array_equal(*(read_mask(study,Point(BS,t,k,0)) for k in ("fine_rlt","rapid_rlt"))):
            raise ValueError(f"Different RLT actions for {s.case}, {s.seed}, {t}")
    return rows,drift,correct


def full_pairs(study: Study) -> list[Row]:
    """Quantify mask and prediction changes independently of reference implementation checks."""
    s = study.s
    with np.load(study.folder/"accuracy.npz",allow_pickle=False) as z:
        masks,pred,y,counts = (z[k] for k in ("masks","predictions","labels","lengths"))
    rows: list[Row] = []
    for baseline,name in PAIRS:
        j,i = FAMILIES.index(baseline),FAMILIES.index(name)
        for t in range(len(s.taus)):
            left,right = masks[j,t],masks[i,t]
            same = (left==right).all(1)
            changed = pred[j,t]!=pred[i,t]
            if baseline=="fine_rlt" and not same.all():
                raise ValueError(f"RLT selection changed at {study.folder}, {t}")
            rows.append({"case":s.case,"seed":s.seed,"family":name,"baseline":baseline,"target":t,
                         "clips":len(y),"regions":len(y)*392,"different_regions":changed_regions(left,right),
                         "different_masks":int((~same).sum()),"different_predictions":int(changed.sum()),
                         "different_predictions_same_mask":int((same&changed).sum()),
                         "different_lengths":int((counts[j,t]!=counts[i,t]).sum()),
                         "only_family_correct":int(((pred[i,t]==y)&changed).sum()),
                         "only_baseline_correct":int(((pred[j,t]==y)&changed).sum())})
    return rows


def paired_subset(case: str, ids: list[list[str]], outcomes: Outcomes) -> list[Row]:
    keys = [x.rsplit("_c",1)[0] if case=="ucf101" else x for group in ids for x in group]
    unique,inverse = np.unique(keys,return_inverse=True)
    draws = bootstrap(outcomes,inverse.reshape(len(ids),N),len(unique)).mean(axis=1)
    pct = outcomes.mean((0,1,4))*100
    result: list[Row] = []
    for i,name in enumerate(FAMILIES):
        for ref in CONTROLS:
            if name==ref:
                continue
            j = FAMILIES.index(ref)
            for t in range(pct.shape[1]):
                lo,hi = interval(draws[:,i,t]-draws[:,j,t])
                result.append({"case":case,"bs":BS,"family":name,"target":t,"baseline":ref,
                               "clips_per_split":N,"groups":len(unique),"top1_pct":pct[i,t],
                               "baseline_pct":pct[j,t],"gap_pp":pct[i,t]-pct[j,t],"lo_pp":lo,"hi_pp":hi})
    return result


def summarize(trials: Sequence[Item], out: Path, bs: int) -> list[Row]:
    """Report one row per dataset, target and family, preserving the original decision rule."""
    scores = {accuracy_key(r):r for r in csv_rows(out/"accuracy.csv") if r["target"]!="pooled"}
    gaps = {(accuracy_key(r),r["baseline"]):r for r in csv_rows(out/"paired.csv") if r["target"]!="pooled"}
    data = {identity(r):r for r in trials}
    if len(data)!=len(trials) or len(data)!=EXPECTED:
        raise ValueError(f"Expected {EXPECTED} distinct trials, got {len(data)} from {len(trials)}")
    result: list[Row] = []
    for case in AGGREGATES:
        splits = HMDB if case=="hmdb51" else (case,)
        for t in range(4 if case=="ssv2" else 7):
            groups = {name:[data[d,s,t,bs,name,r] for d in splits for s in SEEDS for r in REPEATS]
                      for name in FAMILIES}
            times = {name:[float(r["ms_clip"]) for r in rows] for name,rows in groups.items()}
            for name,rows in groups.items():
                key = case,"mean",t,name
                score = scores[key]
                metrics = {m:mean_median([float(r[m]) for r in rows]) for m in METRICS}
                q1,q2,q3 = quantiles(times[name],n=4,method="inclusive")
                item: Row = {"case":case,"seed":"mean","target":t,"bs":bs,"family":name,
                             **{k:float(score[k]) for k in ("tau","fraction","top1_pct","tokens")},
                             "paired_repeats":len(rows),"timed_tokens":mean(float(r["tokens"]) for r in rows),
                             "timed_parents":mean(float(r["parents"]) for r in rows),
                             "timed_top1_pct":mean(float(r["timed_top1_pct"]) for r in rows),
                             **metrics,"clips_s":1000/metrics["ms_clip"],"min_ms":min(times[name]),
                             "p25_ms":q1,"median_ms":q2,"p75_ms":q3,"max_ms":max(times[name])}
                for ref in CONTROLS:
                    diff = compare(times[name],times[ref],gaps[key,ref] if ref!=name else None)
                    item.update({ref+"_"+k:v for k,v in diff.items()})
                item["passes"] = (item["rapid_rlt_min_saved_us"]>0 and item["rapid_rlt_lo_pp"]>=0
                                  and item["lean_lo_pp"]>=0)
                result.append(item)
    return result


def flagged(row: Item) -> bool:
    cpu,other = float(row["cpu_median_pct"]),float(row["other_engine_median_pct"])
    return cpu>40 or other>5 or not (math.isfinite(cpu) and math.isfinite(other))


def main() -> None:
    desktop = desktop_logs(BASE)
    samples: dict[str,list[str]] = {}
    correct: dict[tuple[str,int],Outcomes] = {}
    tables: dict[str,list[Row]] = {k:[] for k in ("trials","load","trial_load","batch_drift","preflight",
                                                    "verified_masks","timed_accuracy")}
    end = 0
    for case,seed in UNITS:
        job = completed(f"batch64/{case}/seed{seed}/matched")
        src = Path("checks/batch64_timing.py")
        if job["source_sha256"][src.as_posix()]!=digest(src):
            raise ValueError(f"Timing code changed for {case}, seed {seed}")
        study,clips = plan(spec(case,seed))
        warm = [Path(path).stem for path,_ in clips[:2*BS]]
        rows,drift,outcomes = consume(study,warm,end)
        end = int(rows[-1]["end_ns"])
        if job["peak"][-1]["validated"]!=len(rows) or samples.setdefault(case,study.ids[PREFIX:])!=study.ids[PREFIX:]:
            raise ValueError(f"Different trials or cohorts across seeds of {case}")
        correct[case,seed] = outcomes
        loads,windows = telemetry(study.folder,rows,desktop)
        tables["load"].extend(loads)
        tables["trial_load"].extend(windows)
        tables["trials"].extend(paired_times(rows))
        tables["batch_drift"].extend(drift)
        tables["preflight"].extend(probes(study))
        tables["verified_masks"].extend(full_pairs(study))
    for case in AGGREGATES:
        splits = HMDB if case=="hmdb51" else (case,)
        outcomes = np.stack([[correct[d,s] for s in SEEDS] for d in splits])
        tables["timed_accuracy"].extend(paired_subset(case,[samples[d] for d in splits],outcomes))
    tables["comparison"] = summarize(tables["trials"],OUT,BS)
    if len(tables["trial_load"])!=EXPECTED or len(tables["batch_drift"])!=EXPECTED//len(REPEATS):
        raise ValueError("Missing load windows or action sets")
    for name,rows in tables.items():
        write_table(OUT/f"{name}.csv",rows)
    print(json.dumps({"trials":len(tables["trials"]),"flagged":sum(map(flagged,tables["trial_load"])),
                      "settings":len(tables["comparison"]),"completed":True}))


if __name__=="__main__":
    main()
