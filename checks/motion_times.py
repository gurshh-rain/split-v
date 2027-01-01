"""Validate the timing comparison and publish per-repeat and equally weighted tables."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from functools import cache
from pathlib import Path
from statistics import mean, median

import numpy as np

from splitv.cuda_benchmark import STEPS

from .benchmark_analysis import Row, write_table
from .flux_fit import BASE
from .lean_timing import REPEATS, Record
from .motion_cache import ROOT
from .reproduction import Curve
from .series import read

OUT = Path("reports/motion_study/timing")
METHODS = ("rlt","flux","candidate")
PAIRS = (("candidate","flux"),("candidate","rlt"),("flux","rlt"))


@cache
def counters(name: str) -> Curve:
    data = np.loadtxt(ROOT/name,delimiter=",",skiprows=1,ndmin=2)
    if data.shape[1]!=7 or len(data)<2 or not np.isfinite(data).all() or (np.diff(data[:,0])<=0).any():
        raise ValueError(f"Invalid WDDM telemetry in {name}")
    return data


def window(log: str, start: int, end: int) -> Row:
    """Counter deltas refer to the preceding interval, which may span multiple trials."""
    data = counters(log)
    stamps = data[:,0]
    a,b = start/1e6,end/1e6
    overlap = data[1:][(stamps[:-1]<b)&(stamps[1:]>a)]
    cpu = overlap[overlap[:,5]>=0,5]
    return {"timestamps_inside":int(((stamps>=a)&(stamps<=b)).sum()),"overlap_intervals":len(overlap),
            "invalid_counters":int(overlap[:,4].sum()),
            "other_engine_peak_pct":float(overlap[:,2].max()) if len(overlap) else None,
            "cpu_peak_pct":float(cpu.max()) if len(cpu) else None}


@cache
def prior(case: str, seed: int, bs: int, target: int, name: str) -> Record:
    path = BASE/case/f"seed{seed}"/"timing"/f"{bs}_{target}_{name}_0.json"
    return read(path)


def drift(r: Record) -> Row:
    if r["name"]=="candidate":
        return {"prior_prediction_changes":None,"prior_length_changes":None}
    old = prior(r["case"],r["seed"],r["bs"],r["index"],r["name"])
    lookup = {k:i for i,k in enumerate(old["ids"])}
    idx = [lookup[key] for key in r["ids"]]
    if (r["warmup_ids"]!=old["warmup_ids"] or r["labels"]!=[old["labels"][i] for i in idx]
            or r["fraction"]!=old["fraction"] or r["tau"]!=old["tau"]):
        raise ValueError(f"Inputs differ for {r['case']} seed {r['seed']} target {r['index']}")
    return {"prior_prediction_changes":int(np.count_nonzero(np.asarray(old["predictions"])[idx]!=r["direct"]["predictions"])),
            "prior_length_changes":int(np.count_nonzero(np.asarray(old["lengths"])[idx]!=r["direct"]["lengths"]))}


def trial(r: Record, order: int) -> Row:
    direct = r["direct"]
    start,end = direct["start_ns"],direct["end_ns"]
    n = len(r["ids"])
    keys = ("case","seed","bs","index","tau","fraction","name","repeat","source_sha256","ms_clip",
            "device","driver","torch","cuda","precision")
    stages = np.sum(r["staged"]["batch_s"],axis=0)*1000/n if "staged" in r else None
    return {**{k:r[k] for k in keys},"order":order,"n":n,
            "ids_sha256":hashlib.sha256(json.dumps(r["ids"]).encode()).hexdigest(),
            "mask_sha256":direct["mask_sha256"],"tokens":mean(direct["lengths"]),
            "timed_top1_pct":float(100*np.mean(np.asarray(direct["predictions"])==r["labels"])),
            **{f"{k}_ms":float(stages[i]) if stages is not None else None for i,k in enumerate(STEPS)},
            "start_ns":start,"end_ns":end,"gpu_mean_pct":mean(direct["gpu_pct"]),
            **window(r["load_file"],start,end),**drift(r)}


def seed_summary(rows: list[Row]) -> Row:
    ref = "rapid_rlt" if rows[0]["bs"]==1 else "fused_rlt"
    methods = (ref,"flux","candidate")
    times = {(r["name"],r["repeat"]):float(r["ms_clip"]) for r in rows}
    if len(times)!=len(rows) or len(times)!=len(methods)*REPEATS or len({r["ids_sha256"] for r in rows})!=1:
        raise ValueError(f"Unbalanced paired timing block for {rows[0]['case']}")
    series = {k:[times[name,rep] for rep in range(REPEATS)] for k,name in zip(METHODS,methods,strict=True)}
    out: Row = {k:rows[0][k] for k in ("case","seed","bs","index","tau","fraction")}
    for k,name in zip(METHODS,methods,strict=True):
        diagnostic, = [r for r in rows if r["name"]==name and r["repeat"]==REPEATS-1]
        out.update({f"{k}_ms":median(series[k]),f"{k}_min_ms":min(series[k]),f"{k}_max_ms":max(series[k]),
                    f"{k}_tokens":diagnostic["tokens"],
                    **{f"{k}_{step}_ms":diagnostic[f"{step}_ms"] for step in STEPS}})
    for a,b in PAIRS:
        diff = np.subtract(series[b],series[a])
        out[f"{a}_vs_{b}_wins"] = int((diff>0).sum())
        out[f"{a}_vs_{b}_saved_pct"] = 100*(1-median(series[a])/median(series[b]))
    return out


def aggregate(rows: list[Row]) -> Row:
    """Mean of seed/split medians. Compute each percentage before averaging over targets."""
    keys = ("tau","fraction",*(f"{m}_{k}" for m in METHODS for k in ("ms","tokens",*(f"{t}_ms" for t in STEPS))))
    means: Row = {k:mean(float(r[k]) for r in rows) for k in keys}
    total = len(rows)*REPEATS
    out: Row = {"dataset":str(rows[0]["case"]).split("_")[0],"bs":rows[0]["bs"],"index":rows[0]["index"],
                "pairs":total,**means}
    for a,b in PAIRS:
        key = f"{a}_vs_{b}"
        out[f"{key}_saved_pct"] = 100*(1-float(means[f"{a}_ms"])/float(means[f"{b}_ms"]))
        out[f"{key}_wins"] = sum(int(r[f"{key}_wins"]) for r in rows)
    return out


def pooled(rows: list[Row], name: str) -> Row:
    keys = [k for k in rows[0] if k.endswith(("_ms","_pct","_tokens"))]
    out: Row = {"dataset":name,"bs":rows[0]["bs"],"targets":len(rows),
                "pairs":sum(int(r["pairs"]) for r in rows),**{k:mean(float(r[k]) for r in rows) for k in keys}}
    for a,b in PAIRS:
        key = f"{a}_vs_{b}"
        out[f"{key}_wins"] = sum(int(r[f"{key}_wins"]) for r in rows)
        out[f"{key}_faster_targets"] = sum(float(r[f"{key}_saved_pct"])>0 for r in rows)
        out[f"{key}_all_repeats"] = sum(r[f"{key}_wins"]==r["pairs"] for r in rows)
    return out


def summarize(paths: list[Path]) -> None:
    raw = [read(path) for path in paths]
    if len({tuple(r[k] for k in ("device","driver","torch","cuda","precision")) for r in raw})!=1:
        raise ValueError("Device or software changed during the timing study")
    raw.sort(key=lambda r:r["direct"]["start_ns"])
    for a,b in zip(raw,raw[1:]):
        if a.get("staged",a["direct"])["end_ns"]>b["direct"]["start_ns"]:
            raise ValueError("Overlapping model measurements")
    trials = [trial(r,i) for i,r in enumerate(raw)]
    seeds: dict[tuple[str,int,int,int],list[Row]] = defaultdict(list)
    targets: dict[tuple[str,int,int],list[Row]] = defaultdict(list)
    for row in trials:
        key = (str(row["case"]),int(row["seed"]),int(row["bs"]),int(row["index"]))
        seeds[key].append(row)
    records = [seed_summary(seeds[key]) for key in sorted(seeds)]
    for r in records:
        targets[str(r["case"]).split("_")[0],int(r["bs"]),int(r["index"])].append(r)
    grid = [aggregate(targets[key]) for key in sorted(targets)]
    if len(records)!=192 or len(grid)!=36 or len(trials)!=1728:
        raise ValueError(f"Incomplete seed/target/trial grid {len(records)}, {len(grid)}, {len(trials)}")
    totals = [pooled([r for r in grid if r["bs"]==b and (c=="all" or r["dataset"]==c)],c)
              for b in (1,64) for c in ("ucf101","hmdb51","ssv2","all")]
    OUT.mkdir(parents=True,exist_ok=True)
    for table,rows in (("repeats",trials),("seeds",records),("targets",grid),("summary",totals)):
        write_table(OUT/f"{table}.csv",rows)
    print(json.dumps({"trials":len(trials),"no_timestamp":sum(r["timestamps_inside"]==0 for r in trials),
                      "no_overlap":sum(r["overlap_intervals"]==0 for r in trials),
                      "other_engine_above_5":sum((r["other_engine_peak_pct"] or 0)>5 for r in trials),
                      "cpu_above_40":sum((r["cpu_peak_pct"] or 0)>40 for r in trials),
                      "summary":[r for r in totals if r["dataset"]=="all"]}))
