"""Reconstruct common-clip timings from the stored batches. No inference or timing runs are launched."""

from __future__ import annotations

import json
import math
from statistics import mean

import numpy as np
from numpy.typing import NDArray

from .benchmark_analysis import S5, Row, Trial, load_trials, sample_labels, span, timed_subset, write_table
from .reproduction import REPRO, TAUS

BATCHES = (1, 8, 32)
WARMUP = 2
FIRST = WARMUP * max(BATCHES)
COUNT = 512 - FIRST
STAGES = ("embed", "selection", "assembly", "transformer")


def coverage() -> list[Row]:
    with (S5 / "timing.log").open(encoding="utf-8") as stream:
        header: dict = json.loads(next(stream))
    ids: list[str] = header["ids"]
    if header["warmup_batches"] != WARMUP or len(ids) != 512 or len(set(ids)) != 512:
        raise ValueError("Expected 512 distinct timed-subset inputs and two warm-up batches")
    with np.load(S5.parent / "stage3/final/joint.npz") as data:
        if (data["ids"][timed_subset()].tolist() != ids
                or not np.array_equal(sample_labels(), data["labels"][timed_subset()])):
            raise ValueError("Timing-log identities do not match the official ordered sample")
    return [{"position_1based": i+1, "id": name, "common": i >= FIRST,
             **{f"timed_bs{b}": i >= WARMUP*b for b in BATCHES}} for i, name in enumerate(ids)]


def shared_samples(t: Trial, labels: NDArray[np.float64]) -> Row:
    """The shared suffix starts at a complete batch boundary for all three batch sizes."""
    batch: int = t["bs"]
    trim: int = FIRST - WARMUP * batch
    if trim % batch or t["n"] - trim != COUNT or batch not in BATCHES:
        raise ValueError(f"Cannot align trial {t['method']} at batch {batch}")
    times: NDArray[np.float64] = np.asarray(t["batch_s"][trim//batch:], dtype=float)
    lengths: NDArray[np.int64] = np.asarray(t["lengths"][trim:], dtype=np.int64)
    pred: NDArray[np.int64] = np.asarray(t["predictions"][trim:], dtype=np.int64)
    if times.shape != (COUNT//batch,4) or lengths.shape != (COUNT,) or pred.shape != (COUNT,):
        raise ValueError(f"Incomplete saved batch records at {batch} for {t['method']}")
    components: NDArray[np.float64] = times.sum(axis=0) * 1000 / COUNT
    ms: float = float(components.sum())
    if batch == max(BATCHES) and not math.isclose(ms, t["ms_clip"], rel_tol=1e-10):
        raise ValueError(f"Batch 32 should be identical to the primary timing at {t['method']}")
    return {"bs": batch, "layout": t["layout"], "method": t["method"], "trial": t["trial"], "n": COUNT,
            "top1_pct": 100*float(np.mean(pred == labels[FIRST:])), "tokens": float(lengths.mean()),
            "original_ms": t["ms_clip"], "ms_clip": ms, "clips_s": 1000 / ms,
            **{k+"_ms":float(v) for k,v in zip(STAGES,components,strict=True)}}


def main() -> None:
    ids: list[Row] = coverage()
    groups = load_trials([S5 / "trials.jsonl"])
    shared: set[tuple[str, str]] = set.intersection(*(
        {(layout,method) for batch,layout,method in groups if batch == b} for b in BATCHES))
    if len(shared) != 48 or len(groups) != 172:
        raise ValueError("Expected 48 common method/layout pairs in the 172 timing groups")
    labels: NDArray[np.float64] = sample_labels()
    with np.load(str(REPRO) + "_per_clip.npz") as source:
        reference = {f"rlt_{tau}":source[f"rlt@tau{tau}__tokens"][timed_subset()] for tau in TAUS}
    raw: list[Row] = []
    summary: list[Row] = []
    for (b,layout,method), trials in groups.items():
        if method in reference and any(
                not np.array_equal(t["lengths"],reference[method][WARMUP*b:]) for t in trials):
            raise ValueError(f"RLT clip ordering mismatch for {method}, {layout}, batch {b}")
        if (layout,method) not in shared:
            continue
        trimmed: list[Row] = [shared_samples(t,labels) for t in trials]
        raw.extend(trimmed)
        summary.append({"bs":b,"layout":layout,"method":method,"n":COUNT,
                        "tokens":mean(float(r["tokens"]) for r in trimmed),
                        "top1_pct":mean(float(r["top1_pct"]) for r in trimmed),
                        **{k:v for key in ("original_ms","ms_clip","clips_s")
                           for k,v in span(key,(float(r[key]) for r in trimmed)).items()}})
    write_table(S5 / "timing_ids.csv",ids)
    write_table(S5 / "common_clip_trials.csv",raw)
    write_table(S5 / "common_clip_summary.csv",summary)
    print(json.dumps({"ids":len(ids),"common":COUNT,"trials":len(raw),"groups":len(summary)}))


if __name__ == "__main__":
    main()
