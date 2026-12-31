"""Validate packed RTX 5070 trials and compare parallel selection at frozen UCF101 targets."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple, NotRequired, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

from .benchmark_analysis import Row, Trial, check_trial, timed_subset, write_table
from .job import ROOT
from .reproduction import TAUS, Curve, Gap, bootstrap
from .series import SEEDS
from .ucf_details import CAMERA, N, IDs, group_interval

SOURCE = ROOT / "parallel"
OUT = Path("../parallel_memoryless")
CONTROLS = ("rlt", "original", "loop")
FAMILIES = (*CONTROLS, "parallel")
BATCHES = (1, 8, 32)
REPEATS = (0, 1, 2)
IntArray = NDArray[np.int64]


def seeds(family: str) -> tuple[int, ...]:
    return (0,) if family == "rlt" else SEEDS


KEYS = {f"{family}_{seed}_{tau}": (family, seed, tau)
        for family in FAMILIES for seed in seeds(family) for tau in TAUS}


class Scores(NamedTuple):
    ids: IDs
    labels: IntArray
    predictions: dict[str, IntArray]
    lengths: dict[str, IntArray]
    changes: IntArray


class DirectResult(TypedDict):
    batch_s: list[float]
    ms_clip: float
    predictions: list[int]
    lengths: list[int]


class Timed(Trial):
    ids: list[str]
    warmup_ids: list[str]
    start_ns: int
    end_ns: int
    direct_end_ns: NotRequired[int]
    direct: NotRequired[DirectResult]


Trials = dict[str, list[Timed]]


def load_scores(path: Path) -> Scores:
    with np.load(path) as data, np.load(CAMERA) as ref:
        ids, labels, keys = data["ids"], data["labels"], data["keys"].tolist()
        pred, lengths, changes = data["predictions"], data["lengths"], data["changed_actions"]
        expected = [Path(p).stem for p in ref["test_paths"]]
        if ids.tolist() != expected or len(set(expected)) != N or not np.array_equal(labels, ref["test_labels"]):
            raise ValueError(f"UCF101 split-1 IDs or class labels differ in {path}")
    if len(keys) != len(KEYS) or set(keys) != set(KEYS):
        raise ValueError(f"Missing, duplicate or unexpected operating points in {path}")
    if (any(a.dtype.kind not in "iu" for a in (pred, lengths, changes, labels))
            or pred.shape != (len(keys), N) or lengths.shape != pred.shape or changes.shape != (len(SEEDS), len(TAUS))
            or pred.min() < 0 or pred.max() >= 101 or lengths.min() < 1 or lengths.max() > 1568
            or changes.min() < 0 or changes.max() > N * 8 * 49):
        raise ValueError(f"Invalid prediction, token or action counts in {path}")
    return Scores(ids, labels, dict(zip(keys, pred, strict=True)), dict(zip(keys, lengths, strict=True)), changes)


def accuracy_rows(data: Scores) -> list[Row]:
    return [{"family": f, "seed": s, "tau": t, "clips": N, "correct": int((data.predictions[k] == data.labels).sum()),
             "top1_pct": float(100 * (data.predictions[k] == data.labels).mean()), "tokens": float(data.lengths[k].mean())}
            for k, (f, s, t) in KEYS.items()]


def clip_values(data: Scores, family: str, taus: tuple[float, ...]) -> tuple[Curve, float]:
    """Average seeds and operating points within each video before paired resampling."""
    keys = [f"{family}_{s}_{t}" for s in seeds(family) for t in taus]
    return (100 * np.mean([data.predictions[k] == data.labels for k in keys], axis=0),
            float(np.mean([data.lengths[k] for k in keys])))


def accuracy_comparisons(data: Scores) -> list[Row]:
    rows: list[Row] = []
    targets: list[tuple[float, ...]] = [(t,) for t in TAUS] + [TAUS]
    for taus in targets:
        a, at = clip_values(data, "parallel", taus)
        for baseline in CONTROLS:
            b, bt = clip_values(data, baseline, taus)
            video: Gap = bootstrap(a - b)
            group: Gap = group_interval(data.ids, a - b)
            rows.append({"tau": taus[0] if len(taus) == 1 else "pooled", "baseline": baseline,
                         "parallel_pct": float(a.mean()), "baseline_pct": float(b.mean()), "gap_pp": video["mean"],
                         "video_lo_pp": video["lo"], "video_hi_pp": video["hi"],
                         "group_lo_pp": group["lo"], "group_hi_pp": group["hi"],
                         "parallel_tokens": at, "baseline_tokens": bt, "token_change_pct": 100 * (at - bt) / bt})
    return rows


def parity(a: IntArray, b: IntArray, lengths_a: IntArray, lengths_b: IntArray, labels: IntArray) -> Row:
    return {"clips": len(labels), "changed_predictions": int(np.count_nonzero(a != b)),
            "changed_correctness": int(np.count_nonzero((a == labels) != (b == labels))),
            "changed_lengths": int(np.count_nonzero(lengths_a != lengths_b))}


def accuracy_parity(data: Scores) -> list[Row]:
    rows: list[Row] = []
    for s in SEEDS:
        for j, t in enumerate(TAUS):
            a, b = f"parallel_{s}_{t}", f"loop_{s}_{t}"
            rows.append({"seed": s, "tau": t, "decisions": N * 8 * 49, "changed_actions": int(data.changes[s, j]),
                         **parity(data.predictions[a], data.predictions[b], data.lengths[a], data.lengths[b], data.labels)})
    return rows


def load_trials(directory: Path, bs: int, data: Scores) -> Trials:
    """Validate two warm-up batches and identical ordered IDs on the remaining 448 clips."""
    sample = timed_subset()
    ids = data.ids[sample[64:]].tolist()
    labels = data.labels[sample[64 - 2 * bs:]].astype(float)
    trials: Trials = {}
    for key in KEYS:
        rows: list[Timed] = []
        for repeat in REPEATS:
            path = directory / f"{bs}_{repeat}_{key}.json"
            t: Timed = json.loads(path.read_text("utf-8"))
            if ((t["bs"], t["trial"], t["method"], t["layout"]) != (bs, repeat, key, "packed")
                    or t["ids"] != ids or t["warmup_ids"] != data.ids[sample[64 - 2 * bs:64]].tolist()
                    or len(t["batch_s"]) != len(ids) // bs
                    or any(p < 0 or p >= 101 for p in t["predictions"])):
                raise ValueError(f"Unexpected method, trial, batch, clips or classes in {path}")
            check_trial(t, labels)
            stages: Curve = np.asarray(t["batch_s"], dtype=float)
            ms = [t["ms"][k] for k in ("embed", "selection", "assembly", "transformer")]
            if (stages.shape != (len(ids) // bs, 4) or not np.all(stages > 0)
                    or not np.allclose(stages.sum(0) * 1000 / len(ids), ms, rtol=1e-10, atol=1e-10)):
                raise ValueError(f"Inconsistent per-stage timing in {path}")
            rows.append(t)
        if len({t["setting"] for t in rows}) != 1:
            raise ValueError(f"Changed setting across trials for {key} at batch {bs}")
        trials[key] = rows
    return trials


class Latency(NamedTuple):
    estimate: float
    trajectory: tuple[float, ...]


def latency(runs: list[list[Timed]], measure: Callable[[Timed], float]) -> Latency:
    """Mean of seed medians. For each repeat also preserve the across-seed mean."""
    return Latency(mean(median(measure(t) for t in rows) for rows in runs),
                   tuple(mean(measure(t) for t in repeat) for repeat in zip(*runs, strict=True)))


def timing_rows(data: Scores, trials: Trials, bs: int, tau: float) -> tuple[list[Row], list[Row]]:
    timings: list[Row] = []
    contrasts: list[Row] = []
    totals: dict[str, Latency] = {}
    selectors: dict[str, Latency] = {}
    scores: dict[str, Curve] = {}
    for family in FAMILIES:
        runs = [trials[f"{family}_{s}_{tau}"] for s in seeds(family)]
        total = latency(runs, lambda t: t["ms_clip"])
        sel = latency(runs, lambda t: t["ms"]["selection"])
        totals[family], selectors[family] = total, sel
        scores[family], tokens = clip_values(data, family, (tau,))
        timings.append({"bs": bs, "tau": tau, "family": family, "seeds": len(runs), "timed_clips": runs[0][0]["n"],
                        "ms_clip": total.estimate, "selection_ms": sel.estimate, "clips_s": 1000 / total.estimate,
                        **{f"ms_clip_r{i}": v for i, v in enumerate(total.trajectory)},
                        **{f"selection_ms_r{i}": v for i, v in enumerate(sel.trajectory)},
                        "timed_tokens": mean(t["tokens"] for rows in runs for t in rows),
                        "full_top1_pct": float(scores[family].mean()), "full_tokens": tokens})
    a = totals["parallel"]
    for baseline in CONTROLS:
        b = totals[baseline]
        wins = sum(x < y for x, y in zip(a.trajectory, b.trajectory, strict=True))
        gap = float((scores["parallel"] - scores[baseline]).mean())
        # An integer number of correct predictions defines a tie, irrespective of FP rounding.
        net_correct = round(gap * N * len(SEEDS) / 100)
        contrasts.append({"bs": bs, "tau": tau, "baseline": baseline, "parallel_ms": a.estimate,
                          "baseline_ms": b.estimate, "saved_ms": b.estimate - a.estimate,
                          "speedup": b.estimate / a.estimate, "saved_pct": 100 * (1 - a.estimate / b.estimate),
                          "selector_speedup": selectors[baseline].estimate / selectors["parallel"].estimate,
                          "faster_repeats": wins, "gap_pp": gap,
                          "faster_and_no_top1_drop_observed": a.estimate < b.estimate and net_correct >= 0})
    return timings, contrasts


def timing_parity(trials: Trials, bs: int, labels: IntArray) -> list[Row]:
    rows: list[Row] = []
    for s in SEEDS:
        for t in TAUS:
            for a, b in zip(trials[f"parallel_{s}_{t}"], trials[f"loop_{s}_{t}"], strict=True):
                changes = parity(np.asarray(a["predictions"]), np.asarray(b["predictions"]),
                                 np.asarray(a["lengths"]), np.asarray(b["lengths"]), labels)
                rows.append({"bs": bs, "trial": a["trial"], "seed": s, "tau": t, **changes})
    return rows


def analyze_timing(data: Scores) -> None:
    directory = SOURCE / "timing"
    timings: list[Row] = []
    comparisons: list[Row] = []
    paired: list[Row] = []
    settings: dict[str, str] = {}
    for bs in BATCHES:
        trials = load_trials(directory, bs, data)
        for key, runs in trials.items():
            if settings.setdefault(key, runs[0]["setting"]) != runs[0]["setting"]:
                raise ValueError(f"Changed setting across batch sizes for {key}")
        paired.extend(timing_parity(trials, bs, data.labels[timed_subset()[64:]]))
        for tau in TAUS:
            summary, contrasts = timing_rows(data, trials, bs, tau)
            timings.extend(summary)
            comparisons.extend(contrasts)
    write_table(OUT / "timing.csv", timings)
    write_table(OUT / "timing_comparisons.csv", comparisons)
    write_table(OUT / "timing_parity.csv", paired)
    print(json.dumps({"timing_parity": totals_changed(paired)}))


def totals_changed(rows: list[Row]) -> dict[str, int]:
    fields = ("changed_predictions", "changed_correctness", "changed_lengths")
    return {k: sum(cast(int, r[k]) for r in rows) for k in fields}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "accuracy"))
    args = parser.parse_args()
    data = load_scores(SOURCE / "accuracy.npz")
    OUT.mkdir(parents=True, exist_ok=True)
    write_table(OUT / "accuracy.csv", accuracy_rows(data))
    write_table(OUT / "accuracy_comparisons.csv", accuracy_comparisons(data))
    paired = accuracy_parity(data)
    write_table(OUT / "accuracy_parity.csv", paired)
    if args.stage == "all":
        analyze_timing(data)
    print(json.dumps({"stage": args.stage, "output": str(OUT), "changed_actions": int(data.changes.sum()),
                      "accuracy_parity": totals_changed(paired)}))


if __name__ == "__main__":
    main()
