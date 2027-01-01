"""Audit one complete timing cohort on CPU, then evaluate separately measured load sensitivity.

Run checks.flux_stats first, then python -m checks.flux_audit analyze BS. Each
blocks_BS.json lists complete target/repeat blocks. Replay nonempty files with
checks.flux_timing --extra before running python -m checks.flux_audit sensitivity BS.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Iterator, Sequence
from functools import partial
from pathlib import Path
from statistics import mean, quantiles
from typing import NamedTuple

import numpy as np

from splitv.study_data import Item as VideoItem

from . import flux_stats, flux_timing
from .batch64_audit import flagged
from .benchmark_analysis import Row
from .flux_stats import BASE, BATCHES, CONTROLS, FAMILIES, OUT, SIZES
from .job import ROOT, digest
from .lean_data import spec
from .lean_stats import HMDB, SEEDS, Result
from .lean_timing import N, PREFIX, Point, Study, mask_path, read_mask, trial_path
from .rapid_summary import (AGGREGATES, IDENTITY, METRICS, REPEATS, Item, accuracy_key, compare,
                            csv_rows, desktop_logs, identity, mean_median, telemetry)
from .rapid_train import UNITS
from .series import completed, read

EXPECTED = 1728
TRIAL_FIELDS = (*IDENTITY, "tau", "fraction", *METRICS, "gpu_pct", "load_file", "start_ns", "end_ns",
                "direct_start_ns", "direct_end_ns", "staged_start_ns", "staged_end_ns",
                "source_sha256", "accuracy_sha256", "mask_sha256")
WINDOW_FIELDS = ("n", "invalid", "cpu_median_pct", "other_engine_median_pct", "other_engine_max_pct",
                 "desktop_n", "simulator_max", "cad_3d_max")


class Cohort(NamedTuple):
    trials: list[Row]
    drift: list[Row]
    result: Result


def baseline(bs: int) -> str:
    """Use the RLT implementation selected by the training pilot, regardless of final timings."""
    if bs not in BATCHES:
        raise ValueError(f"Invalid batch size {bs}")
    return "rapid_rlt" if bs == 1 else "fused_rlt"


def _folder(case: str, seed: int) -> Path:
    return BASE / case / f"seed{seed}"


def _checked_job(folder: Path, name: str, bs: int) -> str:
    stem = (folder / f"{name}_{bs}").relative_to(ROOT).as_posix()
    job = completed(stem)
    source = Path("checks/flux_timing.py")
    last = job["peak"][-1]
    if (job["source_sha256"][source.as_posix()] != digest(source)
            or (last["case"], f"seed{last['seed']}", last["bs"]) != (folder.parent.name, folder.name, bs)
            or last["validated"] != len(list((folder / "timing").glob(f"{bs}_*.json")))):
        raise ValueError(f"Mismatched timing source, case or trial count in {stem}")
    return str(last["source_sha256"])


def _records(job: flux_timing.Trials) -> Iterator[tuple[Point, Row, list[int], list[int]]]:
    study = job.study
    bs = job.points[0].bs
    warm = [Path(path).stem for path, _ in job.clips[:2*bs]]
    if ({trial_path(study, p) for p in job.points} != set((study.folder / "timing").glob(f"{bs}_*.json"))
            or {mask_path(study, p) for p in job.points if p.repeat == 0}
            != set((study.folder / "actions").glob(f"{bs}_*.npz"))):
        raise ValueError(f"Incomplete or unexpected timing grid in {study.folder} at batch {bs}")
    end = 0
    for order, p in enumerate(job.points):
        record = read(trial_path(study, p))
        job.verify(p, record, warm, end)
        end = int(record["end_ns"])
        row: Row = {k: record[k] for k in TRIAL_FIELDS}
        yield p, {**row, "order": order}, record["predictions"], record["lengths"]


def consume(study: Study, clips: list[VideoItem], bs: int) -> Cohort:
    """Match by delivered identity, retaining all drift from regrouping the full evaluation."""
    s = study.s
    folder = study.folder
    with np.load(folder / f"accuracy_{bs}.npz", allow_pickle=False) as z:
        lookup = {key: i for i, key in enumerate(z["ids"])}
        index = [lookup[key] for key in study.ids[PREFIX:]]
        if (len(lookup) != len(z["ids"]) or len(index) != N or len(set(index)) != N
                or z["labels"][index].tolist() != study.labels[PREFIX:]):
            raise ValueError(f"Timing sample identities or labels changed at {folder}")
        masks = z["masks"][:, :, index]
        pred = z["predictions"][:, :, index]
        lengths = z["lengths"][:, :, index]
    timed_pred, timed_lengths = np.empty_like(pred), np.empty_like(lengths)
    labels = np.asarray(study.labels[PREFIX:])
    parents: dict[tuple[int, int], float] = {}
    trials: list[Row] = []
    drift: list[Row] = []
    points = tuple(flux_timing.schedule(s, bs))
    job = flux_timing.Trials(study, points, clips, partial(flux_timing.verify, study))
    for p, row, predictions, counts in _records(job):
        i, t = FAMILIES.index(p.name), p.index
        if p.repeat == 0:
            packed = read_mask(study, p).reshape(N, 245)
            parents[i, t] = float(np.unpackbits(packed, axis=1)[:, ::5].sum() / N)
            timed_pred[i, t], timed_lengths[i, t] = predictions, counts
            changed = pred[i, t] != timed_pred[i, t]
            moved = (masks[i, t] != packed).any(1)
            drift.append({"case": s.case, "seed": s.seed, "bs": bs, "family": p.name, "target": t,
                          "clips": N, "changed_predictions": int(changed.sum()),
                          "changed_lengths": int((lengths[i, t] != timed_lengths[i, t]).sum()),
                          "changed_masks": int(moved.sum()),
                          "changed_predictions_same_mask": int((changed & ~moved).sum())})
        trials.append({**row, "tokens": mean(counts), "parents": parents[i, t],
                       "timed_top1_pct": 100 * float(np.mean(timed_pred[i, t] == labels))})
    result = Result(np.asarray(study.ids[PREFIX:]), labels, FAMILIES, timed_pred, timed_lengths,
                    np.asarray(s.taus), np.asarray(s.fractions))
    return Cohort(trials, drift, result)


def _splits(case: str) -> tuple[str, ...]:
    return HMDB if case == "hmdb51" else (case,)


def timed_accuracy(results: dict[tuple[str, int], Result], bs: int) -> list[Row]:
    """One paired pointwise interval per nontrivial target/reference pair on 448 clips per split."""
    rows: list[Row] = []
    for case in AGGREGATES:
        parts = [[results[d, seed] for seed in SEEDS] for d in _splits(case)]
        for r in flux_stats.timed(case, parts).paired:
            if r["seed"] == "mean" and r["target"] != "pooled":
                rows.append({"bs": bs, **r, "clips_per_split": N, "lo_pp": r["group_lo_pp"],
                             "hi_pp": r["group_hi_pp"], "optimized_rlt": baseline(bs)})
    return rows


def _check_windows(rows: Sequence[Item]) -> None:
    ordered = sorted(rows, key=lambda r: int(r["start_ns"]))
    for prev, nxt in zip(ordered, ordered[1:]):
        if int(prev["end_ns"]) > int(nxt["start_ns"]):
            raise ValueError(f"Overlapping timing records {identity(prev)} and {identity(nxt)}")


def _paired(rows: list[Row], bs: int) -> list[Row]:
    reference = baseline(bs)
    times = {identity(r): float(r["ms_clip"]) for r in rows}
    if len(times) != len(rows) or len(times) != EXPECTED:
        raise ValueError(f"Expected {EXPECTED} unique trials, got {len(times)} from {len(rows)}")
    paired: list[Row] = []
    for row in rows:
        d, seed, t, batch, _, rep = identity(row)
        changes = {ref + "_saved_us": 1000 * (times[d, seed, t, batch, ref, rep] - float(row["ms_clip"]))
                   for ref in CONTROLS}
        paired.append({**row, **changes, "optimized_rlt": reference,
                       "optimized_rlt_saved_us": changes[reference + "_saved_us"]})
    return paired


def summarize(rows: Sequence[Item], bs: int, accuracy: list[dict[str, str]],
              paired: list[dict[str, str]]) -> list[Row]:
    """Combine three-repeat medians equally across the prespecified seeds and splits."""
    reference = baseline(bs)
    data = {identity(r): r for r in rows}
    if len(data) != EXPECTED or len(rows) != EXPECTED:
        raise ValueError(f"Incomplete or duplicate batch-{bs} timing records")
    if any(int(r["bs"]) != bs for table in (accuracy, paired) for r in table):
        raise ValueError(f"Mixed full evaluation results at batch {bs}")
    scores = {accuracy_key(r): r for r in accuracy if r["target"] != "pooled"}
    gaps = {(accuracy_key(r), r["baseline"]): r for r in paired if r["target"] != "pooled"}
    result: list[Row] = []
    for case in AGGREGATES:
        for t in range(SIZES[case][2]):
            groups = {name: [data[d, seed, t, bs, name, rep] for d in _splits(case)
                             for seed in SEEDS for rep in REPEATS] for name in FAMILIES}
            times = {name: [float(r["ms_clip"]) for r in group] for name, group in groups.items()}
            for name, group in groups.items():
                key = case, "mean", t, name
                score = scores[key]
                metrics = {k: mean_median([float(r[k]) for r in group]) for k in METRICS}
                q1, q2, q3 = quantiles(times[name], n=4, method="inclusive")
                item: Row = {"case": case, "seed": "mean", "target": t, "bs": bs, "family": name,
                             **{k: float(score[k]) for k in ("tau", "fraction", "top1_pct", "tokens")},
                             "paired_repeats": len(group), "timed_tokens": mean(float(r["tokens"]) for r in group),
                             "timed_parents": mean(float(r["parents"]) for r in group),
                             "timed_top1_pct": mean(float(r["timed_top1_pct"]) for r in group),
                             **metrics, "clips_s": 1000 / metrics["ms_clip"], "min_ms": min(times[name]),
                             "p25_ms": q1, "median_ms": q2, "p75_ms": q3, "max_ms": max(times[name]),
                             "optimized_rlt": reference}
                for ref in CONTROLS:
                    change = compare(times[name], times[ref], gaps[key, ref] if name != ref else None)
                    item.update({ref + "_" + k: v for k, v in change.items()})
                    if ref == reference:
                        item.update({"optimized_rlt_" + k: v for k, v in change.items()})
                faster = float(item["optimized_rlt_min_saved_us"]) > 0
                passed = faster and float(item["optimized_rlt_lo_pp"]) >= 0
                item["faster_every_repeat"] = faster
                item["passes_rlt"] = passed
                item["passes"] = passed and float(item["lean_lo_pp"]) >= 0 and float(item["quota_lo_pp"]) >= 0
                result.append(item)
    return result


def _comparison(rows: Sequence[Item], out: Path, bs: int) -> list[Row]:
    return summarize(rows, bs, csv_rows(out / "accuracy.csv"), csv_rows(out / "paired.csv"))


def _blocks(windows: Sequence[Item], case: str, seed: int) -> list[list[int]]:
    return [list(pair) for pair in sorted({(int(w["index"]), int(w["repeat"])) for w in windows
                                           if w["case"] == case and int(w["seed"]) == seed and flagged(w)})]


def _request(case: str, seed: int, bs: int) -> Path:
    return _folder(case, seed) / f"blocks_{bs}.json"


def _window_rows(rows: list[Row], windows: list[Row]) -> list[Row]:
    trials = {identity(r): r for r in rows}
    if set(trials) != {identity(r) for r in windows} or len(rows) != len(windows):
        raise ValueError("Telemetry windows do not cover all trial identities")
    return [{**w, **{k: trials[identity(w)][k] for k in ("start_ns", "end_ns", "load_file")},
             "flagged": flagged(w)} for w in windows]


def analyze(bs: int) -> None:
    """Only publish tables and replay plans after all fifteen timing jobs have passed."""
    reference = baseline(bs)
    signatures = {(d, s): _checked_job(_folder(d, s), "matched", bs) for d, s in UNITS}
    out = OUT / f"b{bs}"
    desktop = desktop_logs(BASE)
    samples: dict[tuple[str, int], Result] = {}
    tables: dict[str, list[Row]] = {k: [] for k in ("trials", "load", "trial_load", "batch_drift")}
    for case, seed in UNITS:
        study, clips = flux_timing.plan(spec(case, seed), bs)
        if signatures[case, seed] != study.source_sha256:
            raise ValueError(f"Timing signature changed at {study.folder}, batch {bs}")
        rows, drift, samples[case, seed] = consume(study, clips, bs)
        loads, windows = telemetry(study.folder, rows, desktop)
        tables["trials"].extend(rows)
        tables["load"].extend({"bs": bs, **r} for r in loads)
        tables["trial_load"].extend(_window_rows(rows, windows))
        tables["batch_drift"].extend(drift)
    _check_windows(tables["trials"])
    tables["trials"] = _paired(tables["trials"], bs)
    tables["timed_accuracy"] = timed_accuracy(samples, bs)
    tables["comparison"] = _comparison(tables["trials"], out, bs)
    if (len(tables["trial_load"]) != EXPECTED or len(tables["batch_drift"]) != EXPECTED // len(REPEATS)
            or len(tables["comparison"]) != 108 or len(tables["timed_accuracy"]) != 450):
        raise ValueError(f"Incomplete per-batch outputs for batch {bs}")
    requests = {_request(d, s, bs): _blocks(tables["trial_load"], d, s) for d, s in UNITS}
    for path, pairs in requests.items():
        if path.exists() and json.loads(path.read_bytes()) != pairs:
            raise ValueError(f"Replay plan differs from the saved one at {path}")
    flux_stats._save(out, tables)
    for path, pairs in requests.items():
        if not path.exists():
            with path.open("x", encoding="utf-8") as stream:
                json.dump(pairs, stream)
    print(json.dumps({"bs": bs, "optimized_rlt": reference, "trials": len(tables["trials"]),
                      "flagged": sum(map(flagged, tables["trial_load"])), "blocks": sum(map(len, requests.values())),
                      "settings": len(tables["comparison"]), "completed": True}), flush=True)


def _extra(bs: int, windows: Sequence[Item]) -> list[Row]:
    desktop = desktop_logs(BASE)
    rows: list[Row] = []
    for case, seed in UNITS:
        file = _request(case, seed, bs)
        pairs = _blocks(windows, case, seed)
        if json.loads(file.read_bytes()) != pairs:
            raise ValueError(f"Replay list no longer matches the primary load windows at {file}")
        folder = BASE / "sensitivity" / case / f"seed{seed}"
        if not pairs:
            if any((folder / "timing").glob(f"{bs}_*.json")):
                raise ValueError(f"Unexpected supplemental trials at {folder}, batch {bs}")
            continue
        signature = _checked_job(folder, "extra", bs)
        study, clips = flux_timing.plan(spec(case, seed), bs)
        if signature != study.source_sha256:
            raise ValueError(f"Supplemental signature changed at {folder}, batch {bs}")
        job = flux_timing.replay(study, bs, clips, file)
        group = [r for _, r, _, _ in _records(job)]
        if len(group) != len(pairs) * len(FAMILIES):
            raise ValueError(f"Incomplete supplemental blocks at {folder}")
        _, load = telemetry(folder, group, desktop)
        by_key = {identity(w): w for w in _window_rows(group, load)}
        rows.extend({**r, **by_key[identity(r)]} for r in group)
    return rows


def sensitivity(bs: int) -> None:
    """Substitute all methods in each replayed block, leaving the primary tables untouched."""
    reference = baseline(bs)
    out = OUT / f"b{bs}"
    original = csv_rows(out / "trials.csv")
    windows = csv_rows(out / "trial_load.csv")
    trials = {identity(r): r for r in original}
    load = {identity(r): r for r in windows}
    if (len(original) != EXPECTED or len(windows) != EXPECTED or len(load) != EXPECTED
            or set(trials) != set(load) or any(int(k[3]) != bs for k in load)):
        raise ValueError(f"Missing or duplicate original timing windows at batch {bs}")
    for key, row in trials.items():
        w = load[key]
        if (w["flagged"] != str(flagged(w))
                or any(row[k] != w[k] for k in ("start_ns", "end_ns", "load_file", "ms_clip"))):
            raise ValueError(f"Primary timing window changed at {key}")
    extra = _extra(bs, windows)
    _check_windows([*original, *extra])
    audit: list[Row] = []
    fields = (*IDENTITY, "original_ms", "original_start_ns", "original_end_ns", "original_flagged",
              *METRICS, "start_ns", "end_ns", "load_file", *WINDOW_FIELDS, "flagged")
    for r in extra:
        key = identity(r)
        old = trials[key]
        audit.append({**{k: r[k] for k in IDENTITY}, "original_ms": old["ms_clip"],
                      "original_start_ns": old["start_ns"], "original_end_ns": old["end_ns"],
                      "original_flagged": load[key]["flagged"],
                      **{k: r[k] for k in fields if not k.startswith("original_") and k not in IDENTITY}})
        trials[key] = {**old, **{k: str(r[k]) for k in METRICS}}
    tables = {"sensitivity": _comparison(list(trials.values()), out, bs)}
    if audit:
        tables["supplemental"] = audit
    else:
        with (out / "supplemental.csv").open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(fields)
    flux_stats._save(out, tables)
    print(json.dumps({"bs": bs, "optimized_rlt": reference, "trials": len(extra),
                      "blocks": len(extra) // len(FAMILIES), "flagged": sum(map(flagged, extra)),
                      "complete": True}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("analyze", "sensitivity"))
    parser.add_argument("bs", type=int, choices=BATCHES)
    args = parser.parse_args()
    {"analyze": analyze, "sensitivity": sensitivity}[args.action](args.bs)
