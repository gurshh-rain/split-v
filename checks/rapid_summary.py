"""Match randomized rapid trials with full-split accuracy and desktop counters on CPU.

Run python -m checks.rapid_summary after checks.rapid_stats. A timing_pairs.csv
marks a completed seed. Means average the within-seed medians equally across
seeds and splits. Ranges and percentiles span the individual repeat readings.
Positive savings and accuracy differences favor the row's method.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from statistics import mean, median, quantiles
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

from .benchmark_analysis import Column, Row, write_table
from .job import digest
from .lean_stats import CASES, HMDB, N_FULL, SEEDS
from .lean_summary import METRICS, N, load
from .rapid_stats import CONTROLS, OUT, SOURCE
from .reproduction import Curve
from .series import read

FAMILIES = (*CONTROLS, "rapid_full", "sparse", "quota", "quota_full")
BATCHES = (8, 1, 32)
REPEATS = (0, 1, 2)
PREFIX = 64
SHUFFLE_SEED = 507005
AGGREGATES = ("ucf101", "hmdb51", "ssv2")
IDENTITY = ("case", "seed", "bs", "index", "name", "repeat")
Item = Mapping[str, Column]
Record = Mapping[str, Column | list[float] | list[int] | list[str]]
TrialKey = tuple[str, int, int, int, str, int]
AccuracyKey = tuple[str, str, int, str]


class Plan(NamedTuple):
    bs: int
    index: int
    name: str
    repeat: int


def schedule(seed: int, count: int, families: tuple[str, ...]) -> Iterator[Plan]:
    """Independently reconstruct rapid_timing.schedule without loading a CUDA model."""
    rng = random.Random(SHUFFLE_SEED + seed)
    for repeat in REPEATS:
        for bs in rng.sample(BATCHES, len(BATCHES)):
            for index in rng.sample(range(count), count):
                for family in rng.sample(families, len(families)):
                    yield Plan(bs, index, family, repeat)


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def parents(folder: Path, taus: list[float]) -> dict[tuple[int, int, str], float]:
    """Check every expected method pairing and recover mean parent counts per clip."""
    pairs = csv_rows(folder / "timing_pairs.csv")
    expected = {(b, i, left, right) for i in range(len(taus)) for b in BATCHES
                for left in CONTROLS for right in FAMILIES if left != right}
    counts: dict[tuple[int, int, str], float] = {}
    for row in pairs:
        bs, i = int(row["bs"]), int(row["index"])
        left, right = row["left"], row["right"]
        key = bs, i, left, right
        if (key not in expected or row["case"] != folder.parent.name or "seed" + row["seed"] != folder.name
                or float(row["tau"]) != taus[i] or int(row["cells"]) != N * 392):
            raise ValueError(f"Invalid or duplicate mask comparison in {folder}: {row}")
        expected.remove(key)
        if {left, right} == {"fine_rlt", "rapid_rlt"} and (int(row["changed_cells"]) or int(row["changed_lengths"])):
            raise ValueError(f"RLT selection drift in {folder}: {row}")
        for side in ("left", "right"):
            k = bs, i, row[side]
            n = int(row[side + "_parents"]) / N
            if not 0 <= n <= 392 or counts.setdefault(k, n) != n:
                raise ValueError(f"Inconsistent parent counts in {folder}: {row}")
    if expected:
        raise ValueError(f"Missing {len(expected)} mask comparisons in {folder}")
    return counts


def validate_times(row: Record, path: Path, previous_end: int) -> None:
    """Require wall timestamps to follow the randomized schedule and alternating pass order."""
    first, second = ("direct", "staged") if (row["index"] + row["repeat"] + row["seed"]) % 2 else ("staged", "direct")
    if not (previous_end <= row["start_ns"] == row[first + "_start_ns"] < row[first + "_end_ns"]
            <= row[second + "_start_ns"] < row[second + "_end_ns"] == row["end_ns"]):
        raise ValueError(f"Overlapping or out-of-order measurement at {path}")
    for metric in METRICS:
        times = np.asarray(row["batch_s" if metric == "ms_clip" else metric.removesuffix("_ms") + "_batch_s"])
        if (times.shape != (N // row["bs"],) or not np.isfinite(times).all() or times.min() <= 0
                or not math.isclose(times.sum() * 1000 / N, row[metric], rel_tol=1.e-10)):
            raise ValueError(f"Invalid {metric} measurements at {path}")
    if not math.isclose(sum(row[k] for k in METRICS if k not in ("ms_clip", "staged_ms")),
                        row["staged_ms"], rel_tol=1.e-10):
        raise ValueError(f"Inconsistent breakdown at {path}")


def consume(folder: Path) -> list[Row]:
    """Check identities, paired outputs, exact quotas and all timing slots for one seed."""
    case, seed = folder.parent.name, int(folder.name[-1])
    path = folder / "accuracy.npz"
    signature = digest(path)
    with np.load(path, allow_pickle=False) as accuracy:
        if str(accuracy["lock"]) != digest(folder / "locked.json"):
            raise ValueError(f"Different calibration lock in {path}")
        families = tuple(accuracy["families"].tolist())
        taus, fractions = accuracy["taus"].tolist(), accuracy["fractions"].tolist()
        if (case not in CASES or seed not in SEEDS or sorted(families) != sorted(FAMILIES)
                or len(taus) != (4 if case == "ssv2" else 7) or len(fractions) != len(taus)):
            raise ValueError(f"Unexpected job or trial grid in {path}")
        indices = np.sort(np.random.default_rng(1234).permutation(len(accuracy["ids"]))[:N + PREFIX])
        ids = accuracy["ids"][indices].tolist()
        labels = accuracy["labels"][indices[PREFIX:]].tolist()
    counts = parents(folder, taus)
    plan = list(schedule(seed, len(taus), families))
    if (len(list((folder / "timing").glob("*.json"))) != len(plan)
            or len(list((folder / "actions").glob("*.npz"))) != len(plan) // len(REPEATS)):
        raise ValueError(f"Missing or extra trial or mask files at {folder}")
    previous_end = 0
    rows: list[Row] = []
    checks: dict[tuple[int, int, str], tuple[str, list[int], list[int]]] = {}
    for order, point in enumerate(plan):
        b, t, name, rep = point
        file = folder / "timing" / f"{b}_{t}_{name}_{rep}.json"
        r = read(file)
        if (tuple(r[k] for k in IDENTITY) != (case, seed, b, t, name, rep) or r["n"] != N
                or r["ids"] != ids[PREFIX:] or r["labels"] != labels or r["warmup_ids"] != ids[PREFIX - 2 * b:PREFIX]
                or r["tau"] != taus[t] or r["fraction"] != fractions[t] or r["accuracy_sha256"] != signature
                or (rows and rows[0]["source_sha256"] != r["source_sha256"])):
            raise ValueError(f"Unmatched trial sources, clips, labels or targets at {file}")
        validate_times(r, file, previous_end)
        previous_end = r["end_ns"]
        key = b, t, name
        outputs = r["mask_sha256"], r["predictions"], r["lengths"]
        if (checks.setdefault(key, outputs) != outputs or len(r["predictions"]) != N or len(r["lengths"]) != N
                or any(r[k] != r["staged_" + k] for k in ("predictions", "lengths"))):
            raise ValueError(f"Unpaired predictions, lengths or masks at {file}")
        if name in ("quota", "quota_full") and r["lengths"] != [round(N_FULL * fractions[t])] * N:
            raise ValueError(f"Per-clip quota differs from the fixed target at {file}")
        if rep == 0:
            with np.load(folder / "actions" / f"{b}_{t}_{name}.npz", allow_pickle=False) as z:
                if z["ids"].tolist() != r["ids"] or hashlib.sha256(z["packed"].tobytes()).hexdigest() != outputs[0]:
                    raise ValueError(f"Changed saved mask or sample identity at {file}")
        row: Row = {k: r[k] for k in (*IDENTITY, "tau", "fraction", *METRICS, "gpu_pct", "load_file",
                                       "start_ns", "end_ns", "source_sha256", "accuracy_sha256", "mask_sha256")}
        rows.append({**row, "order": order, "tokens": mean(r["lengths"]), "parents": counts[key],
                     "timed_top1_pct": 100 * float(np.mean(np.asarray(r["predictions"]) == labels))})
    return rows


def desktop_logs(source: Path) -> Curve:
    """Read only complete desktop records if the separate process monitor is still running."""
    lines = [line for path in sorted(source.glob("desktop_*.csv"))
             for line in path.read_bytes().split(b"\n")[1:-1] if line.strip()]
    return np.loadtxt(lines, delimiter=",", ndmin=2) if lines else np.empty((0, 7))


def telemetry(folder: Path, rows: list[Row], desktop: Curve) -> tuple[list[Row], list[Row]]:
    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        grouped[str(row["load_file"])].append(row)
    loads: list[Row] = []
    windows: list[Row] = []
    for name, trials in grouped.items():
        file = folder / name
        loads.append(load(trials, file))
        counters = np.loadtxt(file, delimiter=",", skiprows=1, ndmin=2)
        for trial in trials:
            a, b = int(trial["start_ns"]) / 1e6, int(trial["end_ns"]) / 1e6
            observed = counters[(counters[:, 0] >= a) & (counters[:, 0] <= b)]
            cpu = observed[observed[:, 5] >= 0, 5]
            cad = desktop[(desktop[:, 0] >= a) & (desktop[:, 0] <= b)]
            key: Row = {k: trial[k] for k in (*IDENTITY, "ms_clip")}
            windows.append({**key, "n": len(observed), "invalid": int(observed[:, 4].sum()),
                            "cpu_median_pct": float(np.median(cpu)) if len(cpu) else math.nan,
                            "other_engine_median_pct": float(np.median(observed[:, 2])) if len(observed) else math.nan,
                            "other_engine_max_pct": float(observed[:, 2].max()) if len(observed) else math.nan,
                            "desktop_n": len(cad), "simulator_max": int(cad[:, 1].max()) if len(cad) else None,
                            "cad_3d_max": float(cad[:, 4].max()) if len(cad) else None})
    return loads, windows


def identity(r: Item) -> TrialKey:
    return str(r["case"]), int(r["seed"]), int(r["index"]), int(r["bs"]), str(r["name"]), int(r["repeat"])


def paired_times(trials: list[Row]) -> list[Row]:
    observed = {identity(r): float(r["ms_clip"]) for r in trials}
    rows: list[Row] = []
    for row in trials:
        case, seed, index, bs, name, rep = identity(row)
        savings = {ref + "_saved_us": 1000 * (observed[case, seed, index, bs, ref, rep] - float(row["ms_clip"]))
                   for ref in CONTROLS}
        rows.append({**row, **savings})
    return rows


def accuracy_key(r: dict[str, str]) -> AccuracyKey:
    return r["case"], r["seed"], int(r["target"]), r["family"]


def mean_median(values: list[float]) -> float:
    """Give each split and seed one vote, using the median of its three repeats."""
    n = len(REPEATS)
    if not values or len(values) % n:
        raise ValueError(f"Incomplete repeat groups with {len(values)} readings")
    return mean(median(values[i:i + n]) for i in range(0, len(values), n))


def compare(times: list[float], reference: list[float], gap: dict[str, str] | None) -> Row:
    """Use the same repeat positions for differences and the within-seed medians for ratios."""
    a, b = mean_median(times), mean_median(reference)
    savings = [1000 * (x - y) for x, y in zip(reference, times, strict=True)]
    return {"ms": b, "saved_pct": 100 * (1 - a / b), "wins": sum(v > 0 for v in savings),
            "min_saved_us": min(savings), "median_saved_us": median(savings), "max_saved_us": max(savings),
            "gap_pp": float(gap["gap_pp"]) if gap else 0., "lo_pp": float(gap["group_lo_pp"]) if gap else 0.,
            "hi_pp": float(gap["group_hi_pp"]) if gap else 0.}


def summarize(trials: Sequence[Item], out: Path) -> tuple[list[Row], list[Row]]:
    """Return timing and comparison tables. Recompute all statistics when replay trials replace originals."""
    accuracy = {accuracy_key(r): r for r in csv_rows(out / "accuracy.csv") if r["target"] != "pooled"}
    gaps = {(accuracy_key(r), r["baseline"]): r for r in csv_rows(out / "paired.csv") if r["target"] != "pooled"}
    by_trial = {identity(r): r for r in trials}
    if len(by_trial) != len(trials):
        raise ValueError("Duplicate trial identity in the rapid timing table")
    available = {(key[0], key[1]) for key in by_trial}
    rows: list[Row] = []
    for case in (*CASES, "hmdb51"):
        splits = HMDB if case == "hmdb51" else (case,)
        for seed in (*SEEDS, "mean"):
            if case == "hmdb51" and seed != "mean":
                continue
            units = [(d, s) for d in splits for s in (SEEDS if seed == "mean" else (int(seed),))]
            if not set(units).issubset(available):
                continue
            for t in range(4 if case == "ssv2" else 7):
                for b in sorted(BATCHES):
                    groups = {name: [by_trial[d, s, t, b, name, r] for d, s in units for r in REPEATS]
                              for name in FAMILIES}
                    times = {k: [float(r["ms_clip"]) for r in v] for k, v in groups.items()}
                    for name, group in groups.items():
                        key = case, str(seed), t, name
                        score = accuracy[key]
                        metrics = {k: mean_median([float(x[k]) for x in group]) for k in METRICS}
                        q1, q2, q3 = quantiles(times[name], n=4, method="inclusive")
                        info: Row = {"case": case, "seed": seed, "target": t, "bs": b, "family": name,
                                     "tau": float(score["tau"]), "fraction": float(score["fraction"]),
                                     "top1_pct": float(score["top1_pct"]),
                                     "tokens": float(score["tokens"]), "paired_repeats": len(group),
                                     "timed_tokens": mean(float(r["tokens"]) for r in group),
                                     "timed_parents": mean(float(r["parents"]) for r in group),
                                     "timed_top1_pct": mean(float(r["timed_top1_pct"]) for r in group),
                                     **metrics, "clips_s": 1000 / metrics["ms_clip"],
                                     "min_ms": min(times[name]), "p25_ms": q1, "median_ms": q2,
                                     "p75_ms": q3, "max_ms": max(times[name])}
                        for ref in CONTROLS:
                            diff = compare(times[name], times[ref], gaps[key, ref] if ref != name else None)
                            info.update({ref + "_" + field: value for field, value in diff.items()})
                        info["passes"] = bool(info["rapid_rlt_min_saved_us"] > 0 and info["rapid_rlt_lo_pp"] >= 0
                                              and info["lean_lo_pp"] >= 0)
                        rows.append(info)
    comparison = [r for case in AGGREGATES for r in rows if r["case"] == case and r["seed"] == "mean"]
    return rows, comparison


def analyze(source: Path, out: Path) -> None:
    trials: list[Row] = []
    loads: list[Row] = []
    windows: list[Row] = []
    desktop = desktop_logs(source)
    for marker in sorted(source.glob("*/seed?/timing_pairs.csv")):
        rows = consume(marker.parent)
        logs, joined = telemetry(marker.parent, rows, desktop)
        trials.extend(rows)
        loads.extend(logs)
        windows.extend(joined)
    if not trials:
        print(json.dumps({"complete_records": 0, "expected": 6048}))
        return
    timing, comparison = summarize(trials, out)
    tables = {"trials": paired_times(trials), "load": loads, "trial_load": windows,
              "timing": timing, "comparison": comparison}
    with TemporaryDirectory(dir=out) as tmp:
        for name, data in tables.items():
            if data:
                write_table(Path(tmp) / f"{name}.csv", data)
        for name, data in tables.items():
            if data:
                (Path(tmp) / f"{name}.csv").replace(out / f"{name}.csv")
    print(json.dumps({"complete_records": len(trials), "expected": 6048, "timing": len(timing),
                      "comparison": len(comparison), "unsampled": sum(r["n"] == 0 for r in windows)}))


def main() -> None:
    analyze(SOURCE, OUT)


if __name__ == "__main__":
    main()
