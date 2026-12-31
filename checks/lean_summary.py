"""Join completed, validated timing blocks to paired accuracy and sampled shared-desktop load."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from .benchmark_analysis import Row, write_table
from .job import digest
from .lean_stats import CASES, HMDB, OUT, REQUIRED, SEEDS, SOURCE
from .series import read

METRICS = ("ms_clip", "selection_ms", "staged_ms", "embed_ms", "assembly_ms", "transformer_ms")
Key = tuple[str, int, int, int, str]
N = 448


def load(rows: list[dict], path: Path) -> Row:
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if len(data) < 2 or data.shape[1] != 7 or not np.all(np.diff(data[:, 0]) > 0):
        raise ValueError(f"Invalid load readings in {path}")
    a = min(r["start_ns"] for r in rows) / 1e6
    b = max(r["end_ns"] for r in rows) / 1e6
    samples = data[(data[:, 0] >= a) & (data[:, 0] <= b)]
    if not len(samples):
        raise ValueError(f"No telemetry covering the measurements in {path}")
    return {"case": rows[0]["case"], "seed": rows[0]["seed"], "file": path.name,
            "trials": len(rows), "samples": len(samples), "invalid_counters": int(samples[:, 4].sum()),
            "max_gap_s": float(np.diff(data[:, 0]).max() / 1000), "other_gpu_p50": np.median(samples[:, 2]),
            "other_gpu_p95": np.percentile(samples[:, 2], 95), "other_gpu_max": samples[:, 2].max(),
            "cpu_p50": np.median(samples[:, 5]), "cpu_p95": np.percentile(samples[:, 5], 95),
            "disk_p95_mb_s": np.percentile(samples[:, 6], 95) / 1e6,
            "first_missing_s": max(0., (data[0, 0] - a) / 1000),
            "last_missing_s": max(0., (b - data[-1, 0]) / 1000)}


def consume(folder: Path) -> tuple[dict[Key, list[Row]], list[Row]]:
    case, seed = folder.parent.name, int(folder.name[-1])
    grid = read(folder / "locked.json")
    n = len(grid["fractions"])
    with (folder / "timing_pairs.csv").open(encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))
    if len(pairs) != n * 6 or any(int(r["changed_cells"]) or int(r["changed_predictions"])
                                   or int(r["changed_lengths"]) for r in pairs):
        raise ValueError(f"Action, prediction or token drift at {folder}")
    key_hash = digest(folder / "accuracy.npz")
    by_load: dict[str, list[dict]] = defaultdict(list)
    by_case: dict[Key, list[Row]] = defaultdict(list)
    reference: tuple[list[str], list[int]] | None = None
    for p in sorted((folder / "timing").glob("*.json")):
        r = read(p)
        if reference is None:
            reference = (r["ids"], r["labels"])
        if (r["accuracy_sha256"] != key_hash or len(set(r["ids"])) != N or reference != (r["ids"], r["labels"])
                or r["case"] != case or r["seed"] != seed or r["lengths"] != r["staged_lengths"]
                or r["predictions"] != r["staged_predictions"] or r["tau"] != grid["taus"][r["index"]]):
            raise ValueError(f"Mismatched timing record {p}")
        by_load[r["load_file"]].append({k: r[k] for k in ("case", "seed", "start_ns", "end_ns")})
        row: Row = {k: r[k] for k in ("case", "seed", "index", "tau", "fraction", "bs", "name",
                                      "repeat", *METRICS, "gpu_pct", "load_file", "start_ns", "end_ns")}
        row.update({"tokens": mean(r["lengths"]), "timed_top1_pct": 100 * float(np.mean(
            np.asarray(r["predictions"]) == r["labels"]))})
        by_case[case, seed, r["index"], r["bs"], r["name"]].append(row)
    expected = {(case, seed, t, b, m) for t in range(n) for b in (1, 8, 32) for m in REQUIRED}
    if set(by_case) != expected or any([r["repeat"] for r in x] != [0, 1, 2] for x in by_case.values()):
        raise ValueError(f"Missing or duplicate repetitions in {folder}")
    return by_case, [load(rows, folder / name) for name, rows in by_load.items()]


def main() -> None:
    with (OUT / "paired.csv").open(encoding="utf-8") as f:
        gaps = {(r["case"], r["seed"], int(r["target"]), r["family"]): r for r in csv.DictReader(f)
                if r["target"] != "pooled" and r["baseline"] == "fine_rlt"}
    rows: dict[Key, list[Row]] = {}
    loads: list[Row] = []
    for path in sorted(SOURCE.glob("*/seed?/timing_pairs.csv")):
        values, logs = consume(path.parent)
        rows.update(values)
        loads.extend(logs)
    if not rows:
        raise ValueError("No completed matched trial series")
    trials = [row for group in rows.values() for row in group]
    write_table(OUT / "trials.csv", trials)
    write_table(OUT / "load.csv", loads)
    summaries: list[Row] = []
    for case in (*CASES, "hmdb51"):
        splits = HMDB if case == "hmdb51" else (case,)
        for seed in (*SEEDS, "mean"):
            if case == "hmdb51" and seed != "mean":
                continue
            seeds = SEEDS if seed == "mean" else (int(seed),)
            units = [(d, s) for d in splits for s in seeds]
            if not all((d, s, 0, 1, "rlt") in rows for d, s in units):
                continue
            for t in range(4 if case == "ssv2" else 7):
                for bs in (1, 8, 32):
                    controls = [rows[d, s, t, bs, "fine_rlt"] for d, s in units]
                    baseline = mean(median(float(r["ms_clip"]) for r in sub) for sub in controls)
                    for name in sorted(REQUIRED):
                        comparisons = [rows[d, s, t, bs, name] for d, s in units]
                        timings = {m: mean(median(float(r[m]) for r in sub) for sub in comparisons) for m in METRICS}
                        paired = [float(a["ms_clip"]) - float(b["ms_clip"])
                                  for left, right in zip(controls, comparisons, strict=True)
                                  for a, b in zip(left, right, strict=True)]
                        gap = gaps.get((case, str(seed), t, name))
                        if name != "fine_rlt" and gap is None:
                            raise ValueError(f"Missing accuracy pair for {case} seed {seed} target {t} {name}")
                        saved = 100 * (1 - timings["ms_clip"] / baseline)
                        summaries.append({"case": case, "seed": seed, "target": t, "bs": bs, "family": name,
                                          "fraction": mean(float(x[0]["fraction"]) for x in comparisons),
                                          **timings, "clips_s": 1000 / timings["ms_clip"], "fine_rlt_ms": baseline,
                                          "saved_pct": saved, "wins": sum(x > 0 for x in paired),
                                          "pairs": len(paired), "min_saved_ms": min(paired), "max_saved_ms": max(paired),
                                          "timed_tokens": mean(float(x[0]["tokens"]) for x in comparisons),
                                          "gap_pp": float(gap["gap_pp"]) if gap else 0.,
                                          "lo_pp": float(gap["group_lo_pp"]) if gap else 0.,
                                          "hi_pp": float(gap["group_hi_pp"]) if gap else 0.,
                                          "all_faster_and_lower_bound_nonnegative": bool(
                                              gap and min(paired) > 0 and float(gap["group_lo_pp"]) >= 0)})
    write_table(OUT / "timing.csv", summaries)
    print(json.dumps({"complete_records": len(trials), "expected": 6048, "rows": len(summaries)}))


if __name__ == "__main__":
    main()
