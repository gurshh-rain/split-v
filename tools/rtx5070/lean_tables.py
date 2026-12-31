"""Summarize the observed trials using per-seed medians and fully matched time differences."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

OUT = Path("../lean_study")
RAW = Path("runs/rtx5070/lean")
CASES = ("ucf101", "hmdb51", "ssv2")
NAMES = ("rlt", "fine_rlt", "parallel", "lean", "student", "conditional", "aware")
Key = tuple[str, str, int, int, int, str]
Row = dict[str, float | int | str | bool]


def save(name: str, rows: list[Row]) -> None:
    if not rows:
        raise ValueError(f"No evidence to write for {name}")
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(name: str) -> list[dict[str, str]]:
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ident(row: dict) -> Key:
    return (row["case"], str(row["seed"]), int(row["index"]), int(row["bs"]), int(row["repeat"]), row["name"])


def summarize(trials: dict[Key, dict], metrics: list[dict[str, str]]) -> list[Row]:
    source = {(r["case"], int(r["target"]), int(r["bs"]), r["family"]): r for r in metrics
              if r["seed"] == "mean" and r["case"] in CASES}
    if len(source) != 378:
        raise ValueError(f"Expected 378 aggregate rows, got {len(source)}")
    results: list[Row] = []
    for case in CASES:
        groups = [case] if case != "hmdb51" else ["hmdb51_1", "hmdb51_2", "hmdb51_3"]
        units = [(split, str(seed)) for split in groups for seed in range(3)]
        for target in range(4 if case == "ssv2" else 7):
            for bs in (1, 8, 32):
                for family in NAMES:
                    trial_sets = [[trials[split, seed, target, bs, rep, family] for rep in range(3)]
                                  for split, seed in units]
                    current = source[case, target, bs, family]
                    result: Row = {key: current[key] for key in ("case", "target", "bs", "family", "fraction",
                                   "timed_tokens", "gap_pp", "lo_pp", "hi_pp")}
                    for k in ("ms_clip", "selection_ms", "embed_ms", "assembly_ms", "transformer_ms"):
                        result[k] = mean(median(float(z[k]) for z in y) for y in trial_sets)
                    result["clips_s"] = 1000 / float(result["ms_clip"])
                    result["paired_repeats"] = 3 * len(units)
                    for baseline in ("fine_rlt", "rlt", "parallel", "lean", "student", "conditional"):
                        controls = [[trials[split, seed, target, bs, rep, baseline] for rep in range(3)]
                                    for split, seed in units]
                        bench = mean(median(float(z["ms_clip"]) for z in y) for y in controls)
                        savings = [1000 * (float(a["ms_clip"]) - float(b["ms_clip"]))
                                   for u, v in zip(controls, trial_sets, strict=True) for a, b in zip(u, v, strict=True)]
                        result[baseline + "_saved_pct"] = 100 * (1 - float(result["ms_clip"]) / bench)
                        result[baseline + "_wins"] = sum(v > 0 for v in savings)
                        result[baseline + "_min_saved_us"] = min(savings)
                        result[baseline + "_max_saved_us"] = max(savings)
                    result["passes"] = bool(float(result["fine_rlt_min_saved_us"]) > 0 and float(result["lo_pp"]) >= 0)
                    results.append(result)
    return results


def sensitivity(primary: dict[Key, dict], metrics: list[dict[str, str]]) -> None:
    audits: list[Row] = []
    new = primary.copy()
    counters: dict[Path, np.ndarray] = {}
    for path in sorted((RAW / "sensitivity").glob("*/seed?/timing/*.json")):
        row = json.loads(path.read_bytes())
        k = ident(row)
        old = primary[k]
        log = path.parent.parent / row["load_file"]
        if log not in counters:
            counters[log] = np.loadtxt(log, delimiter=",", skiprows=1)
        buf = counters[log]
        w = buf[(buf[:, 0] >= row["start_ns"] / 1e6) & (buf[:, 0] <= row["end_ns"] / 1e6)]
        if not len(w):
            raise ValueError(f"Load unavailable for repeat {k}")
        new[k] = row
        audits.append({"case": k[0], "seed": k[1], "index": k[2], "bs": k[3], "repeat": k[4], "name": k[5],
                       "initial_ms": old["ms_clip"], "second_ms": row["ms_clip"],
                       "cpu_median_pct": float(np.median(w[:, 5])), "other_gpu_median_pct": float(np.median(w[:, 2])),
                       "invalid": int(w[:, 4].sum())})
    if audits:
        save("load_repeats.csv", audits)
        save("sensitivity.csv", summarize(new, metrics))


def main() -> None:
    trials = {ident(row): row for row in load("trials.csv")}
    if len(trials) != 6048:
        raise ValueError("Wait for the full validated sweep")
    metrics = load("timing.csv")
    primary = summarize(trials, metrics)
    for r in primary:
        reference = next(m for m in metrics if m["seed"] == "mean" and all(m[k] == r[k]
                          for k in ("case", "target", "bs", "family")))
        if not np.isclose(r["ms_clip"], float(reference["ms_clip"])) or r["passes"] != (
                reference["all_faster_and_lower_bound_nonnegative"] == "True"):
            raise ValueError(f"Recalculation differs at {r}")
    save("comparison.csv", primary)
    sensitivity(trials, metrics)
    groups: dict[str, list[float]] = defaultdict(list)
    for r in primary:
        if r["family"] == "aware":
            groups[str(r["case"])].append(float(r["fine_rlt_saved_pct"]))
    print(json.dumps({k: {"wins": sum(x > 0 for x in v), "of": len(v)} for k, v in groups.items()}))


if __name__ == "__main__":
    main()
