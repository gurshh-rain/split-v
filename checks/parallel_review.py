"""Audit batch boundaries, GPU load and outer-boundary timings against the per-trial records."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple, TypedDict

import numpy as np

from .benchmark_analysis import Row, timed_subset, write_table
from .job import digest
from .parallel_stats import (BATCHES, FAMILIES, KEYS, OUT, REPEATS, SOURCE, Scores, Timed, Trials,
                             load_scores, load_trials, seeds)
from .reproduction import TAUS, Curve, bootstrap
from .series import SEEDS, completed


class Meter(NamedTuple):
    start: Curve
    end: Curve
    own: Curve
    other: Curve


class AblationTrial(TypedDict):
    bs: int
    seed: int
    variant: str
    repeat: int
    start_ns: int
    end_ns: int
    ms_clip: float
    batch_s: list[float]


def ablation(data: Scores, fit_ids: list[str]) -> None:
    meta = completed("parallel/ablation")
    for source in ("checks/parallel_ablation.py", "checks/parallel_timing.py", "splitv/splitv_policy.py"):
        if meta["source_sha256"][source] != digest(Path(source)):
            raise ValueError(f"Changed ablation source: {source}")
    raw = json.loads((SOURCE / "ablation_trials.json").read_bytes())
    ids = set(raw["ids"])
    if (len(ids) != 64 or ids.intersection(data.ids) or ids.intersection(fit_ids)
            or raw["tau"] != 0.4 or raw["warmup_batches"] != 2 or raw["changed_actions"]):
        raise ValueError("Check ablation identities, threshold and parity")
    variants = ("loop", "uncached", "cached", "trimmed", "scalar", "parallel")
    records: list[AblationTrial] = raw["trials"]
    meter = read_load(SOURCE / "ablation_engine.csv")
    measured: dict[tuple[int, int, str, int], float] = {}
    flat: list[Row] = []
    for r in records:
        bs = r["bs"]
        if (len(r["batch_s"]) != 64 // bs or min(r["batch_s"]) <= 0
                or not np.isclose(sum(r["batch_s"]) * 1000 / 64, r["ms_clip"])):
            raise ValueError(f"Invalid ablation duration at batch {bs}")
        measured[bs, r["seed"], r["variant"], r["repeat"]] = r["ms_clip"]
        _, other = load_during(meter, r["start_ns"], r["end_ns"])
        flat.append({"bs": bs, "seed": r["seed"], "variant": r["variant"], "repeat": r["repeat"],
                     "ms_clip": r["ms_clip"], "other_3d_pct": other})
    if len(measured) != len(records) or len(records) != 270:
        raise ValueError("Incomplete or duplicate ablation records")
    summary: list[Row] = []
    for bs in BATCHES:
        for name in variants:
            values = [[measured[bs, seed, name, i] for i in range(5)] for seed in SEEDS]
            times = [mean(g) for g in zip(*values, strict=True)]
            summary.append({"bs": bs, "variant": name, "ms_clip": mean(median(g) for g in values),
                            "min": min(times), "median": median(times), "max": max(times),
                            **{f"repeat_{i}": t for i, t in enumerate(times)}})
    write_table(OUT / "ablation.csv", summary)
    write_table(OUT / "ablation_repeats.csv", flat)


def read_load(path: Path) -> Meter:
    """A counter at time t covers the interval since its preceding sample."""
    rows = np.loadtxt(path, delimiter=",", skiprows=1)
    if (rows.shape[1] != 7 or not np.isfinite(rows).all() or not np.all(np.diff(rows[:, 0]) > 0)
            or rows[:, 1].max() < 10):
        raise ValueError("Missing or invalid WDDM readings on the RTX 5070 engine")
    return Meter(rows[:-1, 0], rows[1:, 0], rows[1:, 1], rows[1:, 2])


def load_during(meter: Meter, start_ns: int, end_ns: int) -> tuple[float, float]:
    weight = np.maximum(0, np.minimum(meter.end, end_ns / 1e6) - np.maximum(meter.start, start_ns / 1e6))
    if weight.sum() <= 0:
        raise ValueError(f"WDDM measurements do not overlap {start_ns} to {end_ns}")
    return float(np.average(meter.own, weights=weight)), float(np.average(meter.other, weights=weight))


def decisions(bs: int, data: Scores) -> tuple[np.ndarray, Curve]:
    with np.load(SOURCE / f"decisions_{bs}.npz") as z:
        a, e = z["actions"], z["errors"]
        if (not np.array_equal(z["ids"], data.ids[timed_subset()[64:]]) or tuple(z["taus"]) != TAUS
                or tuple(z["seeds"]) != SEEDS or a.shape != (21, 2, 448, 8, 49) or e.shape != (21,)
                or not np.isfinite(e).all() or e.max() > 1e-4 or a.max() > 2 or np.any(a[:, :, :, 0] == 0)):
            raise ValueError(f"Invalid decision audit at batch {bs}")
    return a, e


def boundaries(bs: int, data: Scores, trials: Trials, reference: np.ndarray) -> list[Row]:
    a, errors = decisions(bs, data)
    rows: list[Row] = []
    for seed in SEEDS:
        for j, t in enumerate(TAUS):
            idx = seed * len(TAUS) + j
            loop, parallel = a[idx]
            counts = np.array([0, 1, 4])[a[idx]].sum((-2, -1))
            changes = (loop != parallel)
            row: Row = {"bs": bs, "seed": seed, "tau": t, "decisions": int(loop.size),
                        "max_abs_logit_error": float(errors[idx]), "action_differences": int(changes.sum()),
                        "clips_different": int(changes.any((1, 2)).sum()),
                        "length_differences": int(np.count_nonzero(counts[0] != counts[1]))}
            for side, family in enumerate(("loop", "parallel")):
                runs = trials[f"{family}_{seed}_{t}"]
                row[family + "_actions_vs_bs32"] = int(np.count_nonzero(a[idx, side] != reference[idx, side]))
                row[family + "_lengths_vs_timing"] = sum(int(np.count_nonzero(counts[side] != run["lengths"]))
                                                        for run in runs)
            rows.append(row)
    return rows


def check_outer(trial: Timed, load: Meter) -> tuple[float, float]:
    raw = trial["direct"]
    times = np.asarray(raw["batch_s"])
    ms = float(raw["ms_clip"])
    if (times.shape != (448 // trial["bs"],) or times.min() <= 0 or not np.isclose(times.sum() * 1000 / 448, ms)
            or raw["lengths"] != trial["lengths"] or raw["predictions"] != trial["predictions"]):
        raise ValueError(f"Check direct pass for {trial['method']}, batch {trial['bs']}, repeat {trial['trial']}")
    _, other = load_during(load, trial["end_ns"], trial["direct_end_ns"])
    return ms, other


def comparisons(bs: int, trials: Trials, data: Scores, meter: Meter) -> list[Row]:
    index = timed_subset()[64:]
    rows: list[Row] = []
    for key, (family, seed, tau) in KEYS.items():
        runs = trials[key]
        predictions = np.asarray([r["predictions"] for r in runs])
        lengths = np.asarray([r["lengths"] for r in runs])
        for r in runs:
            i = r["trial"]
            own, other = load_during(meter, r["start_ns"], r["end_ns"])
            direct, external = check_outer(r, meter) if tau == 0.4 else (None, None)
            rows.append({"bs": bs, "tau": tau, "family": family, "seed": seed, "repeat": i,
                         "selection_ms": r["ms"]["selection"], "staged_ms": r["ms_clip"], "direct_ms": direct,
                         "gpu_pct": r["gpu_pct"], "process_3d_pct": own, "other_3d_pct": other,
                         "direct_other_3d_pct": external,
                         "predictions_vs_r0": int(np.count_nonzero(predictions[i] != predictions[0])),
                         "lengths_vs_r0": int(np.count_nonzero(lengths[i] != lengths[0])),
                         "predictions_vs_full": int(np.count_nonzero(predictions[i] != data.predictions[key][index])),
                         "lengths_vs_full": int(np.count_nonzero(lengths[i] != data.lengths[key][index]))})
    return rows


def primary(trials: Trials, bs: int) -> list[Row]:
    rows: list[Row] = []
    for family in FAMILIES:
        runs = [trials[f"{family}_{s}_0.4"] for s in seeds(family)]
        direct = [[r["direct"]["ms_clip"] for r in group] for group in runs]
        rows.append({"bs": bs, "family": family, "direct_ms": mean(median(g) for g in direct),
                     **{f"repeat_{r}_ms": mean(g[r] for g in direct) for r in REPEATS}})
    return rows


def matched_accuracy(trials: Trials, data: Scores, bs: int) -> list[Row]:
    """Conditional check on the timed cohort at the actual batch size. Never count repeats as new videos."""
    labels = data.labels[timed_subset()[64:]]
    rows: list[Row] = []
    for tau in TAUS:
        correct: dict[str, Curve] = {}
        for family in FAMILIES:
            pred = np.asarray([[t["predictions"] for t in trials[f"{family}_{seed}_{tau}"]]
                               for seed in seeds(family)])
            correct[family] = (pred == labels).mean((0, 1)) * 100.
        for name in ("rlt", "original", "loop"):
            gap = bootstrap(correct["parallel"] - correct[name])
            rows.append({"bs": bs, "tau": tau, "baseline": name, "timed_n": len(labels),
                         "parallel_pct": float(correct["parallel"].mean()), "baseline_pct": float(correct[name].mean()),
                         "gap_pp": gap["mean"], "video_lo_pp": gap["lo"], "video_hi_pp": gap["hi"]})
    return rows


def provenance() -> None:
    for name in ("check", "accuracy", "audit", "timing"):
        meta = completed("parallel/" + name)
        for source, expected in meta["source_sha256"].items():
            if source.startswith("splitv/") or source in ("checks/parallel.py", f"checks/parallel_{name}.py"):
                if digest(Path(source)) != expected:
                    raise ValueError(f"Different implementation for {name}: {source}")
    with (SOURCE / "timing.log").open(encoding="utf-8") as f:
        recorded = next(json.loads(line)["meter_sha256"] for line in f if line.startswith('{"meter_sha256"'))
    if digest(Path("checks/parallel_load.ps1")) != recorded:
        raise ValueError("GPU meter changed")
    if len(list((SOURCE / "timing").glob("*.json"))) != len(BATCHES) * len(REPEATS) * len(KEYS):
        raise ValueError("Unexpected number of timing files")


def main() -> None:
    provenance()
    data = load_scores(SOURCE / "accuracy.npz")
    fit = json.loads((SOURCE / "fit_audit.json").read_bytes())
    if len(set(fit["ids"])) != 544 or set(fit["ids"]) & set(data.ids):
        raise ValueError("Check data separation")
    identity = json.loads((SOURCE / "identity.json").read_bytes())
    if (identity["accuracy_sha256"] != digest(SOURCE / "accuracy.npz")
            or identity["manifest"] != digest(SOURCE / "identity.csv")):
        raise ValueError("Recheck identity before pairing results")
    ablation(data, fit["ids"])
    ref, _ = decisions(32, data)
    meter = read_load(SOURCE / "engine.csv")
    checks: list[Row] = []
    tests: list[Row] = []
    outer: list[Row] = []
    subset_scores: list[Row] = []
    for bs in BATCHES:
        trials = load_trials(SOURCE / "timing", bs, data)
        checks.extend(boundaries(bs, data, trials, ref))
        tests.extend(comparisons(bs, trials, data, meter))
        outer.extend(primary(trials, bs))
        subset_scores.extend(matched_accuracy(trials, data, bs))
    write_table(OUT / "decisions.csv", checks)
    write_table(OUT / "audit_trials.csv", tests)
    write_table(OUT / "direct.csv", outer)
    write_table(OUT / "timed_accuracy.csv", subset_scores)
    print(json.dumps({"verified_records": len(tests), "decisions": sum(int(r["decisions"]) for r in checks),
                      "action_differences": sum(int(r["action_differences"]) for r in checks),
                      "outer_measurements": sum(r["direct_ms"] is not None for r in tests)}))


if __name__ == "__main__":
    main()
