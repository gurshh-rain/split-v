"""CPU audit of frozen optimized, parallel and RLT measurements on UCF101 split 1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .benchmark_analysis import Row, check_trial, timed_subset, write_table
from .job import ROOT
from .parallel_stats import (BATCHES, SOURCE as PRIOR, Latency, Scores, Timed, Trials, clip_values,
                             latency, load_scores, parity, seeds, totals_changed)
from .reproduction import TAUS, Curve, bootstrap
from .series import SEEDS
from .ucf_details import N, group_interval

SOURCE = ROOT / "features"
OUT = Path("../optimized_features")
CONTROLS = ("rlt", "parallel")
FAMILIES = (*CONTROLS, "optimized")
KEYS = {f"{family}_{seed}_{tau}": (family, seed, tau)
        for family in FAMILIES for seed in seeds(family) for tau in TAUS}
PRIMARY = 0.4
SAMPLE = timed_subset()
MEASURED = SAMPLE[64:]


def read_scores(path: Path, prior: Scores) -> Scores:
    """The previous study loader verifies the original filenames and labels in order."""
    with np.load(path) as z:
        ids, labels, keys = z["ids"], z["labels"], z["keys"].tolist()
        pred, lengths, changes = z["predictions"], z["lengths"], z["changed_actions"]
    if not np.array_equal(ids, prior.ids) or not np.array_equal(labels, prior.labels):
        raise ValueError(f"Video identity, order or labels differ from the prior study in {path}")
    if len(keys) != len(KEYS) or set(keys) != set(KEYS):
        raise ValueError(f"Missing, duplicate or unexpected operating points in {path}")
    if (any(a.dtype.kind not in "iu" for a in (labels, pred, lengths, changes))
            or pred.shape != (len(KEYS), N) or lengths.shape != pred.shape or changes.shape != (len(SEEDS), len(TAUS))
            or pred.min() < 0 or pred.max() >= 101 or lengths.min() < 1 or lengths.max() > 1568
            or changes.min() < 0 or changes.max() > N * 8 * 49):
        raise ValueError(f"Invalid class, length or decision arrays in {path}")
    return Scores(ids, labels, dict(zip(keys, pred, strict=True)), dict(zip(keys, lengths, strict=True)), changes)


def paired(a: Curve, b: Curve) -> Row:
    """Each input has one correctness percentage per video, already averaged across paired seeds."""
    gap = bootstrap(a - b)
    return {"optimized_pct": float(a.mean()), "baseline_pct": float(b.mean()), "gap_pp": gap["mean"],
            "video_lo_pp": gap["lo"], "video_hi_pp": gap["hi"]}


def compare_accuracy(data: Scores) -> list[Row]:
    rows: list[Row] = []
    targets: list[tuple[float, ...]] = [(t,) for t in TAUS] + [TAUS]
    for taus in targets:
        a, at = clip_values(data, "optimized", taus)
        for name in CONTROLS:
            b, bt = clip_values(data, name, taus)
            group = group_interval(data.ids, a - b)
            rows.append({"tau": taus[0] if len(taus) == 1 else "pooled", "baseline": name, **paired(a, b),
                         "group_lo_pp": group["lo"], "group_hi_pp": group["hi"],
                         "optimized_tokens": at, "baseline_tokens": bt, "token_change_pct": 100 * (at / bt - 1)})
    return rows


def accuracy(data: Scores, prior: Scores) -> dict[str, int]:
    rows: list[Row] = []
    current: list[Row] = []
    historical: list[Row] = []
    for key, (family, seed, tau) in KEYS.items():
        identity: Row = {"family": family, "seed": seed, "tau": tau}
        pred, lengths = data.predictions[key], data.lengths[key]
        correct = int((pred == data.labels).sum())
        rows.append({**identity, "clips": N, "correct": correct, "top1_pct": 100 * correct / N,
                     "tokens": float(lengths.mean())})
        if family == "optimized":
            base = f"parallel_{seed}_{tau}"
            current.append({**identity, "decisions": N * 8 * 49, "changed_actions": int(data.changes[seed, TAUS.index(tau)]),
                            **parity(pred, data.predictions[base], lengths, data.lengths[base], data.labels)})
        else:
            historical.append({**identity, **parity(pred, prior.predictions[key], lengths, prior.lengths[key], data.labels)})
    write_table(OUT / "accuracy.csv", rows)
    write_table(OUT / "accuracy_comparisons.csv", compare_accuracy(data))
    write_table(OUT / "accuracy_parity.csv", current)
    write_table(OUT / "prior_parity.csv", historical)
    return {"settings": len(rows), "full_changed_actions": int(data.changes.sum()),
            **{"full_" + k: v for k, v in totals_changed(current).items()},
            **{"prior_controls_" + k: v for k, v in totals_changed(historical).items()}}


def repeats(tau: float) -> range:
    return range(5 if tau == PRIMARY else 3)


def trial_file(bs: int, repeat: int, key: str) -> Path:
    return SOURCE / "timing" / f"{bs}_{repeat}_{key}.json"


def check_duration(times: Curve, expected: Curve, bs: int, path: Path) -> None:
    if (times.shape != (len(MEASURED) // bs, len(expected)) or not np.isfinite(times).all() or times.min() <= 0
            or not np.allclose(times.sum(0) * 1000 / len(MEASURED), expected, rtol=1e-10, atol=1e-10)):
        raise ValueError(f"Invalid raw batch durations or aggregate milliseconds in {path}")


def read_trial(bs: int, repeat: int, key: str, data: Scores) -> Timed:
    path = trial_file(bs, repeat, key)
    t: Timed = json.loads(path.read_bytes())
    direct = KEYS[key][2] == PRIMARY
    if ((t["bs"], t["trial"], t["method"], t["layout"]) != (bs, repeat, key, "packed")
            or t["ids"] != data.ids[MEASURED].tolist() or t["warmup_ids"] != data.ids[SAMPLE[64 - 2 * bs:64]].tolist()
            or ("direct" in t) != direct or ("direct_end_ns" in t) != direct or t["start_ns"] >= t["end_ns"]):
        raise ValueError(f"Wrong method, order, warm-up, layout or pass schedule in {path}")
    check_trial(t, data.labels[SAMPLE[64 - 2 * bs:]].astype(float))
    stages = np.array([t["ms"][k] for k in ("embed", "selection", "assembly", "transformer")])
    check_duration(np.asarray(t["batch_s"]), stages, bs, path)
    if direct:
        raw = t["direct"]
        check_duration(np.asarray(raw["batch_s"])[:, None], np.array([raw["ms_clip"]]), bs, path)
        if t["direct_end_ns"] <= t["end_ns"]:
            raise ValueError(f"Invalid direct window in {path}")
    for result in ([t, t["direct"]] if direct else [t]):
        pred, lengths = np.asarray(result["predictions"]), np.asarray(result["lengths"])
        if (pred.shape != (len(MEASURED),) or lengths.shape != pred.shape or pred.dtype.kind not in "iu"
                or lengths.dtype.kind not in "iu" or pred.min() < 0 or pred.max() >= 101
                or lengths.min() < 1 or lengths.max() > 1568):
            raise ValueError(f"Unexpected classes or token counts in {path}")
    return t


def audit_rows(data: Scores, trials: Trials, bs: int) -> list[Row]:
    rows: list[Row] = []
    for key, (family, seed, tau) in KEYS.items():
        reference = trials[key][0]
        for t in trials[key]:
            p, n = np.asarray(t["predictions"]), np.asarray(t["lengths"])
            direct = t.get("direct")
            rows.append({"bs": bs, "tau": tau, "family": family, "seed": seed, "repeat": t["trial"],
                         "setting": t["setting"], "gpu_pct": t["gpu_pct"], "staged_ms": t["ms_clip"],
                         **{k + "_ms": v for k, v in t["ms"].items()}, "direct_ms": direct["ms_clip"] if direct else None,
                         "predictions_vs_r0": int(np.count_nonzero(p != reference["predictions"])),
                         "lengths_vs_r0": int(np.count_nonzero(n != reference["lengths"])),
                         "predictions_vs_full": int(np.count_nonzero(p != data.predictions[key][MEASURED])),
                         "lengths_vs_full": int(np.count_nonzero(n != data.lengths[key][MEASURED])),
                         "direct_predictions_vs_staged": int(np.count_nonzero(p != direct["predictions"])) if direct else None,
                         "direct_lengths_vs_staged": int(np.count_nonzero(n != direct["lengths"])) if direct else None})
    return rows


def trial_parity(data: Scores, trials: Trials, bs: int) -> list[Row]:
    rows: list[Row] = []
    for seed in SEEDS:
        for tau in TAUS:
            a, b = trials[f"optimized_{seed}_{tau}"], trials[f"parallel_{seed}_{tau}"]
            for x, y in zip(a, b, strict=True):
                delta = parity(np.asarray(x["predictions"]), np.asarray(y["predictions"]),
                               np.asarray(x["lengths"]), np.asarray(y["lengths"]), data.labels[MEASURED])
                rows.append({"bs": bs, "tau": tau, "seed": seed, "trial": x["trial"], **delta})
    return rows


def distribution(name: str, measure: Latency) -> Row:
    values = measure.trajectory
    return {name: measure.estimate, name + "_min": min(values), name + "_max": max(values),
            **{f"{name}_r{i}": values[i] if i < len(values) else None for i in repeats(PRIMARY)}}


def contrast(a: Latency, b: Latency, gap: float) -> Row:
    wins = sum(x < y for x, y in zip(a.trajectory, b.trajectory, strict=True))
    return {"optimized_ms": a.estimate, "baseline_ms": b.estimate, "saved_ms": b.estimate - a.estimate,
            "speedup": b.estimate / a.estimate, "saved_pct": 100 * (1 - a.estimate / b.estimate),
            "faster_repeats": wins, "repeats": len(a.trajectory), "gap_pp": gap,
            "faster_and_no_top1_drop_observed": a.estimate < b.estimate and round(gap * N * len(SEEDS) / 100) >= 0}


def summarize(data: Scores, trials: Trials, bs: int, tau: float) -> dict[str, list[Row]]:
    """Use paired video differences. Repeated timings of a clip never enlarge the test sample."""
    tables: dict[str, list[Row]] = {name: [] for name in
                                    ("timing", "direct", "timing_comparisons", "direct_comparisons", "timed_accuracy")}
    staged: dict[str, Latency] = {}
    selectors: dict[str, Latency] = {}
    outer: dict[str, Latency] = {}
    full: dict[str, Curve] = {}
    timed: dict[str, Curve] = {}
    for family in FAMILIES:
        runs = [trials[f"{family}_{s}_{tau}"] for s in seeds(family)]
        staged[family] = latency(runs, lambda t: t["ms_clip"])
        selectors[family] = latency(runs, lambda t: t["ms"]["selection"])
        full[family], tokens = clip_values(data, family, (tau,))
        pred = np.asarray([[t["predictions"] for t in group] for group in runs])
        timed[family] = 100 * (pred == data.labels[MEASURED]).mean((0, 1))
        identity: Row = {"bs": bs, "tau": tau, "family": family, "seeds": len(runs),
                         "repeats": len(runs[0]), "timed_clips": len(MEASURED)}
        tables["timing"].append({**identity, **distribution("ms_clip", staged[family]),
                                 **distribution("selection_ms", selectors[family]), "clips_s": 1000 / staged[family].estimate,
                                 "timed_tokens": mean(t["tokens"] for group in runs for t in group),
                                 "full_top1_pct": float(full[family].mean()), "full_tokens": tokens})
        if tau == PRIMARY:
            outer[family] = latency(runs, lambda t: t["direct"]["ms_clip"])
            tables["direct"].append({**identity, "direct_ms": outer[family].estimate,
                                     **{f"repeat_{i}_ms": v for i, v in enumerate(outer[family].trajectory)}})
    for name in CONTROLS:
        target: Row = {"bs": bs, "tau": tau, "baseline": name}
        gap = float((full["optimized"] - full[name]).mean())
        tables["timed_accuracy"].append({**target, "timed_n": len(MEASURED), **paired(timed["optimized"], timed[name])})
        tables["timing_comparisons"].append({**target, **contrast(staged["optimized"], staged[name], gap),
                                              "selector_speedup": selectors[name].estimate / selectors["optimized"].estimate})
        if tau == PRIMARY:
            tables["direct_comparisons"].append({**target, **contrast(outer["optimized"], outer[name], gap)})
    return tables


def timing(data: Scores) -> dict[str, int]:
    expected = {trial_file(bs, i, key) for bs in BATCHES for key, (_, _, tau) in KEYS.items() for i in repeats(tau)}
    found = set((SOURCE / "timing").glob("*.json"))
    if found != expected:
        raise ValueError(f"Missing timing files: {sorted(expected - found)[:5]}, extra: {sorted(found - expected)[:5]}")
    settings: dict[str, str] = {}
    tables: dict[str, list[Row]] = {"audit_trials": [], "timing_parity": []}
    for bs in BATCHES:
        trials = {k: [read_trial(bs, i, k, data) for i in repeats(t)] for k, (_, _, t) in KEYS.items()}
        for key, runs in trials.items():
            control = key.replace("optimized_", "parallel_")
            setting = settings.setdefault(control, trials[control][0]["setting"])
            if any(r["setting"] != setting for r in runs):
                raise ValueError(f"Changed setting at {key} for batch {bs}, expected {setting}")
        tables["audit_trials"].extend(audit_rows(data, trials, bs))
        tables["timing_parity"].extend(trial_parity(data, trials, bs))
        for tau in TAUS:
            for name, rows in summarize(data, trials, bs, tau).items():
                tables.setdefault(name, []).extend(rows)
    for name, rows in tables.items():
        write_table(OUT / (name + ".csv"), rows)
    audit = tables["audit_trials"]
    return {"staged": len(audit), "direct": sum(r["direct_ms"] is not None for r in audit),
            **{"timed_" + k: v for k, v in totals_changed(tables["timing_parity"]).items()},
            **{k: sum(int(r[k]) for r in audit if r[k] is not None) for k in audit[0] if "_vs_" in k}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("accuracy", "all"))
    args = parser.parse_args()
    prior = load_scores(PRIOR / "accuracy.npz")
    data = read_scores(SOURCE / "accuracy.npz", prior)
    OUT.mkdir(parents=True, exist_ok=True)
    counts = accuracy(data, prior)
    if args.stage == "all":
        counts.update(timing(data))
    (OUT / "audit.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
