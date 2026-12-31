"""Reconcile direct, outer-boundary model timings with the independent synchronized-stage trials."""

from __future__ import annotations

import json
from statistics import mean, median

import numpy as np

from .benchmark_analysis import Row, write_table
from .features_stats import (FAMILIES, KEYS, MEASURED, OUT, PRIMARY, PRIOR, SOURCE, check_duration,
                             clip_values, contrast, read_scores, read_trial, repeats, trial_file)
from .parallel_stats import BATCHES, Latency, Scores, load_scores, seeds
from .reproduction import TAUS


def validate(data: Scores) -> list[Row]:
    expected = {SOURCE / "direct" / trial_file(bs, i, k).name for k, (_, _, t) in KEYS.items()
                if t != PRIMARY for bs in BATCHES for i in repeats(t)}
    if set((SOURCE / "direct").glob("*.json")) != expected:
        raise ValueError("Incomplete whole-model confirmation sweep")
    rows: list[Row] = []
    for key, (family, seed, t) in KEYS.items():
        for bs in BATCHES:
            for i in repeats(t):
                previous = read_trial(bs, i, key, data)
                if t == PRIMARY:
                    raw = previous["direct"]
                else:
                    path = SOURCE / "direct" / trial_file(bs, i, key).name
                    raw = json.loads(path.read_bytes())
                    for attr in ("method", "bs", "trial", "ids", "warmup_ids", "setting"):
                        if raw[attr] != previous[attr]:
                            raise ValueError(f"Different {attr} in {path}")
                    if raw["start_ns"] >= raw["end_ns"]:
                        raise ValueError(f"Invalid timing window in {path}")
                    check_duration(np.asarray(raw["batch_s"])[:, None], np.asarray([raw["ms_clip"]]), bs, path)
                pred, lengths = np.asarray(raw["predictions"]), np.asarray(raw["lengths"])
                if pred.shape != (len(MEASURED),) or lengths.shape != pred.shape:
                    raise ValueError(f"Check the number of clips in {bs}, {key}, repeat {i}")
                rows.append({"bs": bs, "tau": t, "family": family, "seed": seed, "repeat": i,
                             "direct_ms": raw["ms_clip"], "staged_ms": previous["ms_clip"],
                             "predictions_vs_staged": int(np.count_nonzero(pred != previous["predictions"])),
                             "lengths_vs_staged": int(np.count_nonzero(lengths != previous["lengths"]))})
    return rows


def main() -> None:
    scores = read_scores(SOURCE / "accuracy.npz", load_scores(PRIOR / "accuracy.npz"))
    rows = validate(scores)
    write_table(OUT / "outer_trials.csv", rows)
    indexed = {(r["bs"], r["tau"], r["family"], r["seed"], r["repeat"]): float(r["direct_ms"]) for r in rows}
    summaries: list[Row] = []
    pairs: list[Row] = []
    for bs in BATCHES:
        for tau in TAUS:
            estimates: dict[str, Latency] = {}
            for name in FAMILIES:
                times = [[indexed[bs, tau, name, seed, i] for i in repeats(tau)] for seed in seeds(name)]
                groups = tuple(mean(g) for g in zip(*times, strict=True))
                ms = mean(median(v) for v in times)
                estimates[name] = Latency(ms, groups)
                summaries.append({"bs": bs, "tau": tau, "family": name, "direct_ms": ms, "clips_s": 1000 / ms,
                                  "min": min(groups), "max": max(groups),
                                  **{f"repeat_{i}": groups[i] if i < len(groups) else None for i in range(5)}})
            for control in ("parallel", "rlt"):
                gap = clip_values(scores, "optimized", (tau,))[0] - clip_values(scores, control, (tau,))[0]
                a, b = estimates["optimized"], estimates[control]
                diffs = [y - x for x, y in zip(a.trajectory, b.trajectory, strict=True)]
                pairs.append({"bs": bs, "tau": tau, "baseline": control, **contrast(a, b, float(gap.mean())),
                              "paired_saving_min_ms": min(diffs), "paired_saving_max_ms": max(diffs)})
    write_table(OUT / "outer.csv", summaries)
    write_table(OUT / "outer_comparisons.csv", pairs)
    print(json.dumps({"direct_passes": len(rows),
                      **{k: sum(int(r[k]) for r in rows) for k in ("predictions_vs_staged", "lengths_vs_staged")}}))


if __name__ == "__main__":
    main()
