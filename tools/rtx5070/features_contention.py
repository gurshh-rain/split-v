"""Join processor, engine and Fusion activity to recorded intervals. CPU only."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

RAW = Path("runs/rtx5070/features")
OUT = Path("../optimized_features")
Array = NDArray[np.float64]


class Window(NamedTuple):
    key: str
    mode: str
    start: float
    end: float


def windows() -> list[Window]:
    observations: list[Window] = []
    for path in sorted((RAW / "timing").glob("*.json")):
        raw = json.loads(path.read_bytes())
        observations.append(Window(path.stem, "staged", raw["start_ns"] / 1e6, raw["end_ns"] / 1e6))
        if "direct" in raw:
            observations.append(Window(path.stem, "direct", raw["end_ns"] / 1e6, raw["direct_end_ns"] / 1e6))
    for path in sorted((RAW / "direct").glob("*.json")):
        raw = json.loads(path.read_bytes())
        observations.append(Window(path.stem, "confirmation", raw["start_ns"] / 1e6, raw["end_ns"] / 1e6))
    return observations


def profile(values: Array) -> dict[str, float]:
    return dict(zip(("min", "median", "p95", "max"), np.percentile(values, (0, 50, 95, 100)).tolist(), strict=True))


def iso(time: float) -> str:
    return datetime.fromtimestamp(time / 1000).astimezone().isoformat(timespec="milliseconds")


def broad(data: Array) -> dict[str, object]:
    return {"start": iso(data[0, 0]), "end": iso(data[-1, 0]), "n": len(data),
            "other_engine_pct": profile(data[:, 2]), "largest_other_pct": profile(data[:, 3]),
            "samples_with_invalid_counters": int((data[:, 4] > 0).sum()), "invalid_count": int(data[:, 4].sum()),
            "cpu_pct": profile(data[data[:, 5] >= 0, 5]), "disk_MB_s": profile(data[data[:, 6] >= 0, 6] / 1e6),
            "max_gap_s": float(np.diff(data[:, 0]).max() / 1000)}


def weights(data: Array, trial: Window) -> Array:
    return np.maximum(0, np.minimum(trial.end, data[1:, 0]) - np.maximum(trial.start, data[:-1, 0]))


def main() -> None:
    trials = windows()
    gpu = np.loadtxt(RAW / "engine.csv", delimiter=",", skiprows=1)
    fit = np.loadtxt(RAW / "ablation_engine.csv", delimiter=",", skiprows=1)
    busy = np.loadtxt(RAW / "busy_ablation_engine.csv", delimiter=",", skiprows=1)
    extra = np.loadtxt(RAW / "direct_engine.csv", delimiter=",", skiprows=1)
    cad = np.vstack([np.loadtxt(RAW / name, delimiter=",", skiprows=1) for name in ("fusion.csv", "fusion2.csv")])
    if len(trials) != 966 or not np.all(np.diff(cad[:, 0]) > 0):
        raise ValueError("Check trial files and timestamps")
    valid = (cad[:, 3] >= 0) & (cad[:, 3] <= 100) & (cad[:, 6] == 0)
    coverage: list[float] = []
    joined: list[dict[str, int | str | float | None]] = []
    for trial in trials:
        intervals = weights(cad, trial) * valid[1:] * (np.diff(cad[:, 0]) < 2500)
        seconds = intervals.sum() / 1000
        fraction = float(intervals.sum() / (trial.end - trial.start))
        coverage.append(fraction)
        trace = extra if trial.mode == "confirmation" else gpu
        load = weights(trace, trial)
        if load.sum() <= 0:
            raise ValueError(f"No GPU data for {trial}")
        joined.append({"trial": trial.key, "pass": trial.mode, "start": iso(trial.start), "end": iso(trial.end),
                       "elapsed_s": (trial.end - trial.start) / 1000,
                       "other_3d_pct": float(np.average(trace[1:, 2], weights=load)),
                       "other_3d_peak_pct": float(trace[1:, 2][load > 0].max()),
                       "cpu_pct": float(np.average(trace[1:, 5], weights=load)),
                       "cpu_peak_pct": float(trace[1:, 5][load > 0].max()),
                       "fusion_seconds": seconds, "fusion_coverage": fraction,
                       "fusion_3d_pct": float(np.average(cad[1:, 3], weights=intervals)) if seconds else None,
                       "fusion_3d_peak_pct": float(cad[1:, 3][intervals > 0].max()) if seconds else None})
    with (OUT / "trial_load.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(joined[0]))
        writer.writeheader()
        writer.writerows(joined)
    fraction = np.asarray(coverage)
    report = {"ablation_window": broad(fit), "busy_ablation": broad(busy), "timing_window": broad(gpu),
              "confirmation": broad(extra),
              "fusion": {"process_id": int(cad[0, 1]), "process_started": iso(cad[0, 2]),
                         "first": iso(cad[0, 0]), "last": iso(cad[-1, 0]), "n": len(cad),
                         "invalid": int((~valid).sum()), "max_gap_s": float(np.diff(cad[:, 0]).max() / 1000),
                         "engine3d_pct": profile(cad[valid, 3]), "max_other_engine_pct": profile(cad[valid, 4]),
                         "active_samples": int((cad[valid, 3] > 0).sum()),
                         "max_memory_counter_bytes": int(cad[valid, 5].max()),
                         "whole_windows": int((fraction > .99999).sum()), "unobserved": int((fraction == 0).sum()),
                         "partial": int(((fraction > 0) & (fraction <= .99999)).sum())}}
    (OUT / "load.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["fusion"]))


if __name__ == "__main__":
    main()
