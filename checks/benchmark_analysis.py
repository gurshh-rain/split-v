"""Aggregate frozen-point CUDA and Apple measurements without using test data to adjust a budget."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple, TypedDict

import numpy as np

from .reproduction import POLICIES, REFERENCE, REPRO, TAUS, Curve, Gap, bootstrap, read_grid

S0 = REPRO.parent
S5 = S0.parent / "stage5"
FIG = S0.parent / "figures"
LAYOUTS = ("padded", "packed")
KS = (6, 12, 18, 24, 30, 36, 42)
APPLE = {"full": "all tokens", "rlt_0.4": "RLT tau0.4", "mac_knob_0.4": "SPLIT-V @0.3698",
         "rlt_0.8": "RLT tau0.8", "mac_knob_0.8": "SPLIT-V @0.2285"}
Column = float | int | str | bool | None
Row = dict[str, Column]
Key = tuple[int, str, str]


class Point(NamedTuple):
    family: str
    method: str
    seeds: int
    top1_pct: float
    tokens: float
    gflops: float


class Timings(TypedDict):
    embed: float
    selection: float
    assembly: float
    transformer: float


class Trial(TypedDict):
    bs: int
    n: int
    trial: int
    layout: str
    method: str
    setting: str
    tokens: float
    processed: float
    ms: Timings
    ms_clip: float
    accuracy: float
    gflops: float
    selection_gflops: float
    clips_s: float
    peak_allocated: int
    peak_reserved: int
    gpu_pct: float
    predictions: list[int]
    lengths: list[int]
    batch_s: list[list[float]]


class Mac(TypedDict):
    total_ms: float
    tokens: float
    padded_tokens: float
    acc: float
    ms: dict[str, float]


class Profile(TypedDict):
    bs: int
    n: int
    layout: str
    method: str
    trial: int
    attention_ms: float


class Estimate(NamedTuple):
    point: Point
    layout: str
    times: tuple[float, ...]
    correct: Curve
    by_seed: Curve

    @property
    def latency(self) -> float:
        return median(self.times)


Trials = dict[Key, list[Trial]]


def write_table(file: Path, rows: Sequence[Row]) -> None:
    """Store recalculable tables separately from immutable source results."""
    if not rows:
        raise ValueError(f"Refusing to write an empty result to {file}")
    with file.open("w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def family(key: str) -> str:
    if key == "full":
        return "All tokens"
    if key.startswith("frame_"):
        return "Per-frame SPLIT"
    if key.startswith(("splitv_", "mac_knob_")):
        return "SPLIT-V"
    if key.startswith("rlt_"):
        return "RLT"
    return "Other controls"


def reference_points() -> list[Point]:
    """Associate each policy seed with its fixed RLT calibration target. Keep controls separate."""
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with (S0 / "reference_points.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["platform"] != "RTX5070":
                continue
            if int(row["n"]) != 3783:
                raise ValueError("Expected the full UCF101 split-1 evaluation")
            name: str = row["setting"]
            if name == "uniform_fine":
                key = "full"
            elif name.startswith("rlt@tau"):
                key = "rlt_" + row["rlt_tau"]
            elif name.split("@")[0] in POLICIES:
                key = "splitv_" + row["rlt_tau"]
            elif name.startswith("vpolicy_rho0.4_f1@k"):
                key = "frame_" + name.split("@k")[1]
            else:
                key = "control/" + name
            grouped[key].append(row)
    points: list[Point] = []
    for key, rows in grouped.items():
        if key.startswith("splitv_") and sorted(int(r["seed"]) for r in rows) != [0, 1, 2]:
            raise ValueError(f"Missing or duplicate seed at {key}")
        points.append(Point(family(key), key, len(rows), mean(float(r["top1_pct"]) for r in rows),
                            mean(float(r["tokens"]) for r in rows), mean(float(r["common_gflops"]) for r in rows)))
    if len(points) != 67:
        raise ValueError(f"Found {len(points)} of 67 pooled reference points")
    return points


def frontier(costs: dict[str, float], scores: dict[str, float]) -> list[str]:
    """All nondominated measured settings. Tied costs share the best score. No interpolation."""
    return sorted((a for a in costs if not any(
        costs[b] <= costs[a] and scores[b] >= scores[a] and (costs[b] < costs[a] or scores[b] > scores[a])
        for b in costs)), key=costs.__getitem__)


def group_sensitivity() -> list[Row]:
    """Resample all clips of a class/group together, weighting the resampled groups by their clip counts."""
    with np.load(REFERENCE.parent / "camera_motion.npz") as source:
        paths = source["test_paths"]
        labels = source["test_labels"]
    groups, inverse, sizes = np.unique([str(path).rsplit("_c", 1)[0] for path in paths],
                                       return_inverse=True, return_counts=True)
    if len(groups) != 707 or len(paths) != 3783:
        raise ValueError("Expected 707 UCF101 split-1 source groups and 3,783 clips")
    samples = np.random.default_rng(0).integers(len(groups), size=(2000, len(groups)))
    n = sizes[samples].sum(1)
    result: list[Row] = []
    for platform, prefix in (("M5", REFERENCE), ("RTX5070", REPRO)):
        grid = read_grid(prefix)
        if not np.array_equal(grid.labels, labels):
            raise ValueError(f"Class order differs between {prefix} and camera-motion IDs")
        gaps: Curve = 100 * (grid.policy - grid.rlt)
        for tau, delta in zip([*TAUS, "pooled"], [*gaps.transpose(1, 0, 2), gaps.mean(1)], strict=True):
            totals = np.bincount(inverse, weights=delta.mean(0))
            lo, hi = np.percentile(totals[samples].sum(1) / n, (2.5, 97.5))
            result.append({"platform": platform, "tau": tau, "groups": len(groups),
                           "seed0_pp": float(delta[0].mean()), "seed1_pp": float(delta[1].mean()),
                           "seed2_pp": float(delta[2].mean()), "mean_pp": float(delta.mean()),
                           "cluster_lo_pp": float(lo), "cluster_hi_pp": float(hi)})
    return result


def timed_subset() -> np.ndarray:
    return np.sort(np.random.default_rng(1234).permutation(3783)[:512])


def original_mac() -> dict[str, Mac]:
    data: dict = json.loads((REFERENCE.parent / "timing_breakdown.json").read_text("utf-8"))
    if (data["bs"], data["n_clips"], data["device"], data["amp"]) != (8, 496, "mps", True):
        raise ValueError("Unexpected Apple timing protocol")
    mac: dict[str, Mac] = {k: data["methods"][v] for k, v in APPLE.items()}
    identifiers = ["uniform_fine", "rlt@tau0.4", f"{POLICIES[0]}@r0.3698", "rlt@tau0.8", f"{POLICIES[0]}@r0.2285"]
    indices = timed_subset()[16:]
    with np.load(str(REFERENCE) + "_per_clip.npz") as z:
        for label, ref in zip(identifiers, mac.values(), strict=True):
            lengths = z[label + "__tokens"][indices]
            correct = z[label + "__correct"][indices]
            if (lengths.mean() != ref["tokens"] or correct.mean() != ref["acc"] or
                    lengths.reshape(-1, 8).max(1).mean() != ref["padded_tokens"]):
                raise ValueError(f"Saved {label} predictions do not reproduce the Mac timing subset")
    return mac


def script_minutes(path: Path) -> float:
    match = re.search(r"^saved .* \(([0-9.]+) min\)$", path.read_text("utf-8"), flags=re.MULTILINE)
    if match is None:
        raise ValueError(f"Training has no final duration in {path}")
    return float(match[1])


def load_training() -> tuple[float, float, float]:
    record: dict = json.loads((S0 / "splitv_cuda_test.json").read_text("utf-8"))
    if record.get("exit_code") != 0 or not record.get("outputs"):
        raise RuntimeError("Stage 0 training must finish successfully before analysis")
    return (script_minutes(REFERENCE.parent / "phase4_splitv_rho0.4_kl.log"),
            script_minutes(S0 / "splitv_cuda_test.log"), record["wall_seconds"] / 60)


def check_trial(t: Trial, labels: Curve) -> None:
    """Check the 512-video sample, two discarded batches, and timing units against raw batch totals."""
    bs, n = t["bs"], t["n"]
    if bs not in (1, 8, 32) or t["layout"] not in LAYOUTS or n != len(labels) - 2 * bs:
        raise ValueError(f"Unexpected protocol for {t['method']} at batch {bs}, n={n}")
    lengths = np.asarray(t["lengths"])
    expected = lengths if t["layout"] == "packed" else lengths.reshape(-1, bs).max(1)
    scores = np.asarray(t["predictions"])
    if lengths.shape != (n,) or scores.shape != (n,) or np.min(lengths) < 1 or np.max(lengths) > 1568:
        raise ValueError(f"Invalid per-clip arrays for {t['method']}")
    checks = {"tokens": (lengths.mean(), t["tokens"]), "processed": (expected.mean(), t["processed"]),
              "accuracy": ((scores == labels[2 * bs:]).mean(), t["accuracy"]),
              "latency": (sum(t["ms"].values()), t["ms_clip"]), "rate": (1000 / t["ms_clip"], t["clips_s"]),
              "batches": (np.asarray(t["batch_s"]).sum() * 1000 / n, t["ms_clip"])}
    for metric, (actual, saved) in checks.items():
        if not math.isclose(float(actual), saved, abs_tol=1e-10):
            raise ValueError(f"{t['method']}, {bs}, trial {t['trial']}, {metric} mismatch {actual} vs {saved}")


def sample_labels() -> Curve:
    with np.load(str(REPRO) + "_per_clip.npz") as z:
        labels: Curve = z["labels"].astype(float)
    return labels[timed_subset()]


def load_trials(files: Sequence[Path]) -> Trials:
    labels: Curve = sample_labels()
    groups: dict[Key, list[Trial]] = defaultdict(list)
    for file in files:
        with file.open(encoding="utf-8") as f:
            for line in f:
                t: Trial = json.loads(line)
                check_trial(t, labels)
                groups[t["bs"], t["layout"], t["method"]].append(t)
    if not groups:
        raise ValueError(f"No timing data in {files}")
    for key, rows in groups.items():
        if sorted(t["trial"] for t in rows) != [0, 1, 2] or len({t["setting"] for t in rows}) != 1:
            raise ValueError(f"Expected trials 0–2 at one setting for {key}")
    return {key: sorted(rows, key=lambda t: t["trial"]) for key, rows in sorted(groups.items())}


def span(metric: str, values: Iterable[float]) -> Row:
    data: list[float] = list(values)
    if not all(math.isfinite(value) for value in data):
        raise ValueError(f"Nonfinite data for {metric}")
    return {metric: median(data), metric + "_min": min(data), metric + "_max": max(data)}


def summarize_trials(groups: Trials, apple: dict[str, Mac]) -> list[Row]:
    """Retain separate estimates per checkpoint and layout, including both within-layout and padded baselines."""
    table: list[Row] = []
    for (bs, layout, method), rows in groups.items():
        ref = apple[method] if bs == 8 and method in apple else None
        time: float = median(t["ms_clip"] for t in rows)
        full: float = median(t["ms_clip"] for t in groups[bs, layout, "full"])
        base: float = median(t["ms_clip"] for t in groups[bs, "padded", "full"])
        padded: float = median(t["ms_clip"] for t in groups[bs, "padded", method])
        stages: Row = {k: v for part in ("embed", "selection", "assembly", "transformer")
                       for k, v in span(part + "_ms", (t["ms"][part] for t in rows)).items()}
        table.append({"bs": bs, "layout": layout, "method": method, "setting": rows[0]["setting"],
                      "clips": rows[0]["n"], "trials": len(rows), "top1_pct": mean(t["accuracy"] * 100 for t in rows),
                      **span("ms_clip", (t["ms_clip"] for t in rows)), **span("clips_s", (t["clips_s"] for t in rows)),
                      **stages, **span("backbone_ms", (t["ms_clip"] - t["ms"]["selection"] for t in rows)),
                      **span("peak_allocated_MiB", (t["peak_allocated"] / 2**20 for t in rows)),
                      **span("peak_reserved_MiB", (t["peak_reserved"] / 2**20 for t in rows)),
                      **span("gpu_pct", (t["gpu_pct"] for t in rows)),
                      "tokens": mean(t["tokens"] for t in rows), "processed": mean(t["processed"] for t in rows),
                      "padding_overhead_pct": 100 * (mean(t["processed"] for t in rows) / mean(t["tokens"] for t in rows) - 1),
                      "gflops": mean(t["gflops"] for t in rows), "selection_gflops": rows[0]["selection_gflops"],
                      "speedup_full": full / time, "speedup_full_padded": base / time, "speedup_padded": padded / time,
                      "mac_top1_pct": ref["acc"] * 100 if ref else None, "mac_tokens": ref["tokens"] if ref else None,
                      "mac_processed": ref["padded_tokens"] if ref else None, "mac_ms": ref["total_ms"] if ref else None,
                      "mac_clips_s": 1000 / ref["total_ms"] if ref else None,
                      **{f"mac_{part}_ms": ref["ms"][part] if ref else None
                         for part in ("select", "embed", "assemble", "transformer")},
                      "speedup_mac": ref["total_ms"] / time if ref else None})
    return table


def compare_layouts(groups: Trials) -> list[Row]:
    """Compare paired clips and report any discrepancies, including class changes that preserve accuracy."""
    labels: Curve = sample_labels()
    table: list[Row] = []
    for (bs, layout, method), rows in groups.items():
        if layout != "padded":
            continue
        compact = groups[bs, "packed", method]
        for p, q in zip(rows, compact, strict=True):
            pred_p, pred_q = np.array(p["predictions"]), np.array(q["predictions"])
            y = labels[2 * bs:]
            table.append({"bs": bs, "method": method, "trial": p["trial"], "n": len(y),
                          "token_count_changes": int(np.count_nonzero(np.array(p["lengths"]) != q["lengths"])),
                          "class_changes": int(np.count_nonzero(pred_p != pred_q)),
                          "correctness_changes": int(np.count_nonzero((pred_p == y) != (pred_q == y))),
                          "top1_change_pp": 100 * (q["accuracy"] - p["accuracy"]),
                          "saved_ms": p["ms_clip"] - q["ms_clip"],
                          **{k + "_saved_ms": v - q["ms"][k] for k, v in p["ms"].items()}})
    return table


def pooled(groups: Trials, layout: str, key: str, labels: Curve) -> Estimate:
    """Pool policy seeds inside each timing trial. Each video remains one observation for the bootstrap."""
    keys: list[str] = [key]
    if key.startswith("splitv_"):
        keys.extend(key.replace("splitv_", f"splitv_s{s}_") for s in (1, 2))
    records: list[list[Trial]] = [groups[8, layout, name] for name in keys]
    times: tuple[float, ...] = tuple(mean(t["ms_clip"] for t in trial) for trial in zip(*records, strict=True))
    scores: Curve = np.array([[(np.array(t["predictions"]) == labels[16:]) for t in rows] for rows in records],
                             dtype=float).mean(1)
    point = Point(family(key), key, len(keys), float(100 * scores.mean()),
                  mean(t["tokens"] for rows in records for t in rows), mean(t["gflops"] for rows in records for t in rows))
    return Estimate(point, layout, times, scores.mean(0), scores)


def measurements(groups: Trials) -> list[Estimate]:
    labels: Curve = sample_labels()
    methods = ["full", *(f"rlt_{t}" for t in TAUS), *(f"splitv_{t}" for t in TAUS), *(f"frame_{k}" for k in KS)]
    return [pooled(groups, layout, k, labels) for layout in LAYOUTS for k in methods]


def performance_table(measured: list[Estimate], reference: list[Point]) -> list[Row]:
    source: dict[str, float] = {row.method: row.top1_pct for row in reference}
    rows: list[Row] = []
    for layout in LAYOUTS:
        run = [m for m in measured if m.layout == layout]
        best = frontier({m.point.method: m.latency for m in run}, {m.point.method: m.point.top1_pct for m in run})
        for m in run:
            ci = bootstrap(m.correct * 100)
            rows.append({"layout": layout, "bs": 8, "clips": len(m.correct), **m.point._asdict(),
                         "top1_lo": ci["lo"], "top1_hi": ci["hi"],
                         "padded_bs16_full_test_pct": source[m.point.method], **span("ms_clip", m.times),
                         **span("clips_s", (1000 / t for t in m.times)), "frontier": m.point.method in best})
    return rows


def time_matches(measured: list[Estimate]) -> list[Row]:
    """All 49 pairs per layout. Descriptive 5% time window fixed before timing, without interpolating test scores."""
    rows: list[Row] = []
    for layout in LAYOUTS:
        ms = [m for m in measured if m.layout == layout]
        for a in (m for m in ms if m.point.family == "SPLIT-V"):
            for b in (m for m in ms if m.point.family == "RLT"):
                ratio = max(a.latency, b.latency) / min(a.latency, b.latency)
                delta = a.point.top1_pct - b.point.top1_pct
                ci: Gap | None = bootstrap(100 * (a.correct - b.correct)) if ratio <= 1.05 else None
                rows.append({"layout": layout, "splitv": a.point.method, "rlt": b.point.method,
                             "splitv_ms": a.latency, "rlt_ms": b.latency, "ratio": ratio, "within_5pct": ci is not None,
                             "splitv_pct": a.point.top1_pct, "rlt_pct": b.point.top1_pct, "gap_pp": delta,
                             "relative_accuracy_pct": 100 * delta / b.point.top1_pct,
                             **{f"gap_s{i}_pp": float(100 * (v - b.correct).mean()) for i, v in enumerate(a.by_seed)},
                             "lo_pp": ci["lo"] if ci else None, "hi_pp": ci["hi"] if ci else None})
    return rows


def attention_table(file: Path, groups: Trials) -> list[Row]:
    """Decompose the median-total wall trial using the separately profiled median core attention time."""
    profiles: dict[Key, list[Profile]] = defaultdict(list)
    with file.open(encoding="utf-8") as stream:
        for line in stream:
            r: Profile = json.loads(line)
            profiles[r["bs"], r["layout"], r["method"]].append(r)
    rows: list[Row] = []
    for key, recordings in sorted(profiles.items()):
        if sorted(p["trial"] for p in recordings) != [0, 1, 2] or len({p["n"] for p in recordings}) != 1:
            raise ValueError(f"Unexpected profiler protocol for {key}")
        trial = sorted(groups[key], key=lambda t: t["ms_clip"])[1]
        core = median(p["attention_ms"] for p in recordings)
        residual = trial["ms"]["transformer"] - core
        if not 0 < core or residual < 0:
            raise ValueError(f"Separate attention profile exceeds the measured transformer time for {key}")
        rows.append({"bs": key[0], "layout": key[1], "method": key[2], "trial": trial["trial"], "n": trial["n"],
                     "profile_n": recordings[0]["n"], **trial["ms"], "ms_clip": trial["ms_clip"],
                     **span("attention_ms", (p["attention_ms"] for p in recordings)), "remaining_ms": residual})
    return rows
