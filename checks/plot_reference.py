"""Render measured figures only. From the repository run python -m checks.plot_reference --help."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, median
from typing import Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from .benchmark_analysis import (APPLE, FIG, LAYOUTS, S0, S5, Estimate, Mac, Point, Row, Trials, attention_table,
                                 compare_layouts, frontier, group_sensitivity, load_training, load_trials, measurements, original_mac,
                                 performance_table, reference_points, summarize_trials, time_matches, write_table)
from .reproduction import TAUS

INK, TEXT, GRID = "#28364B", "#46566C", "#E1E7EF"
BLUE, ORANGE, GREEN, GRAY = "#165BB2", "#BC501A", "#007B68", "#626B7A"
COLORS = {"SPLIT-V": BLUE, "RLT": ORANGE, "Per-frame SPLIT": GREEN, "All tokens": INK, "Other controls": "#99A6B6"}
SHAPES = {"SPLIT-V": "o", "RLT": "^", "Per-frame SPLIT": "s", "All tokens": "*", "Other controls": "."}
PRIMARY = tuple(COLORS)[:4]
LABELS = ("All tokens", "RLT   τ = 0.4", "SPLIT-V @0.3698", "RLT   τ = 0.8", "SPLIT-V @0.2285")
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 8, "legend.fontsize": 8.2,
    "xtick.labelsize": 8.2, "ytick.labelsize": 8.2, "text.color": INK, "axes.labelcolor": TEXT,
    "axes.edgecolor": "#B8C4D2", "xtick.color": TEXT, "ytick.color": TEXT, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "axes.labelpad": 5,
    "grid.color": GRID, "grid.linewidth": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.65, "ytick.major.width": 0.65, "legend.frameon": False,
    "lines.solid_capstyle": "round", "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
}


def save(fig: Figure, name: str) -> None:
    """Keep all figures at a common print width. Raise on clipped titles, legends, labels or tick text."""
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    if min(bounds.x0, bounds.y0, fig.get_figwidth() - bounds.x1, fig.get_figheight() - bounds.y1) < -0.005:
        raise ValueError(f"Clipped {name} at {bounds.bounds}")
    for suffix in (".pdf", ".png"):
        fig.savefig(FIG / (name + suffix), facecolor="white")
    plt.close(fig)
    print(json.dumps({"figure": name, "width_in": fig.get_figwidth(), "height_in": fig.get_figheight()}))


def sym(color: str, marker: str, label: str) -> Line2D:
    return Line2D([], [], linestyle="none", marker=marker, markersize=7.5 if marker == "*" else 5.5,
                  color=color, label=label)


def symbols() -> list[Line2D]:
    labels = ("SPLIT-V · 3 seeds", "RLT", "Per-frame SPLIT · seed 0", "All tokens")
    return [sym(COLORS[f], SHAPES[f], label) for f, label in zip(PRIMARY, labels, strict=True)]


def legend(fig: Figure, markers: Sequence[Line2D | Patch], columns: int) -> None:
    fig.legend(handles=markers, loc="upper center", bbox_to_anchor=(.5, .995), ncol=columns,
               columnspacing=1.35, handletextpad=.4, handlelength=1.1, borderaxespad=.25)


def split_axes() -> tuple[Figure, Axes, Axes]:
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.32), sharey=True)
    fig.subplots_adjust(left=.089, right=.982, bottom=.17, top=.79, wspace=.12)
    a.set_ylabel("Top-1 accuracy (%)")
    for ax in (a, b):
        ax.grid(axis="y")
    return fig, a, b


def curve(ax: Axes, points: list[Point], cost: Literal["tokens", "gflops"]) -> None:
    for family in reversed(PRIMARY):
        data = sorted((p for p in points if p.family == family), key=lambda p: getattr(p, cost))
        ax.plot([getattr(p, cost) for p in data], [p.top1_pct for p in data], color=COLORS[family],
                marker=SHAPES[family], ms=8.5 if family == "All tokens" else 5.5, mec="white", mew=.6,
                lw=1.6 if family == "SPLIT-V" else 1.25, ls="--" if family == "Per-frame SPLIT" else "-")
    ax.axhline(next(p.top1_pct for p in points if p.method == "full"), color=GRAY, lw=.8, dashes=(3, 3), zorder=1)
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.grid(axis="y")


def token_figure(points: list[Point], gate: dict) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.52), gridspec_kw={"width_ratios": (1.28, 1)})
    fig.subplots_adjust(left=.087, right=.985, bottom=.16, top=.787, wspace=.32)
    a.set_title("A   Accuracy by token count")
    curve(a, points, "tokens")
    a.set(xlim=(300, 1640), ylim=(91, 95.9), xticks=(400, 800, 1200, 1568), xlabel="Mean retained tokens per clip")
    a.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    a.legend(handles=symbols(), loc="lower right", borderaxespad=.3, handlelength=1, handletextpad=.45)
    b.set_title("B   SPLIT-V minus RLT")
    b.axvline(0, color=TEXT, lw=.85, zorder=0)
    b.axhspan(6.5, 7.5, color="#EEF3F9", zorder=0)
    b.set(yticks=range(8), yticklabels=[f"τ {t:g}" for t in TAUS] + ["Mean"], ylim=(7.5, -.6),
          xlim=(-.62, 2.6), xticks=[0, 1, 2], xlabel="Top-1 difference (points)")
    for backend, offset, marker, color in (("m5", -.16, "D", GRAY), ("cuda", .16, "o", BLUE)):
        metrics = gate[backend]
        if tuple(r["tau"] for r in metrics["curve"]) != TAUS:
            raise ValueError("Inconsistent threshold order")
        for j, gap in enumerate([r["gap_pp"] for r in metrics["curve"]] + [metrics["gap_pp"]]):
            b.hlines(j + offset, gap["lo"], gap["hi"], lw=1.4, color=color)
            b.plot(gap["mean"], j + offset, marker=marker, ms=5.3 if j == 7 else 4.5, color=color, mec="white", mew=.55)
    b.grid(axis="x")
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y", length=0)
    b.legend(handles=[sym(GRAY, "D", "M5"), sym(BLUE, "o", "RTX 5070")], borderaxespad=.4, loc="center right",
             bbox_to_anchor=(1., .37), handlelength=1, handletextpad=.35)
    fig.text(.087, .915, "UCF101 split 1   /   3,783 videos", color=TEXT, fontsize=8.5)
    fig.text(.985, .915, "95% paired bootstrap intervals", color=TEXT, fontsize=8.5, ha="right")
    save(fig, "reference_tokens")


def compute_figure(points: list[Point]) -> None:
    score = {p.method: p.top1_pct for p in points}
    arithmetic = {p.method: p.gflops for p in points}
    tokens = {p.method: p.tokens for p in points}
    best = frontier(arithmetic, score)
    efficient = frontier(tokens, score)
    write_table(S0 / "pooled_points.csv", [{**p._asdict(), "gflops_frontier": p.method in best,
                                           "token_frontier": p.method in efficient} for p in points])
    fig, a, b = split_axes()
    a.set_title("A   Analytical cost")
    b.set_title("B   All 67 operating points")
    curve(a, points, "gflops")
    for ax in (a, b):
        ax.set(xlim=(15, 121), ylim=(90.5, 95.95), xticks=[20, 40, 60, 80, 100, 120], xlabel="GFLOPs per clip")
    for family in reversed(COLORS):
        data = [p for p in points if p.family == family]
        size: float = 65 if family == "All tokens" else 22
        b.scatter([p.gflops for p in data], [p.top1_pct for p in data], marker=SHAPES[family],
                  color=COLORS[family], edgecolors="white", linewidths=.45, s=size, zorder=2)
    b.step([arithmetic[m] for m in best], [score[m] for m in best], where="post", color=INK, lw=1.1, zorder=1)
    b.legend(handles=[Line2D([], [], color=INK, lw=1.1, label="Pareto frontier"),
                      sym(COLORS["Other controls"], ".", "Other controls")], loc="lower right", handlelength=1.45)
    legend(fig, symbols(), 4)
    save(fig, "reference_compute")


def reproduction() -> None:
    data: list[Point] = reference_points()
    gate: dict = json.loads((S0 / "gate.json").read_text(encoding="utf-8"))
    for row in gate["cuda"]["curve"]:
        pt = next(p for p in data if p.method == f"splitv_{row['tau']}")
        if not np.isclose(pt.top1_pct, row["policy_pct"]) or not np.isclose(pt.tokens, mean(row["policy_seed_tokens"])):
            raise ValueError(f"Mismatch in pooled point {pt.method}")
    write_table(S0 / "group_sensitivity.csv", group_sensitivity())
    token_figure(data, gate)
    compute_figure(data)


def training() -> None:
    mac, cuda, wall = load_training()
    write_table(S0 / "training_times.csv",
                [{"device": "Apple M5", "seed": 0, "script_minutes": mac, "wall_minutes": None, "workers": 1},
                 {"device": "RTX 5070", "seed": 0, "script_minutes": cuda, "wall_minutes": wall, "workers": 8}])
    fig, ax = plt.subplots(figsize=(6.6, 1.61))
    fig.subplots_adjust(left=.155, right=.982, bottom=.34, top=.915)
    ax.barh([1, 0], [mac, cuda], height=.54, color=[GRAY, BLUE])
    ax.set(xlim=(0, max(mac, cuda) * 1.19), ylim=(-.59, 1.59), yticks=[1, 0],
           yticklabels=["Apple M5", "RTX 5070"], xlabel="Training time reported by the script (min)")
    for i, v in enumerate((cuda, mac)):
        ax.annotate(f"{v:.1f} min", (v, i), xytext=(5, 0), textcoords="offset points", va="center", weight="bold",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    save(fig, "reference_training")


def timing_plot(data: list[Estimate], quantities: dict[str, tuple[float, ...]], xlabel: str, name: str) -> None:
    """Each interval spans all three observed trials. Connect only the empirical latency frontier."""
    fig, a, b = split_axes()
    limits: list[float] = [t for values in quantities.values() for t in values]
    margin: float = .04 * (max(limits) - min(limits))
    for ax, layout, title in ((a, "padded", "A   Padded CUDA"), (b, "packed", "B   Packed CUDA")):
        ax.set_title(title)
        ax.set(xlabel=xlabel, xlim=(min(limits) - margin, max(limits) + margin))
        ax.xaxis.set_major_locator(MaxNLocator(5, steps=(1, 2, 5, 10)))
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        points = [m for m in data if m.layout == layout]
        score = {m.point.method: m.point.top1_pct for m in points}
        costs = {m.point.method: m.latency for m in points}
        best = frontier(costs, score)
        xs = {k: median(quantities[f"{layout}/{k}"]) for k in costs}
        ax.step([xs[k] for k in best], [score[k] for k in best], color=GRAY, where="post", lw=.95, zorder=1)
        for m in reversed(points):
            k, f = m.point.method, m.point.family
            samples: tuple[float, ...] = quantities[f"{layout}/{k}"]
            ax.errorbar(xs[k], score[k], xerr=[[xs[k] - min(samples)], [max(samples) - xs[k]]],
                        fmt=SHAPES[f], ms=5.8 if f == "All tokens" else 3.2, color=COLORS[f],
                        mec="white", mew=.32, elinewidth=.75, capsize=1.35, barsabove=False)
    a.margins(y=.12)
    b.margins(y=.12)
    legend(fig, [*symbols(), Line2D([], [], color=GRAY, lw=.95, label="Frontier")], 5)
    save(fig, name)


def latency_figure(data: list[Estimate]) -> None:
    timing_plot(data, {f"{m.layout}/{m.point.method}": m.times for m in data},
                "Latency (ms per clip)", "cuda_latency")


def throughput_figure(data: list[Estimate]) -> None:
    rates = {f"{m.layout}/{m.point.method}": tuple(1000 / t for t in m.times) for m in data}
    timing_plot(data, rates, "Throughput (clips per second)", "cuda_throughput")


def horizontal_layout() -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(6.6, 3.28))
    fig.subplots_adjust(left=.208, right=.977, bottom=.17, top=.87)
    ax.set(yticks=range(len(LABELS)), yticklabels=LABELS, ylim=(len(LABELS) - .50, -.50))
    ax.set_xlim(left=0)
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for i in (1, 3):
        ax.axhspan(i - .5, i + .5, color="#F3F6FA", zorder=0)
    return fig, ax


def apple_figure(groups: Trials, apple: dict[str, Mac]) -> None:
    fig, ax = horizontal_layout()
    values: list[float] = []
    for i, key in enumerate(APPLE):
        mac: float = apple[key]["total_ms"]
        ax.plot(mac, i - .21, marker="D", ms=4.8, color=GRAY)
        values.append(mac)
        for layout, color, marker, offset in (("padded", BLUE, "s", 0.), ("packed", GREEN, "o", .21)):
            samples = [t["ms_clip"] for t in groups[8, layout, key]]
            values.extend(samples)
            x = median(samples)
            ax.errorbar(x, i + offset, xerr=[[x - min(samples)], [max(samples) - x]], fmt=marker, color=color,
                        ms=5.2, capsize=2, elinewidth=1.2, capthick=.9, mec="white", mew=.5)
    ax.set(xlabel="Model latency at batch 8 (ms per clip)", xlim=(0, 1.06 * max(values)))
    ax.xaxis.set_major_locator(MaxNLocator(7))
    legend(fig, [sym(GRAY, "D", "Apple M5"), sym(BLUE, "s", "RTX 5070 padded"), sym(GREEN, "o", "RTX 5070 packed")], 3)
    save(fig, "platform_latency")


def speed_figure(data: list[Estimate]) -> None:
    fig, a, b = split_axes()
    a.set_ylabel("Speedup over all tokens (×)")
    for ax, layout, title in ((a, "padded", "A   Padded CUDA"), (b, "packed", "B   Packed CUDA")):
        matched = {m.point.method: m for m in data if m.layout == layout}
        base: Estimate = matched["full"]
        ax.set_title(title)
        ax.set(xlabel="RLT target threshold τ", xticks=range(7), xticklabels=[f"{t:g}" for t in TAUS], xlim=(-.35, 6.4))
        ax.axhline(1, ls="--", lw=1, color=GRAY)
        for method, offset, f in (("splitv", -.07, "SPLIT-V"), ("rlt", .07, "RLT")):
            points = [matched[f"{method}_{t}"] for t in TAUS]
            center = [base.latency / m.latency for m in points]
            lower = [c - min(base.times) / max(m.times) for c, m in zip(center, points, strict=True)]
            upper = [max(base.times) / min(m.times) - c for c, m in zip(center, points, strict=True)]
            ax.errorbar(np.arange(len(TAUS)) + offset, center, yerr=[lower, upper], color=COLORS[f],
                        marker=SHAPES[f], ms=5, lw=1.3, mec="white", mew=.55, elinewidth=1., capsize=2)
    legend(fig, symbols()[:2] + [Line2D([], [], color=GRAY, lw=1., ls="--", label="All-token baseline")], 3)
    save(fig, "cuda_speedup")


def packing_figure(groups: Trials) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.38), sharey=True)
    fig.subplots_adjust(left=.207, right=.974, bottom=.165, top=.79, wspace=.15)
    a.set_title("A   Token workload")
    b.set_title("B   Model latency")
    a.set(yticks=range(len(LABELS)), yticklabels=LABELS, ylim=(4.55, -.55),
          xticks=(0, 400, 800, 1200, 1568), xlim=(0, 1630), xlabel="Tokens processed per clip")
    b.set_xlabel("Time (ms per clip)")
    b.xaxis.set_major_locator(MaxNLocator(5))
    for ax in (a, b):
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
    for i, method in enumerate(APPLE):
        for layout, offset, color in (("padded", -.16, BLUE), ("packed", .16, GREEN)):
            trials = groups[8, layout, method]
            samples = [row["ms_clip"] for row in trials]
            x = median(samples)
            a.barh(i + offset, mean(row["processed"] for row in trials), height=.28, color=color)
            b.barh(i + offset, x, height=.28, color=color, xerr=[[x - min(samples)], [max(samples) - x]],
                   error_kw={"elinewidth": 1, "ecolor": INK, "capsize": 2})
    b.set_xlim(left=0)
    legend(fig, [Patch(color=BLUE, label="Padded CUDA"), Patch(color=GREEN, label="Packed CUDA")], 2)
    save(fig, "cuda_packing")


def memory_figure(groups: Trials) -> None:
    """Group the six conditions at each batch size so equal memory values stay visible."""
    fig, a, b = split_axes()
    a.set_ylabel("Peak memory (GiB)")
    sizes = sorted({bs for bs, _, _ in groups})
    methods = (("full", "All tokens"), ("rlt_0.4", "RLT"), ("mac_knob_0.4", "SPLIT-V"))
    maximum = max(t["peak_reserved"] for group in groups.values() for t in group) / 2**30
    for ax, field, title in ((a, "peak_allocated", "A   Allocated"), (b, "peak_reserved", "B   Reserved")):
        ax.set_title(title)
        ax.set(xticks=range(len(sizes)), xticklabels=[str(bs) for bs in sizes], xlabel="Batch size")
        for i, (key, f) in enumerate(methods):
            for layout, offset, fill, hatch in (("padded", -.062, COLORS[f], ""), ("packed", .062, "white", "////")):
                x = np.arange(len(sizes)) + offset + .28 * (i - 1)
                values = np.array([[t[field] / 2**30 for t in groups[bs, layout, key]] for bs in sizes])
                center = np.median(values, axis=1)
                lo, hi = np.min(values, axis=1), np.max(values, axis=1)
                ax.bar(x, center, width=.115, color=fill, edgecolor=COLORS[f], hatch=hatch, lw=.5)
                if np.any(lo != hi):
                    ax.errorbar(x, center, yerr=[center - lo, hi - center], fmt="none", ecolor=INK,
                                elinewidth=.8, capsize=1.5)
        ax.set(xlim=(-.5, len(sizes) - .5), ylim=(0, maximum * 1.08))
        ax.yaxis.set_major_locator(MaxNLocator(6))
    markers: list[Patch] = [Patch(color=COLORS[f], label=label) for (_, f), label in
                            zip(methods, ("All tokens", "RLT 0.4", "SPLIT-V @0.3698"), strict=True)]
    legend(fig, [*markers, Patch(color=GRAY, label="Padded"),
                 Patch(facecolor="white", edgecolor=GRAY, hatch="////", label="Packed")], 5)
    save(fig, "cuda_memory")


def profile_figure(table: list[Row]) -> None:
    rows = {(r["method"], r["layout"]): r for r in table}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.47), sharey=True, sharex=True)
    fig.subplots_adjust(left=.207, right=.975, bottom=.16, top=.795, wspace=.15)
    a.set(yticks=range(5), yticklabels=LABELS, ylim=(4.55, -.55))
    stages = (("embed", "#48698C", "Embed"), ("selection", "#BC501A", "Select"),
              ("assembly", "#D9AF53", "Assemble"), ("attention_ms", "#007B68", "Profiled attention"),
              ("remaining_ms", "#B9C6D6", "Encoder residual"))
    for ax, layout, title in ((a, "padded", "A   Padded CUDA"), (b, "packed", "B   Packed CUDA")):
        ax.set_title(title)
        ax.set_xlabel("Time (ms per clip)")
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        left = np.zeros(5)
        for k, color, _ in stages:
            values = np.array([float(rows[method, layout][k]) for method in APPLE])
            ax.barh(range(5), values, left=left, height=.56, color=color)
            left = left + values
        ax.xaxis.set_major_locator(MaxNLocator(5))
    legend(fig, [Patch(color=color, label=label) for _, color, label in stages], len(stages))
    save(fig, "cuda_breakdown")


def benchmark(files: Sequence[Path]) -> None:
    groups = load_trials(files)
    apple = original_mac()
    data = measurements(groups)
    write_table(S5 / "timing_summary.csv", summarize_trials(groups, apple))
    write_table(S5 / "layout_agreement.csv", compare_layouts(groups))
    write_table(S5 / "batch8_operating_points.csv", performance_table(data, reference_points()))
    write_table(S5 / "time_pairs.csv", time_matches(data))
    latency_figure(data)
    throughput_figure(data)
    apple_figure(groups, apple)
    speed_figure(data)
    packing_figure(groups)
    memory_figure(groups)


def attention(files: Sequence[Path], profile: Path) -> None:
    table = attention_table(profile, load_trials(files))
    write_table(S5 / "timing_components.csv", table)
    profile_figure(table)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("reproduction", "training", "benchmark", "attention"))
    ap.add_argument("--trials", nargs="+", type=Path, default=[S5 / "trials.jsonl"],
                    help="One or more JSONL files containing disjoint, complete sets of CUDA trials")
    ap.add_argument("--profile", type=Path, default=S5 / "attention.jsonl")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        if args.mode == "reproduction":
            reproduction()
        elif args.mode == "training":
            training()
        elif args.mode == "benchmark":
            benchmark(args.trials)
        else:
            attention(args.trials, args.profile)


if __name__ == "__main__":
    main()
