"""Compact paper figure for the locked UCF101 comparison. Run after the CPU audit."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

OUT = Path("../optimized_features")
INK = "#16293B"
GREY = "#546A79"
BLUE = "#2959A7"
TEAL = "#00796D"
RED = "#B24737"
PALE = "#DFE6EA"
FAMILIES = ("rlt", "parallel", "optimized")
LABELS = ("RLT", "Current parallel", "Optimized parallel")
COLORS = (BLUE, "#8C9EAB", TEAL)
Row = dict[str, str]


def read(name: str) -> list[Row]:
    with (OUT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def style(ax: Axes, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", pad=28, fontweight="bold", fontsize=13)
    ax.text(0., 1.045, subtitle, va="bottom", transform=ax.transAxes, color=GREY, fontsize=10)
    ax.grid(axis="x", color=PALE)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=7, labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)


def bars(ax: Axes, rows: list[Row], field: str, repeat: str, n: int, labels: tuple[str, ...],
         colors: tuple[str, ...]) -> None:
    values = np.asarray([float(row[field]) for row in rows])
    times = np.asarray([[float(row[repeat.format(i)]) for i in range(n)] for row in rows])
    high = float(max(values.max(), times.max()))
    for i, (x, samples, color) in enumerate(zip(values, times, colors, strict=True)):
        ax.barh(i, x, height=.48, color=color, alpha=.94)
        ax.plot([min(samples), max(samples)], [i, i], color=INK, lw=1.25)
        ax.scatter(samples, np.full(n, i), color="white", edgecolors=INK, lw=.9, s=25, zorder=4)
        ax.text(max(x, max(samples)) + .038 * high, i, f"{x:.3f}", va="center", fontsize=10, weight="bold")
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - .48, -.52)
    ax.set_xlim(0, high * 1.22)
    ax.set_xlabel("Milliseconds per clip", color=GREY, fontsize=10)


def main() -> None:
    mpl.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": GREY, "ytick.color": INK})
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.6))
    fig.subplots_adjust(left=.15, right=.96, top=.79, bottom=.126, wspace=.46, hspace=.66)
    fig.text(.045, .945, "SPLIT-V   /   RTX 5070     •     UCF101   /   SPLIT 1", fontsize=11, color=TEAL, weight="bold")
    fig.text(.045, .9, "Faster feature extraction preserved all 79,443 predictions", fontsize=23, weight="bold")
    fig.text(.045, .867, "Current and optimized parallel SPLIT-V   ·   Three trained seeds   ·   Packed CUDA inference   ·   Five repeats at the main target",
             fontsize=12, color=GREY)
    totals = [r for r in read("direct") if r["bs"] == "8"]
    selectors = [r for r in read("timing") if r["bs"] == "8" and r["tau"] == "0.4"]
    for group in (totals, selectors):
        if tuple(r["family"] for r in group) != FAMILIES:
            raise ValueError("Unexpected method ordering")
    ax = axes[0, 0]
    style(ax, "A   Whole model", "Batch 8, τ = 0.4   ·   Embedding through top-1")
    bars(ax, totals, "direct_ms", "repeat_{}_ms", 5, LABELS, COLORS)
    ax = axes[0, 1]
    style(ax, "B   Selector", "Batch 8, τ = 0.4   ·   Features through token mask")
    bars(ax, selectors, "selection_ms", "selection_ms_r{}", 5, LABELS, COLORS)
    ax = axes[1, 0]
    style(ax, "C   Whole-model time saved vs RLT", "Positive values favor optimized SPLIT-V")
    rows = [r for r in read("outer_comparisons") if r["baseline"] == "rlt"]
    targets = [r["tau"] for r in rows if r["bs"] == "1"]
    gains = np.array([float(r["saved_pct"]) for r in rows]).reshape(3, 7).T
    ax.grid(False)
    for j in range(3):
        for i in range(7):
            gain = gains[i, j]
            tint = "#DDF4EC" if gain > 0 else "#F8E9E4"
            ax.add_patch(mpl.patches.Rectangle((j - .492, i - .466), .984, .932, fc=tint, ec="none"))
            ax.text(j, i, f"{gain:+.2f}%", ha="center", va="center", color=TEAL if gain > 0 else RED, weight="bold")
    ax.set_xlim(-.5, 2.5)
    ax.set_ylim(6.5, -.5)
    ax.set_yticks(range(7), ["τ = " + t for t in targets])
    ax.set_xticks(range(3), ["Batch 1", "Batch 8", "Batch 32"])
    ax = axes[1, 1]
    style(ax, "D   Optimized top-1 minus RLT", "3,783 test clips  ·  95% paired source-group intervals")
    gaps = [r for r in read("accuracy_comparisons") if r["baseline"] == "rlt" and r["tau"] != "pooled"]
    ax.axvline(0, color=INK, lw=1)
    for i, row in enumerate(gaps):
        lo, x, hi = (float(row[f]) for f in ("group_lo_pp", "gap_pp", "group_hi_pp"))
        color = TEAL if x >= 0 else RED
        ax.plot([lo, hi], [i, i], lw=2, color=color)
        ax.scatter([x], [i], color=color, s=33, zorder=3)
        ax.text(2.57, i, f"{x:+.2f}", va="center", color=color, fontsize=10, weight="bold")
    ax.set_yticks(range(len(gaps)), ["τ = " + r["tau"] for r in gaps])
    ax.set_ylim(len(gaps) - .5, -.5)
    ax.set_xlim(-.85, 3.13)
    ax.set_xticks([-.5, 0, .5, 1., 1.5, 2., 2.5])
    ax.set_xlabel("Top-1 difference in percentage points", color=GREY, fontsize=10)
    fig.text(.045, .049, "Bars show the mean of per-seed medians. White dots show the seed mean in each repeat. "
             "Timing uses the same 448 test clips in A and B.", fontsize=10, color=GREY)
    fig.text(.045, .026, "Model times exclude decoding, transfers and normalization. Shared desktop activity varied. "
             "Small differences can reflect measurement noise.", fontsize=10, color=GREY)
    fig.savefig(OUT / "comparison.png", dpi=140)
    fig.savefig(OUT / "comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
