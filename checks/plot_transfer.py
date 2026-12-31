"""Plot locked transfer results on CPU. Run python -m checks.plot_transfer hmdb or transfer."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from statistics import mean
from typing import NamedTuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .benchmark_analysis import FIG, Row, write_table
from .job import ROOT, digest
from .plot_reference import BLUE, GRAY, GREEN, INK, ORANGE, STYLE, TEXT, legend, save, sym
from .reproduction import TAUS, Curve, Gap
from .series import SEEDS, read

UCF = ROOT / "stage3/final"
HMDB = ROOT / "hmdb51"
SS = ROOT / "stage4"
TOKENS = 1568
MOTION_LEVELS = (("still", "Low"), ("middle", "Middle"), ("moving", "High"))
METHODS = {"full": "All tokens", "rlt": "RLT", "perframe": "Per-frame", "noreuse": "No reuse", "splitv": "SPLIT-V"}
LINES = {"splitv": (BLUE, "o", "-"), "rlt": (ORANGE, "^", "-"),
         "perframe": (GREEN, "s", "--"), "noreuse": (GRAY, "D", ":")}


class Budget(NamedTuple):
    target: float
    splitv_pct: float
    rlt_pct: float
    splitv_tokens: float
    rlt_tokens: float
    gap: Gap


class Motion(NamedTuple):
    group: str
    n: int
    gap: Gap
    change: float
    splitv_tokens: float
    rlt_tokens: float


class Domain(NamedTuple):
    dataset: str
    n: int
    full_pct: float
    points: list[Budget]
    groups: list[Motion]


class Development(NamedTuple):
    method: str
    pilot: float
    full: float
    delta: Gap


def check_mean(gap: Gap, measured: float) -> None:
    values = [gap[key] for key in ("lo", "mean", "hi")]
    if not np.isfinite(values).all() or gap["lo"] > gap["hi"]:
        raise ValueError(f"Invalid paired interval {gap}")
    np.testing.assert_allclose(gap["mean"], measured, atol=1e-9, rtol=0)


def validate(data: Domain, lead: Gap, contrast: Gap, excluded: int) -> None:
    if sum(g.n for g in data.groups) + excluded != data.n:
        raise ValueError(f"Incomplete motion groups in {data.dataset}")
    for point in data.points:
        check_mean(point.gap, point.splitv_pct - point.rlt_pct)
        if not all(0 < t <= TOKENS for t in (point.splitv_tokens, point.rlt_tokens)):
            raise ValueError(f"Invalid token counts in {data.dataset} at {point.target}")
    for group in data.groups:
        np.testing.assert_allclose(group.change, 100 * (group.splitv_tokens / group.rlt_tokens - 1), atol=1e-9)
    check_mean(lead, mean(row.gap["mean"] for row in data.points))
    check_mean(contrast, data.groups[-1].gap["mean"] - data.groups[0].gap["mean"])


def motion(label: str, group: dict) -> Motion:
    paired = group["vs_rlt"]
    return Motion(label, group["n"], paired["gap_pp"], paired["token_change_pct"],
                  paired["splitv_tokens"], paired["control_tokens"])


def ucf101() -> Domain:
    data = read(UCF / "details.json")
    if (not data["primary_verified"] or data["n"] != 3783 or tuple(data["seeds"]) != SEEDS
            or data["inputs_sha256"]["results.json"] != digest(UCF / "results.json")
            or tuple(p["tau"] for p in data["curve"]) != TAUS):
        raise ValueError("Expected the verified final UCF101 comparison")
    points = [Budget(p["tau"], p["splitv"]["top1_pct"]["mean"], p["rlt"]["top1_pct"]["mean"],
                     p["splitv"]["tokens"]["mean"], p["rlt"]["tokens"]["mean"], p["vs_rlt"]["gap_pp"])
              for p in data["curve"]]
    camera = data["camera"]
    groups = [motion(label, camera["groups"][k]) for k, label in MOTION_LEVELS]
    result = Domain("UCF101", data["n"], data["methods"]["full"]["top1_pct"]["mean"], points, groups)
    validate(result, data["vs_rlt"]["gap_pp"], camera["moving_minus_still_pp"], camera["invalid_evaluation_clips"])
    return result


def hmdb51(data: dict) -> Domain:
    if (data["dataset"] != "hmdb51" or data["split_counts"] != [1530] * 3 or data["splits"] != [1, 2, 3]
            or tuple(data["seeds"]) != SEEDS or tuple(p["tau"] for p in data["curve"]) != TAUS
            or data["analysis_lock_sha256"] != digest(HMDB / "analysis_lock.json")):
        raise ValueError("Expected the three locked HMDB51 splits with all seeds")
    points = [Budget(p["tau"], p["splitv"]["top1_pct"]["mean"], p["rlt"]["top1_pct"]["mean"],
                     p["splitv"]["tokens"], p["rlt"]["tokens"], p["vs_rlt_pp"]) for p in data["curve"]]
    camera = data["camera"]
    groups = [motion("Static", camera["groups"]["still"]), motion("Moving", camera["groups"]["moving"])]
    result = Domain("HMDB51", data["n"], data["full"]["top1_pct"]["mean"], points, groups)
    validate(result, data["vs_rlt"]["gap_pp"], camera["moving_minus_still_pp"], 0)
    return result


def hmdb_matrix(data: dict) -> Curve:
    """Verify every split and seed against its own paired seven-point curve before averaging."""
    paired = data["vs_rlt"]
    matrix: Curve = np.array(paired["split_seed_pp"])
    if matrix.shape != (3, 3):
        raise ValueError("HMDB51 requires three seeds per official split")
    differences = [np.array(row["splitv"]["split_seed_pct"]) - np.array(row["rlt"]["split_seed_pct"])
                   for row in data["curve"]]
    np.testing.assert_allclose(matrix, np.mean(differences, axis=0), atol=1e-9)
    np.testing.assert_allclose(matrix.mean(1), paired["by_split_pp"], atol=1e-9)
    for seed in SEEDS:
        check_mean(paired["seed_gaps_pp"][seed], float(matrix[:, seed].mean()))
    check_mean(paired["gap_pp"], float(matrix.mean()))
    rows = np.column_stack((matrix, matrix.mean(1)))
    return np.vstack((rows, rows.mean(0)))


def hmdb_rows(data: dict) -> list[Row]:
    return [{"split": split, "seed": seed, "tau": p["tau"], "control_eligible": p["control_eligible"],
             **{f"{m}_{field}": p[m][f"split_seed_{field}"][i][seed]
                for m in LINES for field in ("pct", "tokens")},
             "gap_pp": p["splitv"]["split_seed_pct"][i][seed] - p["rlt"]["split_seed_pct"][i][seed]}
            for i, split in enumerate(data["splits"]) for seed in SEEDS for p in data["curve"]]


def forest(ax: Axes, labels: Sequence[str]) -> None:
    ax.set(yticks=range(len(labels)), yticklabels=labels, ylim=(len(labels) - .5, -.5))
    ax.axvline(0, lw=.85, color=TEXT, zorder=1)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.margins(x=.085)


def interval(ax: Axes, y: float, gap: Gap, color: str, marker: str) -> None:
    ax.hlines(y, gap["lo"], gap["hi"], color=color, lw=1.45, zorder=2)
    ax.plot(gap["mean"], y, marker=marker, color=color, ms=5.5, mec="white", mew=.55, zorder=3)


def hmdb() -> None:
    data = read(HMDB / "results.json")
    study = hmdb51(data)
    matrix = hmdb_matrix(data)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.32), gridspec_kw={"width_ratios": (1, 1.14)})
    fig.subplots_adjust(left=.103, right=.978, top=.765, bottom=.17, wspace=.38)
    fig.text(.103, .916, "HMDB51   /   SPLIT-V minus RLT", color=TEXT, fontsize=8.5)
    fig.text(.978, .916, "95% paired intervals by video ID", color=TEXT, fontsize=8.5, ha="right")
    a.set_title("A   Top-1 gap by split")
    a.set(xticks=range(4), xticklabels=["Seed 0", "Seed 1", "Seed 2", "Mean"],
          yticks=range(4), yticklabels=["Split 1", "Split 2", "Split 3", "Mean"], xlabel="Difference (points)")
    a.tick_params(length=0)
    a.spines[["bottom", "left"]].set_visible(False)
    shades = mpl.colors.LinearSegmentedColormap.from_list("lead", ["#F4F8FC", "#B6D3F4", BLUE])
    a.imshow(matrix, cmap=shades, vmin=0, vmax=3, aspect="auto")
    for i in range(3):
        a.axvline(i + .5, color="white", lw=2.5 if i == 2 else 1)
        a.axhline(i + .5, color="white", lw=2.5 if i == 2 else 1)
    for (i, j), val in np.ndenumerate(matrix):
        a.text(j, i, f"{val:+.2f}", ha="center", va="center", color="white" if val > 2.45 else INK,
               fontsize=8.4, weight="bold" if i == 3 or j == 3 else "normal")
    b.set_title("B   Top-1 gap by threshold")
    forest(b, [f"τ {p.target:g}" for p in study.points] + ["Mean"])
    b.axhspan(6.5, 7.5, color="#EEF3F9", zorder=0)
    for j, gap in enumerate([p.gap for p in study.points] + [data["vs_rlt"]["gap_pp"]]):
        interval(b, j, gap, BLUE, "o")
    b.set_xlabel("Difference (points)")
    save(fig, "hmdb51_splits")
    write_table(HMDB / "split_seed_points.csv", hmdb_rows(data))


def load_ssv2(folder: str, phase: str, seeds: tuple[int, ...], fraction: float) -> dict:
    data = read(SS / folder / "results.json")
    if (data["phase"] != phase or data["n"] != {"dev": 1740, "final": 24777}[phase]
            or tuple(data["seeds"]) != seeds or data["fraction"] != fraction
            or [p["target"] for p in data["curve"]] != read(SS / "recipe.json")["targets"]):
        raise ValueError(f"SSv2 cohort mismatch at {folder}")
    for p in data["curve"]:
        for method in LINES:
            np.testing.assert_allclose(mean(p[method]["seed_pct"]), p[method]["top1_pct"], atol=1e-9)
            np.testing.assert_allclose(mean(p[method]["seed_tokens"]), p[method]["tokens"], atol=1e-9)
        for control in ("rlt", "perframe", "noreuse"):
            check_mean(p[f"vs_{control}"]["gap_pp"], p["splitv"]["top1_pct"] - p[control]["top1_pct"])
    return data


def ssv2(data: dict) -> Domain:
    if data["passed"] != (data["gap_pp"]["lo"] > 0):
        raise ValueError("SSv2 adoption decision differs from the paired interval")
    points = [Budget(p["target"], p["splitv"]["top1_pct"], p["rlt"]["top1_pct"],
                     p["splitv"]["tokens"], p["rlt"]["tokens"], p["vs_rlt"]["gap_pp"]) for p in data["curve"]]
    camera = data["camera"]
    groups: list[Motion] = []
    for key, label in MOTION_LEVELS:
        g = camera["groups"][key]
        groups.append(Motion(label, g["n"], g["gap_pp"], g["token_change_pct"],
                             g["mean_tokens"]["splitv"], g["mean_tokens"]["rlt"]))
    result = Domain("SSv2", data["n"], data["full"]["top1_pct"], points, groups)
    validate(result, data["gap_pp"], camera["moving_minus_still_pp"], camera["invalid_evaluation_clips"])
    return result


def reduce_pct(tokens: float) -> float:
    return 100 * (1 - tokens / TOKENS)


def baseline(ax: Axes, pct: float) -> None:
    ax.axhline(pct, color=GRAY, lw=.85, dashes=(3, 3), zorder=1)
    ax.plot(0, pct, marker="*", ms=8, color=INK, mec="white", mew=.45)
    ax.grid(axis="y")
    ax.margins(x=.07, y=.14)


def accuracy(ax: Axes, method: str, tokens: list[float], scores: list[float]) -> None:
    color, marker, style = LINES[method]
    ax.plot([reduce_pct(n) for n in tokens], scores, color=color, ls=style, lw=1.3, marker=marker,
            ms=6.7 if method == "rlt" else 4.9, mec="white", mew=.55)


def generalization(studies: Sequence[Domain]) -> Figure:
    """Each paired gap sits at its RLT comparator's achieved reduction, without interpolation."""
    fig, axes = plt.subplots(2, len(studies), figsize=(6.6, 3.78), sharex=True)
    fig.subplots_adjust(left=.095, right=.977, top=.818, bottom=.156, wspace=.31, hspace=.15)
    legend(fig, [sym(BLUE, "o", "SPLIT-V"), sym(ORANGE, "^", "RLT"), sym(INK, "*", "All tokens"),
                 Line2D([], [], color=GREEN, marker="o", ms=4.7, label="SPLIT-V − RLT and 95% CI")], 4)
    axes[0, 0].set_ylabel("Top-1 (%)")
    axes[1, 0].set_ylabel("Gap (points)")
    for i, study in enumerate(studies):
        a, b = axes[:, i]
        a.set_title(f"{chr(65+i)}   {study.dataset}")
        baseline(a, study.full_pct)
        a.yaxis.set_major_locator(MaxNLocator(4))
        ref = [p.rlt_tokens for p in study.points]
        accuracy(a, "rlt", ref, [p.rlt_pct for p in study.points])
        accuracy(a, "splitv", [p.splitv_tokens for p in study.points], [p.splitv_pct for p in study.points])
        b.axhline(0, color=TEXT, lw=.85)
        b.grid(axis="y")
        for p in study.points:
            x = reduce_pct(p.rlt_tokens)
            b.vlines(x, p.gap["lo"], p.gap["hi"], color=GREEN, lw=1.4)
            b.plot(x, p.gap["mean"], marker="o", color=GREEN, ms=5, mec="white", mew=.55)
        b.set_xticks([0, 20, 40, 60, 80])
        b.yaxis.set_major_locator(MaxNLocator(4))
        b.margins(y=.1)
    fig.text(.53, .028, "Token reduction from 1,568 (%)   ·   Gaps shown at RLT reduction", ha="center", color=TEXT)
    return fig


def cameras(studies: Sequence[Domain]) -> Figure:
    """Compare each subgroup's accuracy gap alongside its own unmatched token change."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.64), gridspec_kw={"width_ratios": (1.12, 1)})
    fig.subplots_adjust(left=.272, right=.976, top=.79, bottom=.155, wspace=.23)
    fig.text(.02, .92, "SPLIT-V relative to RLT   /   camera motion", color=TEXT, fontsize=8.5)
    fig.text(.976, .92, "95% paired intervals", ha="right", color=TEXT, fontsize=8.5)
    a.set_title("A   Top-1 difference")
    b.set_title("B   Token change")
    a.set_xlabel("Percentage points")
    b.set_xlabel("Relative change (%)")
    groups = [group for study in studies for group in study.groups]
    forest(a, [f"{g.group}  ({g.n:,})" for g in groups])
    forest(b, [""] * len(groups))
    j = 0
    for i, study in enumerate(studies):
        n = len(study.groups)
        if i % 2:
            for ax in (a, b):
                ax.axhspan(j - .5, j + n - .5, color="#F0F4FA", zorder=0)
        a.text(.02, j + (n - 1) / 2, study.dataset, ha="left", va="center", weight="bold",
               transform=mpl.transforms.blended_transform_factory(fig.transFigure, a.transData), fontsize=8.4)
        j += n
    for j, group in enumerate(groups):
        interval(a, j, group.gap, BLUE, "o")
        b.hlines(j, 0, group.change, color=GREEN, lw=1.65)
        b.plot(group.change, j, marker="s", color=GREEN, ms=5.3, mec="white", mew=.55)
        offset = 5 if group.change >= 0 else -5
        b.annotate(f"{group.change:+.1f}", (group.change, j), xytext=(offset, 0), textcoords="offset points",
                   fontsize=8, color=TEXT, ha="left" if offset > 0 else "right", va="center")
    b.margins(x=.35)
    return fig


def seed0(data: dict, method: str) -> float:
    if method == "full":
        return data["full"]["seed_pct"][0]
    return mean(row[method]["seed_pct"][0] for row in data["curve"])


def development_rows() -> list[Development]:
    pilot = load_ssv2("pilot", "dev", (0,), .2)
    trained = load_ssv2("full_dev", "dev", SEEDS, 1.)
    rows = [Development(label, seed0(pilot, key), seed0(trained, key),
                        trained["full_minus_pilot_seed0"][key]["gap_pp"]) for key, label in METHODS.items()]
    for row in rows:
        check_mean(row.delta, row.full - row.pilot)
    return rows


def development(rows: Sequence[Development]) -> Figure:
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.32))
    fig.subplots_adjust(left=.121, right=.976, top=.77, bottom=.17, wspace=.21)
    legend(fig, [sym(GRAY, "D", "20% pilot"), sym(BLUE, "o", "Full training"),
                 Line2D([], [], lw=1.4, color=GREEN, marker="o", ms=4.8, label="Paired difference and 95% CI")], 3)
    a.set_title("A   Development, seed 0")
    a.set(yticks=range(len(rows)), yticklabels=[r.method for r in rows],
          ylim=(len(rows) - .5, -.5), xlabel="Top-1 accuracy (%)")
    a.grid(axis="x")
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)
    a.xaxis.set_major_locator(MaxNLocator(5))
    a.margins(x=.1)
    b.set_title("B   Full minus pilot")
    b.set_xlabel("Top-1 difference (points)")
    forest(b, [""] * len(rows))
    for j, row in enumerate(rows):
        a.plot([row.pilot, row.full], [j - .1, j + .1], color="#A9B9CA", lw=1.2)
        a.plot(row.pilot, j - .1, "D", color=GRAY, ms=5, mec="white", mew=.5)
        a.plot(row.full, j + .1, "o", color=BLUE, ms=5.8, mec="white", mew=.5)
        interval(b, j, row.delta, GREEN, "o")
    return fig


def validation(data: dict) -> Figure:
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.51), gridspec_kw={"width_ratios": (1.15, 1)})
    fig.subplots_adjust(left=.092, right=.976, top=.785, bottom=.18, wspace=.36)
    legend(fig, [sym(c, m, METHODS[key]) for key, (c, m, _) in LINES.items()] + [sym(INK, "*", "All tokens")], 5)
    a.set_title("A   SSv2 validation")
    a.set(xlabel="Achieved token reduction (%)", ylabel="Top-1 accuracy (%)")
    baseline(a, data["full"]["top1_pct"])
    points = data["curve"]
    for key in reversed(LINES):
        accuracy(a, key, [p[key]["tokens"] for p in points], [p[key]["top1_pct"] for p in points])
    b.set_title("B   Gap by retention target")
    b.set_xlabel("SPLIT-V − control (points)")
    forest(b, [f"{p['target']:.0%}" for p in points] + ["Mean"])
    b.axhspan(3.5, 4.5, color="#EEF3F9", zorder=0)
    for method, offset in (("rlt", -.25), ("perframe", 0.), ("noreuse", .25)):
        estimates = [p[f"vs_{method}"]["gap_pp"] for p in points]
        pooled = data["gap_pp"] if method == "rlt" else data[f"vs_{method}"]["gap_pp"]
        check_mean(pooled, mean(p["mean"] for p in estimates))
        color, mark, _ = LINES[method]
        for i, gap in enumerate([*estimates, pooled]):
            interval(b, i + offset, gap, color, mark)
    return fig


def transfer() -> None:
    final = load_ssv2("full", "final", SEEDS, 1.)
    studies = [ucf101(), ssv2(final), hmdb51(read(HMDB / "results.json"))]
    dev = development_rows()
    save(generalization(studies), "transfer_generalization")
    save(cameras(studies), "transfer_camera")
    save(development(dev), "ssv2_development")
    save(validation(final), "ssv2_validation")
    write_table(SS / "transfer_points.csv", [
        {"dataset": d.dataset, "n": d.n, "full_pct": d.full_pct,
         "rlt_tau": p.target if d.dataset != "SSv2" else None,
         "target_fraction": p.target if d.dataset == "SSv2" else None,
         "splitv_pct": p.splitv_pct, "rlt_pct": p.rlt_pct, "splitv_tokens": p.splitv_tokens,
         "rlt_tokens": p.rlt_tokens, "splitv_reduction_pct": reduce_pct(p.splitv_tokens),
         "rlt_reduction_pct": reduce_pct(p.rlt_tokens), "gap_pp": p.gap["mean"],
         "lo_pp": p.gap["lo"], "hi_pp": p.gap["hi"]} for d in studies for p in d.points])
    write_table(SS / "transfer_camera.csv", [
        {"dataset": d.dataset, "group": g.group, "n": g.n, "gap_pp": g.gap["mean"], "lo_pp": g.gap["lo"],
         "hi_pp": g.gap["hi"], "token_change_pct": g.change, "splitv_tokens": g.splitv_tokens,
         "rlt_tokens": g.rlt_tokens} for d in studies for g in d.groups])
    write_table(SS / "development_seed0.csv", [
        {"method": r.method, "pilot_pct": r.pilot, "full_pct": r.full, "gap_pp": r.delta["mean"],
         "lo_pp": r.delta["lo"], "hi_pp": r.delta["hi"]} for r in dev])


def main() -> None:
    tasks = {"hmdb": hmdb, "transfer": transfer}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=tasks)
    args = parser.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        tasks[args.study]()


if __name__ == "__main__":
    main()
