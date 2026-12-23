"""Paper figures for SPLIT-V on UCF101, built only from saved evaluation outputs and training logs.

    python figures/make_figures.py                       # reads runs/phase2_ucf101/eval_phase4_seeds.* and
                                                         # eval_phase4_perframe.* (SPLIT-V at per-frame budgets)
    python figures/make_figures.py --tag phase4_rl --perframe-tag none   # any eval tag with the same setting names

Writes PDF (vector, fonts embedded, for LaTeX) and PNG (preview) per figure into figures/. Each policy below
is a list of training seeds; seeds are averaged per clip before any paired bootstrap, and missing seeds are
skipped, so the script also runs on single-seed evaluations.

Colours are the dataviz reference palette in its fixed order (validated: CVD-adjacent dE >= 12.6 on white);
orange and aqua sit below 3:1 on white, so every series is also named in text next to its line.
"""
import argparse
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "phase2_ucf101"
HERE = Path(__file__).resolve().parent
# FIG_LAYOUT=neurips redraws every figure for the single-column NeurIPS page (5.5 in text, 2.6 in half width)
# into paper/figures/; the default is the CVPR column and page widths, into figures/.
NEURIPS = os.environ.get("FIG_LAYOUT") == "neurips"
OUT = ROOT / "paper" / "figures" if NEURIPS else HERE
N_FULL = 1568
FULL_GFLOPS = 114.80

# --- style ------------------------------------------------------------------------------------------------
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3: SPLIT-V, RLT, per-frame SPLIT
YELLOW, MAGENTA = "#f2a600", "#ee7fac"  # slots 4-5: the two training ablations (with blue: validated, dE >= 17)
GRAY = "#9c9c9c"  # de-emphasised reference series
RAMP = {"reuse": "#84b9f3", "coarse": "#257de0", "split": "#0f4a96"}  # ordinal: 0, 1, 4 tokens per region
COL1, COL2 = (2.6, 5.5) if NEURIPS else (3.25, 6.875)  # half/column and page widths, inches

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.axisbelow": True,
    "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "figure.dpi": 150, "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlepad": 6,
})

MAIN = ["splitv_rho0.4_kl", "splitv_rho0.4_kl_s1", "splitv_rho0.4_kl_s2"]
SCRATCH = ["splitv_rho0.4_kl_scratch", "splitv_rho0.4_kl_scratch_s1", "splitv_rho0.4_kl_scratch_s2"]
WSONLY = ["splitv_rho0.4_kl_wsonly", "splitv_rho0.4_kl_wsonly_s1", "splitv_rho0.4_kl_wsonly_s2"]
CE_SCRATCH = ["splitv_rho0.4_ce_scratch"]
PERFRAME = "vpolicy_rho0.4_f1"
HEURISTIC = "rlt_cosine_tau0.2"


def paired_bootstrap(a, b, n_boot=2000, seed=0):  # same as splitv.evaluate.paired_bootstrap
    d = a - b
    boots = d[np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


class Eval:
    def __init__(self, tag):
        self.meta = json.loads((RUNS / f"eval_{tag}.json").read_text())
        self.S = self.meta["settings"]
        z = np.load(RUNS / f"eval_{tag}_per_clip.npz")
        self.z = {k: z[k] for k in z.files}

    def has(self, name):
        return name in self.S

    def correct(self, name):
        return self.z[f"{name}__correct"].astype(float)

    def seeds(self, names):
        return [n for n in names if any(k.startswith(f"{n}@r") for k in self.S)]

    def budgets(self, name):
        return sorted(float(k.split("@r")[1]) for k in self.S if k.startswith(f"{name}@r"))

    def family(self, prefix, key):
        """Settings `<prefix><key><x>` sorted by mean tokens, e.g. family('rlt', '@tau')."""
        names = [k for k in self.S if k.startswith(prefix + key) and re.fullmatch(r"[0-9.]+", k[len(prefix + key):])]
        return sorted(names, key=lambda k: self.S[k]["tokens_mean"])

    def seed_curve(self, names, budgets=None):
        """Per budget: tokens/GFLOPs/acc averaged over seeds, the seed min/max, and per-clip correctness averaged
        over seeds."""
        names = self.seeds(names)
        budgets = budgets or self.budgets(names[0])
        rows = []
        for f in budgets:
            s = [self.S[f"{n}@r{f}"] for n in names]
            rows.append({
                "f": f, "tokens": np.mean([x["tokens_mean"] for x in s]), "gflops": np.mean([x["gflops"] for x in s]),
                "acc": 100 * np.mean([x["acc"] for x in s]), "acc_min": 100 * min(x["acc"] for x in s),
                "acc_max": 100 * max(x["acc"] for x in s), "seed_acc": [100 * x["acc"] for x in s],
                "correct": np.mean([self.correct(f"{n}@r{f}") for n in names], 0),
                "actions": {a: np.mean([x["actions"][k] for x in s])
                            for a, k in (("reuse", "drop"), ("coarse", "coarse"), ("split", "split"))},
                "names": [f"{n}@r{f}" for n in names]})
        return rows

    def nearest(self, rows, name):
        t = self.S[name]["tokens_mean"]
        return min(rows, key=lambda r: abs(r["tokens"] - t))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {OUT.relative_to(ROOT)}/{name}.pdf / .png")


def end_label(ax, x, y, text, color, dx=4, dy=0, ha="left", va="center"):
    """Direct label in text ink, keyed by a short line in the series colour."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=7, color=INK)


# --- Figure 1: accuracy vs tokens and vs GFLOPs ---------------------------------------------------------------
def fig_tradeoff(E):
    main = E.seed_curve(MAIN)
    rlt = E.family("rlt", "@tau")
    pf = E.family(PERFRAME, "@k")
    ent = E.family("entropy_split", "@k")
    full = 100 * E.S["uniform_fine"]["acc"]
    coarse = 100 * E.S["uniform_coarse"]["acc"] if E.has("uniform_coarse") else None
    n_seeds = len(E.seeds(MAIN))

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.45), sharey=True, gridspec_kw={"wspace": 0.06})
    lows = []
    xlabs = ((f"Tokens per clip (all = {N_FULL})", f"GFLOPs per clip, policy incl. (all = {FULL_GFLOPS:.1f})")
             if NEURIPS else (f"Tokens per clip (all tokens = {N_FULL})",
                              f"GFLOPs per clip, policy included (all tokens = {FULL_GFLOPS:.1f})"))
    for ax, key, xlab in ((axes[0], "tokens", xlabs[0]), (axes[1], "gflops", xlabs[1])):
        def xs(names):
            return [E.S[n]["tokens_mean" if key == "tokens" else "gflops"] for n in names]

        def acc(names):
            return [100 * E.S[n]["acc"] for n in names]

        ax.plot(xs(ent), acc(ent), color=GRAY, lw=1.0, marker="o", ms=3, mfc="white", mew=1.0, zorder=2)
        ax.plot(xs(pf), acc(pf), color=AQUA, marker="s", ms=4, mec="white", mew=0.8, zorder=3)
        ax.plot(xs(rlt), acc(rlt), color=ORANGE, marker="^", ms=4.5, mec="white", mew=0.8, zorder=4)
        mx = [r[key] for r in main]
        if n_seeds > 1:
            ax.fill_between(mx, [r["acc_min"] for r in main], [r["acc_max"] for r in main], color=BLUE, alpha=0.12,
                            lw=0, zorder=4)
        ax.plot(mx, [r["acc"] for r in main], color=BLUE, lw=2.0, marker="o", ms=4.5, mec="white", mew=0.8, zorder=5)
        ax.axhline(full, color=INK2, lw=1.0, ls=(0, (6, 4)), zorder=1)
        ax.set_xlabel(xlab)
        lo_x = min(mx + xs(rlt) + xs(pf))
        hi_x = max(mx + xs(rlt) + xs(pf))
        ax.set_xlim(lo_x - 0.05 * (hi_x - lo_x), hi_x + 0.04 * (hi_x - lo_x))
        ax.text(ax.get_xlim()[0] + 0.02 * (hi_x - lo_x), full + 0.05, f"all {N_FULL} tokens: {full:.2f}",
                ha="left", va="bottom", fontsize=6.5, color=INK2)
        lows += acc(rlt) + acc(pf) + acc(ent) + [r["acc_min"] for r in main]
    axes[0].set_ylabel("UCF101 top-1 accuracy (%)")
    axes[0].set_ylim(np.floor((min(lows) - 0.15) * 2) / 2, full + 0.4)
    seeds_txt = f"mean of {n_seeds} seeds, shaded: seed range" if n_seeds > 1 else "1 seed"
    handles = [Line2D([], [], color=BLUE, lw=2.0, marker="o", ms=4.5, mec="white", label=f"SPLIT-V (ours; {seeds_txt})"),
               Line2D([], [], color=ORANGE, marker="^", ms=4.5, mec="white", label="RLT (drops repeated tubelets)"),
               Line2D([], [], color=AQUA, marker="s", ms=4, mec="white", label="per-frame SPLIT (no reuse, no memory)"),
               Line2D([], [], color=GRAY, lw=1.0, marker="o", ms=3, mfc="white", label="entropy split (APT-style)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.89), ncol=2, handlelength=2.2,
               columnspacing=2.0)
    save(fig, "fig1_tradeoff")


# --- Figure 2: paired gap to RLT and to per-frame SPLIT at matched budgets --------------------------------------
def gap_rows(E, names, base_names, rule):
    """For each baseline point: SPLIT-V's budget per `rule`, the seed-averaged paired gap and its 95% CI, and
    each seed's own gap."""
    curve = E.seed_curve(names)
    out = []
    for b in base_names:
        tb = E.S[b]["tokens_mean"]
        if rule == "nearest":
            r = E.nearest(curve, b)
        else:  # baseline keeps at least as many tokens: the largest SPLIT-V budget not above it
            cands = [r for r in curve if r["tokens"] <= tb]
            if not cands:
                continue
            r = max(cands, key=lambda r: r["tokens"])
        cb = E.correct(b)
        m, lo, hi = paired_bootstrap(r["correct"], cb)
        seeds = [100 * (E.correct(n) - cb).mean() for n in r["names"]]
        out.append({"base": b, "tokens_base": tb, "tokens": r["tokens"], "gap": 100 * m, "lo": 100 * lo,
                    "hi": 100 * hi, "seeds": seeds})
    return out


def perframe_rows(E, E2, names):
    """SPLIT-V vs per-frame SPLIT: from the evaluation calibrated to per-frame SPLIT's budgets (nearest budget)
    when there is one, else from the RLT-matched one with SPLIT-V at no more tokens."""
    if E2 is not None and E2.seeds(names):
        return gap_rows(E2, names, E2.family(PERFRAME, "@k"), "nearest"), "matched token budgets"
    return gap_rows(E, names, E.family(PERFRAME, "@k"), "at_most"), "at no more tokens"


def fig_gaps(E, E2):
    rlt = gap_rows(E, MAIN, E.family("rlt", "@tau"), "nearest")
    pf, how = perframe_rows(E, E2, MAIN)
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.2), sharey=True, gridspec_kw={"wspace": 0.08})
    titles = (("SPLIT-V − RLT", "SPLIT-V − per-frame SPLIT") if NEURIPS else  # caption says "matched budgets"
              ("SPLIT-V − RLT, matched token budgets", f"SPLIT-V − per-frame SPLIT, {how}"))
    for ax, rows, color, title in ((axes[0], rlt, ORANGE, titles[0]), (axes[1], pf, AQUA, titles[1])):
        x = np.array([100 * r["tokens_base"] / N_FULL for r in rows])
        ax.axhline(0, color=INK2, lw=1.0, zorder=1)
        for xi, r in zip(x, rows):
            sig = r["lo"] > 0 or r["hi"] < 0
            ax.plot([xi, xi], [r["lo"], r["hi"]], color=BLUE, lw=1.5, zorder=3)
            ax.plot(xi, r["gap"], "o", ms=5.5, color=BLUE if sig else "white", mec=BLUE, mew=1.5, zorder=5)
            if len(r["seeds"]) > 1:
                ax.plot([xi + 1.1] * len(r["seeds"]), r["seeds"], "_", ms=5, color=GRAY, mew=1.0, zorder=4)
        ax.set_title(title, color=INK, pad=4)
        ax.set_xlabel("Baseline budget (% of 1568 tokens)")
        ax.set_xlim(min(x) - 4, max(x) + 5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Accuracy gap (points)")
    handles = [Line2D([], [], color=BLUE, marker="o", ms=5.5, lw=1.5, label="gap, seed mean, 95% CI over clips"),
               Line2D([], [], color=BLUE, marker="o", ms=5.5, mfc="white", mew=1.5, lw=1.5, label="CI includes 0"),
               Line2D([], [], color=GRAY, marker="_", ms=5, lw=0, mew=1.0, label="single seed")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.93), ncol=3, columnspacing=2.0)
    save(fig, "fig2_paired_gaps")
    return rlt, pf


# --- Figure 3: ablations as a forest plot of curve-level gaps ------------------------------------------------
def pairs_with(E, curve, base_names, rule):
    """(SPLIT-V row, baseline name) per baseline point: nearest budget, or the largest SPLIT-V budget that uses
    no more tokens than the baseline."""
    out = []
    for b in base_names:
        tb = E.S[b]["tokens_mean"]
        if rule == "nearest":
            out.append((E.nearest(curve, b), b))
        else:
            cands = [r for r in curve if r["tokens"] <= tb]
            if cands:
                out.append((max(cands, key=lambda r: r["tokens"]), b))
    return out


def pooled(E, names, other):
    """Curve-level paired gap of SPLIT-V seeds `names`: per clip, correctness averaged over seeds and budgets,
    minus the same for `other` = (kind, arg): ("family", (base_names, rule)), ("seeds", names2) at the same
    budgets, ("heuristic", prefix) at the same calibrated budgets, or ("shuffled", None)."""
    if not E.seeds(names):
        return None
    curve = E.seed_curve(names)
    kind, arg = other
    if kind == "family":
        pr = pairs_with(E, curve, *arg)
        A, B = [r["correct"] for r, _ in pr], [E.correct(b) for _, b in pr]
    elif kind == "seeds":
        if not E.seeds(arg):
            return None
        A, B = [r["correct"] for r in curve], [r["correct"] for r in E.seed_curve(arg, [r["f"] for r in curve])]
    elif kind == "heuristic":
        pr = [(r, f"{arg}@r{r['f']}") for r in curve if E.has(f"{arg}@r{r['f']}")]
        A, B = [r["correct"] for r, _ in pr], [E.correct(b) for _, b in pr]
    else:  # same actions shuffled over each clip's cells, for the seeds that have that control
        seeds = [n for n in E.seeds(names) if E.has(f"{n}_shuffled@r{E.budgets(n)[0]}")]
        if not seeds:
            return None
        curve = E.seed_curve(seeds)
        A = [r["correct"] for r in curve]
        B = [np.mean([E.correct(f"{n}_shuffled@r{r['f']}") for n in seeds], 0) for r in curve]
        names = seeds
    if len(A) == 0:
        return None
    m, lo, hi = paired_bootstrap(np.mean(A, 0), np.mean(B, 0))
    return 100 * m, 100 * lo, 100 * hi, len(A), len(E.seeds(names))


def fig_forest(E, E2):
    rlt = E.family("rlt", "@tau")
    if E2 is not None and E2.seeds(MAIN):
        Epf, pf_spec, pf_lab = E2, (E2.family(PERFRAME, "@k"), "nearest"), "vs per-frame SPLIT"
    else:
        Epf, pf_spec, pf_lab = E, (E.family(PERFRAME, "@k"), "at_most"), "vs per-frame SPLIT (at no more tokens)"
    spec = [("SPLIT-V vs baselines", "vs RLT", E, MAIN, ("family", (rlt, "nearest"))),
            ("SPLIT-V vs baselines", pf_lab, Epf, MAIN, ("family", pf_spec)),
            ("What learning adds", "vs warm-start only (no PPO)", E, MAIN, ("seeds", WSONLY)),
            ("What learning adds", "vs same actions at random places", E, MAIN, ("shuffled", None)),
            ("RL alone (no warm-start)", "vs RLT", E, SCRATCH, ("family", (rlt, "nearest"))),
            ("RL alone (no warm-start)", pf_lab, Epf, SCRATCH, ("family", pf_spec)),
            ("Imitation alone (no RL)", "vs RLT", E, WSONLY, ("family", (rlt, "nearest"))),
            ("Reward (RL alone)", "distillation vs label reward", E, SCRATCH, ("seeds", CE_SCRATCH))]
    rows = [(g, lab, *res) for g, lab, Ex, names, other in spec if (res := pooled(Ex, names, other))]
    if len(E.seeds(CE_SCRATCH)) == 1:  # one label-reward run against the three distillation seeds
        rows = [r if not r[0].startswith("Reward") else (r[0], r[1] + " (label: 1 seed)", *r[2:]) for r in rows]
    rows = [r if r[-1] != 1 or len(E.seeds(MAIN)) == 1 else (r[0], r[1] + " (1 seed)", *r[2:]) for r in rows]

    n_groups = len({r[0] for r in rows})
    h = 0.2 * (len(rows) + n_groups) + 0.55
    fig = plt.figure(figsize=(COL2, h))
    ax = fig.add_axes([0.34, 0.45 / h, 0.42, 1 - 0.55 / h])
    ax.text(1.03, 1.0, "gap [95% CI]", transform=ax.transAxes, fontsize=6.5, color=INK2, va="bottom")
    y, ticks, labels, prev = 0, [], [], None
    for group, label, m, lo, hi, nb, ns in rows:
        if group != prev:
            y -= 0.55 if prev else 0
            ax.text(-0.75, y, group, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7,
                    fontweight="bold", color=INK)
            y -= 1
            prev = group
        sig = lo > 0 or hi < 0
        ax.plot([lo, hi], [y, y], color=BLUE, lw=1.5, zorder=3)
        ax.plot(m, y, "o", ms=5.5, color=BLUE if sig else "white", mec=BLUE, mew=1.5, zorder=4)
        ax.text(1.03, y, f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]", transform=ax.get_yaxis_transform(), va="center",
                fontsize=6.5, color=INK)
        ticks.append(y), labels.append(label)
        ax.text(-0.72, y, label, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7, color=INK)
        y -= 1
    ax.axvline(0, color=INK2, lw=1.0, zorder=1)
    ax.set_yticks(ticks, [""] * len(ticks))
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y + 0.4, 0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Accuracy gap, averaged over budgets (points, 95% CI)")
    ax.spines["left"].set_visible(False)
    save(fig, "fig3_ablations")
    return rows


# --- Figure 4: what the policy spends tokens on ------------------------------------------------------------
def fig_actions(E):
    main = E.seed_curve(MAIN)
    rlt = E.family("rlt", "@tau")
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.1), sharey=True, gridspec_kw={"wspace": 0.08})
    w = 0.62
    for ax, title, cols in ((axes[0], "SPLIT-V", [(100 * r["tokens"] / N_FULL, r["actions"]) for r in main]),
                            (axes[1], "RLT", [(100 * E.S[n]["token_frac"],
                                               {"reuse": E.S[n]["actions"]["drop"], "coarse": 0.0,
                                                "split": E.S[n]["actions"]["split"]}) for n in rlt])):
        cols = sorted(cols)
        for i, (_, a) in enumerate(cols):
            bottom = 0.0
            for k in ("reuse", "coarse", "split"):
                h = 100 * a[k]
                if h > 0.05:
                    ax.bar(i, h - 0.6 if bottom + h < 99.9 else h, w, bottom=bottom, color=RAMP[k], lw=0)
                    if h >= 9:
                        ax.text(i, bottom + h / 2, f"{h:.0f}", ha="center", va="center", fontsize=6,
                                color="#ffffff" if k != "reuse" else INK)
                bottom += h
        ax.set_xticks(range(len(cols)), [f"{p:.0f}%" for p, _ in cols])
        ax.set_title(title, color=INK)
        ax.set_xlabel("Tokens used (% of 1568)")
        ax.grid(False)
        ax.set_ylim(0, 100)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Share of region-slots (%)")
    handles = [Patch(color=RAMP["reuse"], label="reuse / drop (0 tokens)"),
               Patch(color=RAMP["coarse"], label="coarse (1 token)"),
               Patch(color=RAMP["split"], label="split (4 fine tokens)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), handlelength=1.2)
    save(fig, "fig4_actions")


# --- Figure 5: where the gain comes from: each training variant's gap to RLT per budget ----------------------
def heuristic_gap_rows(E, prefix, base_names, max_off=0.1):
    """The warm-start heuristic vs each RLT point at the heuristic's nearest token count (deterministic, 1 run),
    where that count is within max_off of RLT's."""
    hs = [k for k in E.S if k.startswith(f"{prefix}@r")]
    out = []
    for b in base_names:
        h = min(hs, key=lambda k: abs(E.S[k]["tokens_mean"] - E.S[b]["tokens_mean"]))
        if abs(E.S[h]["tokens_mean"] / E.S[b]["tokens_mean"] - 1) > max_off:
            continue  # it reuses every RLT-static region, so it cannot reach the highest budgets
        out.append({"tokens_base": E.S[b]["tokens_mean"], "tokens": E.S[h]["tokens_mean"],
                    "gap": 100 * (E.correct(h) - E.correct(b)).mean()})
    return out


def fig_variants(E):
    rlt = E.family("rlt", "@tau")
    series = [(MAIN, BLUE, "o", 2.0, "SPLIT-V: warm-start + PPO"),
              (SCRATCH, YELLOW, "D", 1.5, "RL only (no warm-start)"),
              (WSONLY, MAGENTA, "s", 1.5, "warm-start only (no PPO)")]
    fig, ax = plt.subplots(figsize=(COL1, 2.35))
    ax.axhline(0, color=INK2, lw=1.0, zorder=1)
    handles = []
    if any(k.startswith(f"{HEURISTIC}@r") for k in E.S):
        h = heuristic_gap_rows(E, HEURISTIC, rlt)
        ax.plot([100 * r["tokens_base"] / N_FULL for r in h], [r["gap"] for r in h], color=GRAY, lw=1.0,
                ls=(0, (3, 2)), marker="o", ms=3, mfc="white", mew=1.0, zorder=2)
        handles.append(Line2D([], [], color=GRAY, lw=1.0, ls=(0, (3, 2)), marker="o", ms=3, mfc="white",
                              label="warm-start heuristic (no learning)"))
    for names, c, mk, lw, lab in reversed(series):
        if not E.seeds(names):
            continue
        rows = gap_rows(E, names, rlt, "nearest")
        n = len(E.seeds(names))
        ax.plot([100 * r["tokens_base"] / N_FULL for r in rows], [r["gap"] for r in rows], color=c, lw=lw, marker=mk,
                ms=4 if mk != "D" else 3.5, mec="white", mew=0.7, zorder=5 if names is MAIN else 4)
        handles.insert(0, Line2D([], [], color=c, lw=lw, marker=mk, ms=4, mec="white",
                                 label=f"{lab}{'' if n > 1 else ', 1 seed'}"))
    ax.set_xlabel("RLT budget (% of 1568 tokens)")
    ax.set_ylabel("Accuracy − RLT (points)")
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.grid(axis="x", visible=False)
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.42, 1.01), ncol=2, fontsize=6.5,
              handlelength=2.0, columnspacing=1.2, borderaxespad=0)
    save(fig, "fig5_variants")


def write_numbers(E, E2, gaps_rlt, gaps_pf, forest):
    """The numbers behind the figures, for captions and the text."""
    lines = [f"# Numbers behind the figures (eval tag {E.tag}, {E.meta['n_clips']} test clips)", ""]
    lines += [f"seeds: main {E.seeds(MAIN)}, RL only {E.seeds(SCRATCH)}, warm-start only {E.seeds(WSONLY)}", ""]
    lines += ["## SPLIT-V curve (seed mean)", "", "| budget | tokens | GFLOPs | acc | min-max over seeds |",
              "| --- | --- | --- | --- | --- |"]
    for r in E.seed_curve(MAIN):
        lines.append(f"| {r['f']} | {r['tokens']:.0f} | {r['gflops']:.1f} | {r['acc']:.2f} | "
                     f"{r['acc_min']:.2f}-{r['acc_max']:.2f} |")
    pf_src = (f"eval tag {E2.tag}: SPLIT-V calibrated to per-frame SPLIT's budgets on training clips"
              if E2 is not None else f"eval tag {E.tag}: SPLIT-V at no more tokens")
    if E2 is not None:
        lines += ["", f"## SPLIT-V curve at per-frame SPLIT's budgets (seed mean, eval tag {E2.tag})", "",
                  "| budget | tokens | GFLOPs | acc | min-max over seeds |", "| --- | --- | --- | --- | --- |"]
        for r in E2.seed_curve(MAIN):
            lines.append(f"| {r['f']} | {r['tokens']:.0f} | {r['gflops']:.1f} | {r['acc']:.2f} | "
                         f"{r['acc_min']:.2f}-{r['acc_max']:.2f} |")
    for title, rows in (("SPLIT-V − RLT", gaps_rlt), (f"SPLIT-V − per-frame SPLIT ({pf_src})", gaps_pf)):
        lines += ["", f"## {title}", "", "| baseline | its tokens | SPLIT-V tokens | gap [95% CI] | per seed |",
                  "| --- | --- | --- | --- | --- |"]
        for r in rows:
            lines.append(f"| {r['base']} | {r['tokens_base']:.0f} | {r['tokens']:.0f} | {r['gap']:+.2f} "
                         f"[{r['lo']:+.2f}, {r['hi']:+.2f}] | {', '.join(f'{s:+.2f}' for s in r['seeds'])} |")
    lines += ["", "## Pooled gaps (Figure 3)", "", "| group | comparison | gap [95% CI] | budgets | seeds |",
              "| --- | --- | --- | --- | --- |"]
    for g, lab, m, lo, hi, nb, ns in forest:
        lines.append(f"| {g} | {lab} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | {nb} | {ns} |")
    rlt = E.family("rlt", "@tau")
    lines += ["", "## Gap to RLT per budget, by training variant (Figure 5; seed means, points)", "",
              "| RLT budget | " + " | ".join(lab for lab, _ in (("SPLIT-V", 0), ("RL only", 0), ("warm-start only", 0),
                                                              ("heuristic (its tokens)", 0))) + " |",
              "| --- | --- | --- | --- | --- |"]
    cols = [gap_rows(E, n, rlt, "nearest") for n in (MAIN, SCRATCH, WSONLY)]
    heur = heuristic_gap_rows(E, HEURISTIC, rlt) if any(k.startswith(f"{HEURISTIC}@r") for k in E.S) else None
    heur = {r["tokens_base"]: r for r in heur} if heur else {}
    for i, b in enumerate(rlt):
        cells = [f"{c[i]['gap']:+.2f}" if i < len(c) else "" for c in cols]
        hr = heur.get(E.S[b]["tokens_mean"])
        cells.append(f"{hr['gap']:+.2f} ({hr['tokens']:.0f})" if hr else "cannot reach this budget")
        lines.append(f"| {b} ({E.S[b]['tokens_mean']:.0f}) | " + " | ".join(cells) + " |")
    (HERE / "numbers.md").write_text("\n".join(lines) + "\n")
    print("wrote figures/numbers.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="phase4_seeds")
    ap.add_argument("--perframe-tag", default="phase4_perframe", help="eval tag with SPLIT-V calibrated to per-frame "
                    "SPLIT's budgets (eval_video.py --match-perframe); 'none' to skip")
    args = ap.parse_args()
    E = Eval(args.tag)
    E.tag = args.tag
    E2 = None
    if args.perframe_tag != "none" and (RUNS / f"eval_{args.perframe_tag}.json").exists():
        E2 = Eval(args.perframe_tag)
        E2.tag = args.perframe_tag
        assert (E2.z["labels"] == E.z["labels"]).all(), "the two evaluations must use the same clips in order"
    fig_tradeoff(E)
    gaps_rlt, gaps_pf = fig_gaps(E, E2)
    forest = fig_forest(E, E2)
    fig_actions(E)
    fig_variants(E)
    write_numbers(E, E2, gaps_rlt, gaps_pf, forest)


if __name__ == "__main__":
    main()
