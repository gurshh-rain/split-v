"""Phase 6: ablations, budget conditioning (H4) and where reuse and splits go by class (H3).

    python figures/phase6.py                       # fig7_ablation, fig8_classes into figures/ (CVPR widths)
    FIG_LAYOUT=neurips python figures/phase6.py    # the same into paper/figures/ (NeurIPS widths)

Writes figures/phase6_numbers.md with every number the tables and figures use.

Inputs, in runs/phase2_ucf101/:
- eval_phase6_ablation.*: the no-reuse and no-memory seeds, calibrated to RLT's budgets on training clips. It reuses
  eval_phase4_seeds, so SPLIT-V, RL only, warm-start only, the label-reward run and RLT come with it. Until it exists,
  eval_phase4_seeds is read instead and the new rows are skipped.
- eval_phase6_budget.*: policies trained at rho 0.25 and 0.6, the budget-conditioned policy and the three rho 0.4
  seeds, each calibrated to 25, 40 and 60% of the tokens.

Statistics as in Phase 4: per clip, correctness averaged over seeds (and over budgets for curve-level numbers), then a
paired bootstrap over the 3,783 test clips. A variant's budget only counts as matched when its mean test tokens are
within 5% of the other side's; the no-reuse policy cannot go below 392 tokens (all coarse), so its lowest budget is
reported but left out of pooled tests.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import (BLUE, CE_SCRATCH, COL2, GRAY, HERE, INK, INK2, MAIN, N_FULL, NEURIPS, ORANGE, ROOT, RUNS,  # noqa: E402
                          PERFRAME, SCRATCH, WSONLY, Eval, paired_bootstrap, pairs_with, save)

GREEN, VIOLET = "#008a17", "#6a4ce2"  # categorical slots 6-7; with blue all palette checks pass (worst CVD dE 27)
NOREUSE = [f"splitv_rho0.4_kl_noreuse{s}" for s in ("", "_s1", "_s2")]
NOMEM = [f"splitv_rho0.4_kl_nomem{s}" for s in ("", "_s1", "_s2")]
VARIANTS = [("SPLIT-V (full)", MAIN), ("w/o reuse", NOREUSE), ("w/o memory", NOMEM),
            ("w/o warm-start (RL only)", SCRATCH), ("w/o RL (warm-start only)", WSONLY),
            ("label reward, RL only", CE_SCRATCH)]
TOL = 0.05
FIXED = {0.25: "splitv_rho0.25_kl", 0.4: "splitv_rho0.4_kl", 0.6: "splitv_rho0.6_kl"}
COND = "splitv_cond_kl"
BUDGETS = (0.25, 0.4, 0.6)


def fmt(m, lo, hi):
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def boot(a, b):
    m, lo, hi = paired_bootstrap(a, b)
    return 100 * m, 100 * lo, 100 * hi


def matched(t, t_ref):
    return abs(t - t_ref) <= TOL * t_ref


# ---- ablations ---------------------------------------------------------------------------------------------
def ablation(E):
    """Per variant: rows per budget (vs full SPLIT-V at the same calibrated budget) and pooled tests vs full SPLIT-V
    and vs RLT over the matched budgets."""
    full = E.seed_curve(MAIN)
    budgets = [r["f"] for r in full]
    rlt = E.family("rlt", "@tau")
    out = {}
    for label, names in VARIANTS:
        if not E.seeds(names):
            continue
        curve = E.seed_curve(names, budgets)
        rows, A, B = [], [], []
        for r, rf in zip(curve, full):
            ok = matched(r["tokens"], rf["tokens"])
            rows.append({"f": r["f"], "tokens": r["tokens"], "tokens_full": rf["tokens"], "acc": r["acc"],
                         "acc_full": rf["acc"], "seed_acc": r["seed_acc"], "actions": r["actions"], "matched": ok,
                         "gap": boot(r["correct"], rf["correct"])})
            if ok:
                A.append(r["correct"])
                B.append(rf["correct"])
        res = {"rows": rows, "n_seeds": len(E.seeds(names)), "names": names}
        if names is not MAIN and A:
            res["vs_full"] = boot(np.mean(A, 0), np.mean(B, 0))
            ok = [r for r in rows if r["matched"]]  # each seed's mean accuracy minus full SPLIT-V's seed mean
            res["vs_full_seeds"] = [np.mean([100 * E.correct(f"{n}@r{r['f']}").mean() - r["acc_full"] for r in ok])
                                    for n in E.seeds(names)]
        pr = [(r, b) for r, b in pairs_with(E, curve, rlt, "nearest") if matched(r["tokens"], E.S[b]["tokens_mean"])]
        res["vs_rlt"] = boot(np.mean([r["correct"] for r, _ in pr], 0), np.mean([E.correct(b) for _, b in pr], 0))
        res["vs_rlt_n"] = len(pr)
        pf = E.family(PERFRAME, "@k")  # each per-frame SPLIT budget vs the nearest RLT-matched budget, pooled
        if pf:
            pr = pairs_with(E, curve, pf, "nearest")
            res["vs_perframe"] = boot(np.mean([r["correct"] for r, _ in pr], 0),
                                      np.mean([E.correct(b) for _, b in pr], 0))
            res["vs_perframe_tokens"] = (np.mean([r["tokens"] for r, _ in pr]),
                                         np.mean([E.S[b]["tokens_mean"] for _, b in pr]))
        out[label] = res
    return out


def fig_ablation(E, abl):
    """Left: accuracy minus RLT at RLT's budgets. Right: accuracy minus full SPLIT-V at the same calibrated budget,
    with 95% CIs, for the two architectural ablations."""
    rlt = E.family("rlt", "@tau")
    style = {"SPLIT-V (full)": (BLUE, "o", "SPLIT-V (full)"), "w/o reuse": (GREEN, "s", "w/o reuse (coarse / split only)"),
             "w/o memory": (VIOLET, "D", "w/o memory (no GRU, no history)")}
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.3), gridspec_kw={"wspace": 0.28})
    ax = axes[0]
    ax.axhline(0, color=INK2, lw=1.0, zorder=1)
    for label, (color, marker, _) in style.items():
        if label not in abl:
            continue
        curve = E.seed_curve(abl[label]["names"])
        pts = [(100 * E.S[b]["tokens_mean"] / N_FULL, r["acc"] - 100 * E.S[b]["acc"], matched(r["tokens"], E.S[b]["tokens_mean"]))
               for r, b in pairs_with(E, curve, rlt, "nearest")]
        pts.sort()
        x, y, ok = map(np.array, zip(*pts))
        ax.plot(x[ok], y[ok], color=color, lw=1.8 if label.startswith("SPLIT") else 1.4, marker=marker, ms=4.5,
                mec="white", mew=0.8, zorder=4 if label.startswith("SPLIT") else 3)
        if (~ok).any():  # out of reach (more tokens than RLT): hollow, not joined
            ax.plot(x[~ok], y[~ok], ls="none", marker=marker, ms=4.5, mfc="white", mec=color, mew=1.0, zorder=3)
    ax.set_xlabel("RLT budget (% of 1568 tokens)")
    ax.set_ylabel("Accuracy − RLT (points)")
    ax.set_title("Gap to RLT", color=INK, loc="left")

    ax = axes[1]
    ax.axhline(0, color=INK2, lw=1.0, zorder=1)
    offs = {"w/o reuse": -0.9, "w/o memory": 0.9}
    for label, dx in offs.items():
        if label not in abl:
            continue
        color, marker, _ = style[label]
        for r in abl[label]["rows"]:
            x = 100 * r["tokens_full"] / N_FULL + dx
            m, lo, hi = r["gap"]
            sig = lo > 0 or hi < 0
            ax.plot([x, x], [lo, hi], color=color, lw=1.4, solid_capstyle="butt", zorder=2,
                    alpha=1.0 if r["matched"] else 0.35)
            ax.plot(x, m, marker=marker, ms=5, color=color, mfc=color if sig else "white", mec=color, mew=1.2,
                    zorder=3, alpha=1.0 if r["matched"] else 0.35)
    ax.set_xlabel("SPLIT-V budget (% of 1568 tokens)")
    ax.set_ylabel("Accuracy − SPLIT-V (points)")
    ax.set_title("Cost of each ablation, 95% CI", color=INK, loc="left")
    handles = [plt.Line2D([], [], color=c, marker=mk, ms=4.5, mec="white", mew=0.8, lw=1.6, label=t)
               for lab, (c, mk, t) in style.items() if lab in abl]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=len(handles), handlelength=1.8,
               columnspacing=1.4)
    save(fig, "fig7_ablation")


# ---- budget conditioning (H4) ------------------------------------------------------------------------------
def budget(Eb, E):
    """Accuracy at 25 / 40 / 60% of the tokens for every policy, the 3 x 3 cross table and the paired tests."""
    rlt = sorted(((E.S[b]["tokens_mean"], 100 * E.S[b]["acc"]) for b in E.family("rlt", "@tau")))
    rt, ra = map(np.array, zip(*rlt))

    def cell(name, f):
        k = f"{name}@r{f}"
        return (100 * Eb.S[k]["acc"], Eb.S[k]["tokens_mean"], Eb.correct(k)) if Eb.has(k) else None

    res = {"cross": {}, "rows": []}
    for f in BUDGETS:
        main = Eb.seed_curve(MAIN, [f])[0] if Eb.seeds(MAIN) else None
        fixed, cond = cell(FIXED[f], f), cell(COND, f)
        single0 = cell(MAIN[0], f)
        row = {"f": f, "fixed": fixed, "cond": cond, "single0": single0,
               "single": (main["acc"], main["tokens"], main["correct"], main["seed_acc"]) if main else None}
        t_ref = fixed[1] if fixed else (main["tokens"] if main else f * N_FULL)
        row["rlt_interp"] = float(np.interp(t_ref, rt, ra)) if rt[0] <= t_ref <= rt[-1] else None
        if fixed and cond:
            row["cond_vs_fixed"] = boot(cond[2], fixed[2])
        if fixed and single0 and FIXED[f] != MAIN[0]:
            row["single0_vs_fixed"] = boot(single0[2], fixed[2])
        if fixed and main and FIXED[f] != MAIN[0]:
            row["single_vs_fixed"] = boot(main["correct"], fixed[2])
        res["rows"].append(row)
        for name in [FIXED[g] for g in BUDGETS] + [COND]:
            c = cell(name, f)
            if c:
                res["cross"][(name, f)] = c[:2]
    return res


# ---- per class (H3) ----------------------------------------------------------------------------------------
def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return np.corrcoef(rx, ry)[0, 1]


def boot_spearman(x, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    v = [spearman(x[i], y[i]) for i in idx]
    return spearman(x, y), np.percentile(v, 2.5), np.percentile(v, 97.5)


def per_class(E, abl, f_mid=None):
    """Per class: how static it is (share of fine tubelets RLT drops at tau 0.1, a pixel statistic of the clips), and at
    the budget matched to RLT tau 0.4: SPLIT-V's reuse share, its split share among re-encoded regions, and both
    methods' tokens. Per static tercile of classes: the paired gap to RLT (all budgets and the 3 lowest), and, once the
    no-reuse seeds exist, the accuracy cost of removing reuse (full minus no-reuse over matched budgets)."""
    labels = E.z["labels"]
    C = labels.max() + 1
    cls = lambda v: np.array([v[labels == c].mean() for c in range(C)])  # noqa: E731
    static = 1 - E.z["rlt@tau0.1__tokens"] / N_FULL
    full = E.seed_curve(MAIN)
    mid = min(full, key=lambda r: abs(r["tokens"] - E.S["rlt@tau0.4"]["tokens_mean"])) if f_mid is None else \
        next(r for r in full if r["f"] == f_mid)
    names = mid["names"]
    reuse = np.mean([E.z[f"{n}__drop"] for n in names], 0) / 392
    coarse = np.mean([E.z[f"{n}__coarse"] for n in names], 0)
    split = np.mean([E.z[f"{n}__split"] for n in names], 0)
    out = {"budget": mid["f"], "tokens": mid["tokens"], "static": cls(static), "reuse": cls(reuse),
           "split_fresh": cls(split / np.maximum(coarse + split, 1)),
           "tok_splitv": cls(np.mean([E.z[f"{n}__tokens"] for n in names], 0)), "tok_rlt": cls(E.z["rlt@tau0.4__tokens"])}
    out["rho_reuse"] = boot_spearman(out["static"], out["reuse"])
    out["rho_split"] = boot_spearman(out["static"], out["split_fresh"])

    q = np.quantile(out["static"], [1 / 3, 2 / 3])
    cs = out["static"][labels]
    out["groups"] = {"most moving": cs <= q[0], "middle": (cs > q[0]) & (cs < q[1]), "most static": cs >= q[1]}
    pr = pairs_with(E, full, E.family("rlt", "@tau"), "nearest")
    out["vs_rlt"] = {}
    for key, sel in (("all", pr), ("low", pr[:3])):
        A = np.mean([r["correct"] for r, _ in sel], 0)
        B = np.mean([E.correct(b) for _, b in sel], 0)
        tA = np.mean([np.mean([E.z[f"{n}__tokens"] for n in r["names"]], 0) for r, _ in sel], 0)
        tB = np.mean([E.z[f"{b}__tokens"] for _, b in sel], 0)
        out["vs_rlt"][key] = {g: (*boot(A[m], B[m]), tA[m].mean(), tB[m].mean(), int(m.sum()))
                              for g, m in out["groups"].items()}
    if "w/o reuse" in abl:
        rows = [r for r in abl["w/o reuse"]["rows"] if r["matched"]]
        fc = {r["f"]: r for r in full}
        A = np.mean([fc[r["f"]]["correct"] for r in rows], 0)
        B = np.mean([E.seed_curve(NOREUSE, [r["f"]])[0]["correct"] for r in rows], 0)
        out["cost"] = {g: (*boot(A[m], B[m]), int(m.sum())) for g, m in out["groups"].items()}
        # the cost depends on the budget: per third and budget, and over the two lowest matched budgets
        out["cost_by_f"] = {g: [(r["f"], 100 * (fc[r["f"]]["correct"][m].mean()
                                               - E.seed_curve(NOREUSE, [r["f"]])[0]["correct"][m].mean()))
                                for r in rows] for g, m in out["groups"].items()}
        lo2 = rows[:2]
        A2 = np.mean([fc[r["f"]]["correct"] for r in lo2], 0)
        B2 = np.mean([E.seed_curve(NOREUSE, [r["f"]])[0]["correct"] for r in lo2], 0)
        out["cost_low"] = {g: (*boot(A2[m], B2[m]), int(m.sum())) for g, m in out["groups"].items()}
        out["cost_low_f"] = [r["f"] for r in lo2]
        d = {}
        rng = np.random.default_rng(0)
        for g in ("most static", "most moving"):
            m = out["groups"][g]
            diff = (A - B)[m]
            d[g] = diff[rng.integers(0, len(diff), size=(2000, len(diff)))].mean(1)
        delta = d["most static"] - d["most moving"]
        out["cost_diff"] = (100 * delta.mean(), 100 * np.percentile(delta, 2.5), 100 * np.percentile(delta, 97.5))
    return out


def fig_classes(pc):
    """Left: tokens per clip by class against how static the class is, SPLIT-V and RLT at the same mean budget.
    Right: SPLIT-V's paired accuracy gap per static tercile of classes, to RLT and (once run) to SPLIT-V w/o reuse."""
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.25), gridspec_kw={"wspace": 0.32, "width_ratios": [1.15, 1]})
    ax = axes[0]
    x = 100 * pc["static"]
    for key, color, marker, lab in (("tok_rlt", ORANGE, "s", "RLT, τ = 0.4"),
                                    ("tok_splitv", BLUE, "o", "SPLIT-V, same mean budget")):
        ax.scatter(x, pc[key], s=11, marker=marker, color=color, edgecolor="white", linewidth=0.4, zorder=3, label=lab)
    ax.set_xlabel("Class: % of tubelets static (RLT, τ = 0.1)")
    ax.set_ylabel("Tokens per clip (class mean)")
    ax.legend(loc="upper right", handletextpad=0.3, borderaxespad=0.2)

    ax = axes[1]
    ax.axhline(0, color=INK2, lw=1.0, zorder=1)
    groups = list(pc["vs_rlt"]["all"])
    series = [("vs_rlt", pc["vs_rlt"]["all"], BLUE, "o", "− RLT")]
    if "cost" in pc:
        series.append(("cost", pc["cost"], GREEN, "s", "− SPLIT-V w/o reuse"))
    offs = np.linspace(-0.12, 0.12, len(series)) if len(series) > 1 else [0.0]
    for (key, res, color, marker, lab), dx in zip(series, offs):
        for gi, g in enumerate(groups):
            m, lo, hi = res[g][:3]
            sig = lo > 0 or hi < 0
            ax.plot([gi + dx] * 2, [lo, hi], color=color, lw=1.4, solid_capstyle="butt", zorder=2)
            ax.plot(gi + dx, m, marker=marker, ms=5, color=color, mfc=color if sig else "white", mec=color, mew=1.2,
                    zorder=3)
    ax.set_xticks(range(len(groups)), [{"most moving": "moving\nthird", "middle": "middle\nthird",
                                         "most static": "static\nthird"}[g] for g in groups])
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_xlabel("Classes grouped by % static")
    ax.set_ylabel("Accuracy gap (points)")
    ax.grid(axis="x", visible=False)
    handles = [plt.Line2D([], [], color=c, marker=mk, ms=5, lw=1.4, label=f"SPLIT-V {lab}")  # filled = CI excludes 0
               for _, _, c, mk, lab in series]
    top = max(res[g][2] for _, res, *_ in series for g in groups)
    ax.set_ylim(top=top + 0.22 * len(series) * (top - ax.get_ylim()[0]))  # room for the legend above the CIs
    ax.legend(handles=handles, loc="upper left", handletextpad=0.3, borderaxespad=0.2)
    save(fig, "fig8_classes")


# ---- timing (policy overhead) ------------------------------------------------------------------------------
STAGES = (("embed", "patch embedding"), ("select", "selection"), ("assemble", "token gathering"),
          ("transformer", "transformer"))


def shade(hex_color, t):
    """Mix a colour with white: t = 0 white, 1 the colour itself."""
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(1 - t * (1 - c))


def fig_timing(path=RUNS / "timing_breakdown.json"):
    """ms per clip by stage. Each method keeps its colour; stages are its shades, light to dark in pipeline order."""
    import json
    T = json.loads(Path(path).read_text())
    rows = list(T["methods"].items())
    color = lambda n: BLUE if n.startswith("SPLIT") else ORANGE if n.startswith("RLT") else GRAY  # noqa: E731
    levels = (0.3, 1.0, 0.5, 0.72)  # selection darkest: it is the stage that differs between methods
    fig, ax = plt.subplots(figsize=(COL2, 0.35 * len(rows) + 0.75))
    xmax = max(r["total_ms"] for _, r in rows)
    for i, (name, r) in enumerate(rows):
        left = 0.0
        for (s, _), lv in zip(STAGES, levels):
            w = r["ms"][s]
            ax.barh(i, w, left=left, height=0.62, color=shade(color(name), lv), edgecolor="white", linewidth=0.8)
            if s == "select" and w > 0.06 * xmax:
                ax.text(left + w / 2, i, f"{w:.1f}", ha="center", va="center", fontsize=6.5, color="white")
            left += w
        pad = "" if r["padded_tokens"] == r["tokens"] else f", padded to {r['padded_tokens']:.0f}"
        ax.text(left + 0.01 * xmax, i, f"{r['total_ms']:.1f} ms  ({r['tokens']:.0f} tokens{pad})", va="center",
                fontsize=7, color=INK2)
    pretty = lambda n: (n.replace("tau", "τ = ").replace("SPLIT-V @", "SPLIT-V, ")  # noqa: E731
                        .replace(", 0.3698", " at RLT τ = 0.4 budget").replace(", 0.2285", " at RLT τ = 0.8 budget"))
    ax.set_yticks(range(len(rows)), [pretty(n) for n, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.36 * xmax)
    ax.set_xlabel(f"Milliseconds per clip (batch {T['bs']}, {T['device'].upper()}, bf16)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=shade(INK2, lv), label=lab) for (_, lab), lv in zip(STAGES, levels)]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
              handlelength=1.2, columnspacing=1.2)
    save(fig, "fig9_timing")


# ---- numbers -----------------------------------------------------------------------------------------------
def write(abl, bud, pc, tag):
    L = [f"# Phase 6 numbers (from eval_{tag}" + (" and eval_phase6_budget" if bud else "") + ")", ""]
    L += ["## Ablations at RLT's budgets", "",
          "Accuracy is the seed mean; tokens are mean test tokens; gap is to full SPLIT-V at the same calibrated "
          "budget (paired, 95% CI). Unmatched budgets (tokens more than 5% off) are marked and left out of pooled tests.", ""]
    for label, res in abl.items():
        L += [f"### {label} ({res['n_seeds']} seed{'s' if res['n_seeds'] > 1 else ''})", "",
              "| budget f | tokens (full) | acc | full acc | gap to full | matched | reuse/coarse/split |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for r in res["rows"]:
            a = r["actions"]
            L.append(f"| {r['f']} | {r['tokens']:.0f} ({r['tokens_full']:.0f}) | {r['acc']:.2f} | {r['acc_full']:.2f} | "
                     f"{fmt(*r['gap'])} | {'yes' if r['matched'] else 'NO'} | "
                     f"{a['reuse']:.2f}/{a['coarse']:.2f}/{a['split']:.2f} |")  # shares of the 392 region-slots
        L.append("")
        if "vs_full" in res:
            L.append(f"- pooled vs full SPLIT-V: {fmt(*res['vs_full'])}; per seed "
                     + ", ".join(f"{g:+.2f}" for g in res["vs_full_seeds"]))
        L.append(f"- pooled vs RLT ({res['vs_rlt_n']} matched budgets): {fmt(*res['vs_rlt'])}")
        if "vs_perframe" in res:
            t = res["vs_perframe_tokens"]
            L.append(f"- pooled vs per-frame SPLIT (nearest RLT-matched budget, {t[0]:.0f} vs {t[1]:.0f} tokens): "
                     f"{fmt(*res['vs_perframe'])}")
        L.append("")
    if bud:
        L += ["## Budget conditioning (H4)", "", "| budget | RLT (interp.) | trained at target | rho 0.4 + mu (seed mean; seed 0) "
              "| conditioned | cond - target | rho0.4 seed 0 - target | rho0.4 3 seeds - target |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in bud["rows"]:
            g = lambda k: fmt(*r[k]) if k in r else "--"  # noqa: E731
            fx = f"{r['fixed'][0]:.2f} ({r['fixed'][1]:.0f} tok)" if r["fixed"] else "--"
            sg = f"{r['single'][0]:.2f} ({r['single'][1]:.0f} tok); {r['single0'][0]:.2f}" if r["single"] else "--"
            cd = f"{r['cond'][0]:.2f} ({r['cond'][1]:.0f} tok)" if r["cond"] else "--"
            ri = f"{r['rlt_interp']:.2f}" if r["rlt_interp"] is not None else "--"
            L.append(f"| {int(100 * r['f'])}% | {ri} | {fx} | {sg} | {cd} | {g('cond_vs_fixed')} | {g('single0_vs_fixed')} | "
                     f"{g('single_vs_fixed')} |")
        L += ["", "Cross table (accuracy, tokens): rows = policy, columns = budget", "",
              "| policy | " + " | ".join(f"{int(100 * f)}%" for f in BUDGETS) + " |", "| --- |" + " --- |" * len(BUDGETS)]
        for name in [FIXED[g] for g in BUDGETS] + [COND]:
            L.append(f"| {name} | " + " | ".join(f"{bud['cross'][(name, f)][0]:.2f} ({bud['cross'][(name, f)][1]:.0f})"
                                                 if (name, f) in bud["cross"] else "--" for f in BUDGETS) + " |")
        L.append("")
    L += ["## Per class (H3)", "", f"SPLIT-V at budget f = {pc['budget']} ({pc['tokens']:.0f} tokens) vs RLT tau 0.4; 101 "
          "classes; static = share of fine tubelets RLT drops at tau 0.1 (class mean over test clips); Spearman with "
          "a bootstrap over classes; gaps are paired bootstraps over the clips of each third.", "",
          f"- reuse share vs static: {fmt(*pc['rho_reuse'])}",
          f"- split share of re-encoded regions vs static: {fmt(*pc['rho_split'])}", "",
          "| third of classes | clips | gap to RLT, all budgets | tokens SPLIT-V / RLT | gap to RLT, 3 lowest | tokens |",
          "| --- | --- | --- | --- | --- | --- |"]
    for g in pc["groups"]:
        a, lo3 = pc["vs_rlt"]["all"][g], pc["vs_rlt"]["low"][g]
        L.append(f"| {g} | {a[5]} | {fmt(*a[:3])} | {a[3]:.0f} / {a[4]:.0f} | {fmt(*lo3[:3])} | {lo3[3]:.0f} / {lo3[4]:.0f} |")
    if "cost" in pc:
        L.append("")
        for g, (m, lo, hi, n) in pc["cost"].items():
            L.append(f"- cost of removing reuse, {g} third ({n} clips): {fmt(m, lo, hi)}")
        L.append(f"- most static minus most moving: {fmt(*pc['cost_diff'])}")
        L.append(f"- over the two lowest matched budgets (f = {', '.join(map(str, pc['cost_low_f']))}):")
        for g, (m, lo, hi, n) in pc["cost_low"].items():
            L.append(f"  - {g}: {fmt(m, lo, hi)}")
        L.append("- per budget (points, full minus no-reuse):")
        for g, v in pc["cost_by_f"].items():
            L.append(f"  - {g}: " + ", ".join(f"f {f}: {c:+.2f}" for f, c in v))
    order = np.argsort(pc["static"])
    from splitv.video_data import ucf101_items
    names = ucf101_items(ROOT / "data", 1, False)[1]
    L += ["", "Most static classes: " + ", ".join(f"{names[c]} ({100 * pc['static'][c]:.0f}% static, reuse "
                                                  f"{100 * pc['reuse'][c]:.0f}%)" for c in order[::-1][:5]),
          "Least static classes: " + ", ".join(f"{names[c]} ({100 * pc['static'][c]:.0f}% static, reuse "
                                               f"{100 * pc['reuse'][c]:.0f}%)" for c in order[:5])]
    (HERE / "phase6_numbers.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    sys.path.insert(0, str(ROOT))
    tag = "phase6_ablation" if (RUNS / "eval_phase6_ablation.json").exists() else "phase4_seeds"
    E = Eval(tag)
    abl = ablation(E)
    bud = budget(Eval("phase6_budget"), E) if (RUNS / "eval_phase6_budget.json").exists() else None
    pc = per_class(E, abl)
    fig_ablation(E, abl)
    fig_classes(pc)
    if (RUNS / "timing_breakdown.json").exists():
        fig_timing()
    write(abl, bud, pc, tag)


if __name__ == "__main__":
    main()
