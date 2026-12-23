"""Phase 5, part A (H2): SPLIT-V vs RLT on UCF101 test clips grouped by how much the camera moves.

    python -m splitv.camera_motion                 # runs/phase2_ucf101/camera_motion.npz (~3 min, CPU)
    python figures/phase5.py                       # fig11_camera into figures/, numbers into figures/phase5_numbers.md
    FIG_LAYOUT=neurips python figures/phase5.py    # the same figure at 5.5 in into paper/figures/

Camera motion per clip is the median, over its 15 frame pairs, of the mean displacement of a robust global affine
fit (splitv/camera_motion.py), in pixels of the 224 crop per frame step. Test clips are split into thirds at the
terciles of 1,000 training videos, so the groups are fixed before any test result is seen. Everything else comes
from eval_phase6_ablation (three seeds of SPLIT-V, RLT, per-frame SPLIT and the no-reuse seeds, per clip).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_figures import BLUE, COL2, INK2, MAIN, N_FULL, ORANGE, PERFRAME, RUNS, Eval, pairs_with, save  # noqa: E402
from phase6 import NOREUSE, boot, fmt, matched, shade  # noqa: E402

sys.path.insert(0, str(HERE.parent))
from splitv.camera_motion import clip_stat  # noqa: E402

GROUPS = ("still", "middle", "moving")
TAG = "phase6_ablation"


def load(E):
    z = np.load(RUNS / "camera_motion.npz")
    c = {k: z[k] for k in z.files}
    assert np.array_equal(c["test_labels"], E.z["labels"]), "camera_motion.npz is not in the evaluation's clip order"
    for t in ("test", "train"):  # per-clip medians from the stored pairs, failed fits left out
        c[f"{t}_cam"] = clip_stat(c[f"{t}_pairs"])
    assert np.isfinite(c["test_cam"]).all() and np.isfinite(c["train_cam"]).all()
    q = np.quantile(c["train_cam"], [1 / 3, 2 / 3])
    cam = c["test_cam"]
    groups = {"still": cam <= q[0], "middle": (cam > q[0]) & (cam < q[1]), "moving": cam >= q[1]}
    return c, q, groups


def diff_boot(d, a, b, n=2000, seed=0):
    """Mean of d over clips in a minus over clips in b, clips resampled within each group (points, 95% CI)."""
    rng = np.random.default_rng(seed)
    da, db = d[a], d[b]
    v = (da[rng.integers(0, len(da), (n, len(da)))].mean(1) - db[rng.integers(0, len(db), (n, len(db)))].mean(1))
    return 100 * (da.mean() - db.mean()), 100 * np.percentile(v, 2.5), 100 * np.percentile(v, 97.5)


def strat_diff(d, a, b, strata, n=2000, seed=0):
    """moving-minus-still difference of d within each stratum, averaged with weights = clips per stratum."""
    rng = np.random.default_rng(seed)
    w = np.array([s.sum() for s in strata], float)
    w /= w.sum()
    est, reps = 0.0, np.zeros(n)
    for s, ws in zip(strata, w):
        da, db = d[a & s], d[b & s]
        est += ws * (da.mean() - db.mean())
        reps += ws * (da[rng.integers(0, len(da), (n, len(da)))].mean(1)
                      - db[rng.integers(0, len(db), (n, len(db)))].mean(1))
    return 100 * est, 100 * np.percentile(reps, 2.5), 100 * np.percentile(reps, 97.5)


def analyse(E, c, q, groups):
    full = E.seed_curve(MAIN)
    out = {"q": q, "cam": c["test_cam"], "train_cam": c["train_cam"], "groups": groups,
           "n": {g: int(m.sum()) for g, m in groups.items()}}
    cam = c["test_cam"]
    out["cam_median"] = {g: float(np.median(cam[m])) for g, m in groups.items()}
    out["explained"] = {g: float(np.nanmedian(c["test_explained"][m])) for g, m in groups.items()}
    static = 1 - E.z["rlt@tau0.1__tokens"] / N_FULL
    out["static"] = {g: float(static[m].mean()) for g, m in groups.items()}
    out["acc_all"] = {g: 100 * float(E.correct("uniform_fine")[m].mean()) for g, m in groups.items()}

    # the budget matched to RLT tau 0.4, as in the per-class analysis
    mid = min(full, key=lambda r: abs(r["tokens"] - E.S["rlt@tau0.4"]["tokens_mean"]))
    names = mid["names"]
    share = {a: np.mean([E.z[f"{n}__{k}"] for n in names], 0) / 392
             for a, k in (("reuse", "drop"), ("coarse", "coarse"), ("split", "split"))}
    assert np.allclose(share["reuse"] + share["coarse"] + share["split"], 1, atol=1e-3)
    tok_v = np.mean([E.z[f"{n}__tokens"] for n in names], 0)
    tok_r = E.z["rlt@tau0.4__tokens"]
    out["mid"] = mid["f"]
    out["actions"] = {g: {a: float(v[m].mean()) for a, v in share.items()} for g, m in groups.items()}
    out["tokens"] = {g: (float(tok_v[m].mean()), float(tok_r[m].mean())) for g, m in groups.items()}
    out["cam_tokens"] = (cam, tok_v, tok_r)

    # gap to RLT at its seven budgets (and the three lowest), per group
    pr = pairs_with(E, full, E.family("rlt", "@tau"), "nearest")
    out["vs_rlt"], out["gapvec"] = {}, {}
    for key, sel in (("all", pr), ("low", pr[:3])):
        A = np.mean([r["correct"] for r, _ in sel], 0)
        B = np.mean([E.correct(b) for _, b in sel], 0)
        tA = np.mean([np.mean([E.z[f"{n}__tokens"] for n in r["names"]], 0) for r, _ in sel], 0)
        tB = np.mean([E.z[f"{b}__tokens"] for _, b in sel], 0)
        out["gapvec"][key] = A - B
        out["vs_rlt"][key] = {g: (*boot(A[m], B[m]), float(tA[m].mean()), float(tB[m].mean())) for g, m in groups.items()}
        out[f"moving_minus_still_{key}"] = diff_boot(A - B, groups["moving"], groups["still"])

    # the same difference within the static thirds of classes of the per-class analysis (scene vs camera)
    labels = E.z["labels"]
    cls_static = np.array([static[labels == k].mean() for k in range(labels.max() + 1)])
    t = np.quantile(cls_static, [1 / 3, 2 / 3])
    cs = cls_static[labels]
    strata = [cs <= t[0], (cs > t[0]) & (cs < t[1]), cs >= t[1]]
    out["strata_counts"] = {g: [int((m & s).sum()) for s in strata] for g, m in groups.items()}
    for key in ("all", "low"):
        out[f"moving_minus_still_{key}_within_class_thirds"] = strat_diff(out["gapvec"][key], groups["moving"],
                                                                         groups["still"], strata)

    # accuracy at equal tokens *within* each group: RLT's curve on the group's clips, interpolated at SPLIT-V's
    # token count on the same clips (SPLIT-V points outside RLT's range in that group are left out)
    rlt = E.family("rlt", "@tau")
    RC = np.array([E.correct(b) for b in rlt])                       # (7, clips)
    RT = np.array([E.z[f"{b}__tokens"] for b in rlt], float)
    VC = np.array([r["correct"] for r in full])
    VT = np.array([np.mean([E.z[f"{n}__tokens"] for n in r["names"]], 0) for r in full])

    def eq_gap(idx, low=False):
        rt, ra = RT[:, idx].mean(1), RC[:, idx].mean(1)
        vt, va = VT[:, idx].mean(1), VC[:, idx].mean(1)
        o = np.argsort(rt)
        keep = [k for k in range(len(vt)) if rt.min() <= vt[k] <= rt.max()]
        if low:
            keep = keep[:3]
        g = [va[k] - np.interp(vt[k], rt[o], ra[o]) for k in keep]
        return 100 * np.mean(g), keep

    rng = np.random.default_rng(0)
    out["eq_tokens"] = {}
    for g, m in groups.items():
        idx = np.where(m)[0]
        row = {}
        for key, low in (("all", False), ("low", True)):
            est, keep = eq_gap(idx, low)
            reps = [eq_gap(rng.choice(idx, len(idx)), low)[0] for _ in range(1000)]
            row[key] = (est, np.percentile(reps, 2.5), np.percentile(reps, 97.5), [full[k]["f"] for k in keep])
        row["curves"] = (RT[:, idx].mean(1), 100 * RC[:, idx].mean(1), VT[:, idx].mean(1), 100 * VC[:, idx].mean(1))
        out["eq_tokens"][g] = row

    # gap to per-frame SPLIT (each of its budgets vs the nearest RLT-matched SPLIT-V budget)
    pf = pairs_with(E, full, E.family(PERFRAME, "@k"), "nearest")
    A = np.mean([r["correct"] for r, _ in pf], 0)
    B = np.mean([E.correct(b) for _, b in pf], 0)
    out["vs_perframe"] = {g: boot(A[m], B[m]) for g, m in groups.items()}
    tA = np.mean([np.mean([E.z[f"{n}__tokens"] for n in r["names"]], 0) for r, _ in pf], 0)
    tB = np.mean([E.z[f"{b}__tokens"] for _, b in pf], 0)
    out["vs_perframe_tokens"] = {g: (float(tA[m].mean()), float(tB[m].mean())) for g, m in groups.items()}

    # cost of removing reuse: all budgets the no-reuse seeds reach, and the two lowest of them
    if E.seeds(NOREUSE):
        nr = E.seed_curve(NOREUSE, [r["f"] for r in full])
        rows = [(r, rn) for r, rn in zip(full, nr) if matched(rn["tokens"], r["tokens"])]
        out["cost"] = {}
        for key, sel in (("all", rows), ("low", rows[:2])):
            A = np.mean([r["correct"] for r, _ in sel], 0)
            B = np.mean([rn["correct"] for _, rn in sel], 0)
            out["cost"][key] = {g: boot(A[m], B[m]) for g, m in groups.items()}
        out["cost_f"] = [r["f"] for r, _ in rows]
        A = np.mean([r["correct"] for r, _ in rows], 0)
        B = np.mean([rn["correct"] for _, rn in rows], 0)
        out["cost_moving_minus_still"] = diff_boot(A - B, groups["moving"], groups["still"])
    return out


def fig_camera(res):
    """Left: mean tokens per clip against camera motion (deciles of test clips), RLT tau 0.4 and SPLIT-V at the same
    mean budget. Right: per camera third, SPLIT-V minus RLT at the same overall budgets (paired over clips) and at equal
    tokens within the third (RLT's curve on those clips interpolated at SPLIT-V's token count)."""
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.25), gridspec_kw={"wspace": 0.32, "width_ratios": [1.15, 1]})
    ax = axes[0]
    cam, tok_v, tok_r = res["cam_tokens"]
    edges = np.quantile(cam, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(edges, cam, side="right") - 1, 0, 9)
    x = np.array([np.median(cam[b == i]) for i in range(10)])
    for tok, color, marker, lab in ((tok_r, ORANGE, "s", "RLT, τ = 0.4"), (tok_v, BLUE, "o", "SPLIT-V, same mean budget")):
        ax.plot(x, [tok[b == i].mean() for i in range(10)], color=color, marker=marker, ms=4.5, lw=1.6, mec="white",
                mew=0.6, label=lab, zorder=3)
    for v in res["q"]:
        ax.axvline(v, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(res["q"][0] * 0.85, 0.03, "still ←", transform=ax.get_xaxis_transform(), ha="right", va="bottom",
            fontsize=6.5, color=INK2)
    ax.text(res["q"][1] * 1.15, 0.03, "→ moving", transform=ax.get_xaxis_transform(), ha="left", va="bottom",
            fontsize=6.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("Camera motion (px per frame step, log)")
    ax.set_ylabel("Tokens per clip (mean)")
    ax.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2)

    ax = axes[1]
    ax.axhline(0, color=INK2, lw=1.0, zorder=1)
    eq = {g: res["eq_tokens"][g]["all"] for g in GROUPS}
    series = [(res["vs_rlt"]["all"], BLUE, "o", "same overall budget"),
              (eq, shade(BLUE, 0.55), "D", "equal tokens within the group")]
    offs = np.linspace(-0.12, 0.12, len(series)) if len(series) > 1 else [0.0]
    for (r, color, marker, _), dx in zip(series, offs):
        for gi, g in enumerate(GROUPS):
            m, lo, hi = r[g][:3]
            sig = lo > 0 or hi < 0
            ax.plot([gi + dx] * 2, [lo, hi], color=color, lw=1.4, solid_capstyle="butt", zorder=2)
            ax.plot(gi + dx, m, marker=marker, ms=5, color=color, mfc=color if sig else "white", mec=color, mew=1.2,
                    zorder=3)
    ax.set_xticks(range(3), ["still\ncamera", "middle\nthird", "moving\ncamera"])
    ax.set_xlim(-0.5, 2.5)
    ax.set_xlabel("Test clips grouped by camera motion")
    ax.set_ylabel("Accuracy gap (points)")
    ax.grid(axis="x", visible=False)
    top = max(r[g][2] for r, *_ in series for g in GROUPS)
    ax.set_ylim(top=top + 0.22 * len(series) * (top - ax.get_ylim()[0]))
    handles = [plt.Line2D([], [], color=cl, marker=mk, ms=5, lw=1.4, label=lab) for _, cl, mk, lab in series]
    ax.legend(handles=handles, loc="upper right", handletextpad=0.3, borderaxespad=0.2, title="SPLIT-V − RLT",
              title_fontsize=7, alignment="left")
    save(fig, "fig11_camera")


def write(res, path=HERE / "phase5_numbers.md"):
    q = res["q"]
    L = ["# Phase 5, part A: camera motion (H2), from eval_phase6_ablation and camera_motion.npz", "",
         f"Camera motion = median over the clip's frame pairs of the mean displacement of a robust global affine fit, px "
         f"of the 224 crop per frame step (4 raw frames). Thirds at the terciles of {len(res['train_cam'])} training "
         f"videos: still <= {q[0]:.2f}, moving >= {q[1]:.2f} px/step. Gaps are paired bootstraps over the clips of each "
         "group (seed means of three seeds).", "",
         "| group | clips | median motion | explained by global fit | RLT static share (tau 0.1) | all-token acc |",
         "| --- | --- | --- | --- | --- | --- |"]
    for g in GROUPS:
        L.append(f"| {g} | {res['n'][g]} | {res['cam_median'][g]:.2f} | {res['explained'][g]:.2f} | "
                 f"{res['static'][g]:.2f} | {res['acc_all'][g]:.2f} |")
    L += ["", f"At the budget matched to RLT tau 0.4 (f = {res['mid']}):", "",
          "| group | tokens SPLIT-V / RLT | SPLIT-V reuse / coarse / split |", "| --- | --- | --- |"]
    for g in GROUPS:
        a, t = res["actions"][g], res["tokens"][g]
        L.append(f"| {g} | {t[0]:.0f} / {t[1]:.0f} | {a['reuse']:.2f} / {a['coarse']:.2f} / {a['split']:.2f} |")
    L += ["", "| group | gap to RLT, 7 budgets | tokens | gap to RLT, 3 lowest | tokens | gap to per-frame SPLIT |",
          "| --- | --- | --- | --- | --- | --- |"]
    for g in GROUPS:
        a, lo = res["vs_rlt"]["all"][g], res["vs_rlt"]["low"][g]
        L.append(f"| {g} | {fmt(*a[:3])} | {a[3]:.0f} / {a[4]:.0f} | {fmt(*lo[:3])} | {lo[3]:.0f} / {lo[4]:.0f} | "
                 f"{fmt(*res['vs_perframe'][g])} |")
    L += ["", "Accuracy at equal tokens within each group (RLT's curve on the group's clips interpolated at SPLIT-V's "
          "token count on the same clips; bootstrap over the group's clips):", ""]
    for g in GROUPS:
        e = res["eq_tokens"][g]
        rt, ra, vt, va = e["curves"]
        L.append(f"- {g}: all in-range budgets {fmt(*e['all'][:3])} (budgets {e['all'][3]}); 3 lowest in range "
                 f"{fmt(*e['low'][:3])}")
        L.append(f"  - RLT tokens {np.round(rt).astype(int).tolist()} acc {np.round(ra, 2).tolist()}")
        L.append(f"  - SPLIT-V tokens {np.round(vt).astype(int).tolist()} acc {np.round(va, 2).tolist()}")
    L += ["", "Tokens in the per-frame SPLIT pairing (SPLIT-V / per-frame): " +
          ", ".join(f"{g} {a:.0f} / {b:.0f}" for g, (a, b) in res["vs_perframe_tokens"].items())]
    L += ["", f"- moving minus still, gap to RLT over 7 budgets: {fmt(*res['moving_minus_still_all'])}",
          f"- moving minus still, gap to RLT over the 3 lowest: {fmt(*res['moving_minus_still_low'])}",
          f"- the same within the static thirds of classes (per-class analysis), 7 budgets: "
          f"{fmt(*res['moving_minus_still_all_within_class_thirds'])}; 3 lowest: "
          f"{fmt(*res['moving_minus_still_low_within_class_thirds'])}",
          f"- clips per (camera group x class third: moving / middle / static classes): {res['strata_counts']}"]
    if "cost" in res:
        L += ["", f"Cost of removing reuse (full minus no-reuse; budgets {res['cost_f']}; two lowest = first two):", ""]
        for g in GROUPS:
            L.append(f"- {g}: all {fmt(*res['cost']['all'][g])}; two lowest {fmt(*res['cost']['low'][g])}")
        L.append(f"- moving minus still (all budgets): {fmt(*res['cost_moving_minus_still'])}")
    path.write_text("\n".join(L) + "\n")
    print("\n".join(L))


def dev_check(c, q, path=RUNS / "mc_check_train.npz"):
    """Development check on the 1,000 training videos (splitv/mc_check.py): RLT vs motion-compensated RLT, per camera
    third, at equal tokens. KL from the all-token prediction (lower is better) and top-1 agreement with it; RLT's
    curve on the group's clips is interpolated at compensated RLT's token counts. Bootstrap over the group's clips."""
    z = np.load(path)
    assert np.array_equal(z["paths"], c["train_paths"]), "mc_check and camera_motion use different training videos"
    taus = sorted({k.split("@tau")[1].split("__")[0] for k in z.files if k.startswith("rlt@tau")}, key=float)
    cam = c["train_cam"]
    groups = {"still": cam <= q[0], "middle": (cam > q[0]) & (cam < q[1]), "moving": cam >= q[1], "all": cam >= 0}
    T = {m: np.array([z[f"{m}@tau{t}__tokens"] for t in taus], float) for m in ("rlt", "mc_rlt")}
    K = {m: np.array([z[f"{m}@tau{t}__kl"] for t in taus], float) for m in ("rlt", "mc_rlt")}
    A = {m: np.array([z[f"{m}@tau{t}__agree"] for t in taus], float) for m in ("rlt", "mc_rlt")}

    def gap(idx):
        rt, mt = T["rlt"][:, idx].mean(1), T["mc_rlt"][:, idx].mean(1)
        o = np.argsort(rt)
        keep = [k for k in range(len(taus)) if rt.min() <= mt[k] <= rt.max()]
        dk = np.mean([np.interp(mt[k], rt[o], K["rlt"][o][:, idx].mean(1)) - K["mc_rlt"][k, idx].mean() for k in keep])
        da = np.mean([A["mc_rlt"][k, idx].mean() - np.interp(mt[k], rt[o], A["rlt"][o][:, idx].mean(1)) for k in keep])
        return dk, 100 * da, keep

    rng = np.random.default_rng(0)
    out = {}
    for g, m in groups.items():
        idx = np.where(m)[0]
        dk, da, keep = gap(idx)
        reps = np.array([gap(rng.choice(idx, len(idx)))[:2] for _ in range(1000)])
        out[g] = {"n": len(idx), "kl_gain": (dk, *np.percentile(reps[:, 0], [2.5, 97.5])),
                  "agree_gain": (da, *np.percentile(reps[:, 1], [2.5, 97.5])), "taus": [taus[k] for k in keep],
                  "tokens": (T["rlt"][:, idx].mean(1), T["mc_rlt"][:, idx].mean(1)),
                  "kl": (K["rlt"][:, idx].mean(1), K["mc_rlt"][:, idx].mean(1))}
    L = ["", "## Development check on 1,000 training videos: motion-compensated RLT vs RLT (splitv/mc_check.py)", "",
         "At equal tokens within each camera third (RLT's curve interpolated at compensated RLT's token counts). "
         "KL gain = RLT's KL minus compensated RLT's (positive: compensation keeps the prediction closer to the "
         "all-token one); agreement gain in points of top-1 agreement with the all-token prediction.", "",
         "| group | clips | KL gain | agreement gain | taus in range |", "| --- | --- | --- | --- | --- |"]
    for g, r in out.items():
        L.append(f"| {g} | {r['n']} | {r['kl_gain'][0]:+.4f} [{r['kl_gain'][1]:+.4f}, {r['kl_gain'][2]:+.4f}] | "
                 f"{fmt(*r['agree_gain'])} | {', '.join(r['taus'])} |")
    for g, r in out.items():
        L.append(f"- {g}: tokens RLT {np.round(r['tokens'][0]).astype(int).tolist()} / compensated "
                 f"{np.round(r['tokens'][1]).astype(int).tolist()}; KL RLT {np.round(r['kl'][0], 4).tolist()} / "
                 f"compensated {np.round(r['kl'][1], 4).tolist()}")
    return out, L


def main():
    E = Eval(TAG)
    c, q, groups = load(E)
    res = analyse(E, c, q, groups)
    fig_camera(res)
    write(res)
    if (RUNS / "mc_check_train.npz").exists():
        _, L = dev_check(c, q)
        path = HERE / "phase5_numbers.md"
        path.write_text(path.read_text() + "\n".join(L) + "\n")
        print("\n".join(L))


if __name__ == "__main__":
    main()
