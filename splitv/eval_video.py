"""Phase 2 evaluation on UCF101: accuracy vs tokens for the uniform, random, entropy and RLT baselines.

Each test batch is decoded and embedded once, then every setting runs on it:
  uniform_fine / uniform_coarse   1568 / 392 tokens
  random_split@k, entropy_split@k k regions split per slot (8 x (49 + 3k) tokens): equal tokens per clip
  rlt@tau                         RLT's static-tubelet drop (official criterion), content-dependent tokens
  random_drop@tau                 per clip, drops as many fine tokens as rlt@tau did, at random (slots >= 1)
so entropy vs random and RLT vs random_drop are paired comparisons at identical per-clip token counts.

Token-budget logging per setting: tokens per clip (mean / std / min / max, fraction of 1568), action fractions
over the 392 (slot, region) cells (DROP / COARSE / SPLIT) and the fraction of fine tokens dropped, analytic
GFLOPs, and clips/s for embed + selection + transformer (decoding excluded; padding included, as run).
Per-clip arrays (label, correct and tokens per setting) are saved for later analyses (per class, camera motion).

    python -m splitv.eval_video --out runs/phase2_ucf101 --amp
    python -m splitv.eval_video --out runs/phase2_ucf101 --amp --policy runs/phase2_ucf101/vpolicy_rho0.4_f1.pt  # Phase 3
    python -m splitv.eval_video --out runs/phase2_ucf101 --amp --splitv runs/phase2_ucf101/splitv_rho0.4.pt \
        --reuse baselines --tag phase4                                                                    # Phase 4

Phase 4 (--splitv) adds, per SPLIT-V policy, `<name>@r<f>`: the policy's actions with its cost knob mu calibrated on
training clips so the mean token fraction is about f; `<name>_mode` (mu = 0); `<name>_shuffled@r<f>`: the same
actions shuffled over each clip's cells (identical tokens per clip, random placement); the combined heuristic
`rlt_entropy_k<k>@tau<t>` (RLT's drops + entropy coarsening); and `rlt_cosine_tau<t>@r<f>`, SPLIT-V's warm-start
heuristic (RLT-static regions reused, highest cosine-dissimilarity regions split until the clip has f * 1568 tokens).
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .common import autocast, pick_device, sync
from .evaluate import paired_bootstrap
from .train_video import load_video_backbone
from .study_data import centre_loader, checkpoint_protocol, evaluation_items, partitions, subset, validate_protocol
from .video_data import Normalizer
from .video_tokens import (_per_clip_topk, _per_slot_topk, action_counts, entropy_split, from_actions, n_tokens,
                           random_fine_drop, random_mixed, random_split, rlt, rlt_entropy, shuffle_actions, uniform)
from .video_vit import N_COARSE, N_FULL, gflops

DEFAULT_KS = [6, 12, 18, 24, 30, 36, 42]
DEFAULT_TAUS = [0.025, 0.05, 0.1, 0.2, 0.4]
DEFAULT_FRACS = [0.3, 0.39, 0.45, 0.53, 0.6, 0.66, 0.76]  # 0.39 / 0.53 / 0.66 / 0.76 = RLT at tau 0.4 / 0.2 / 0.1 / 0.05
COMBINED_TAUS, COMBINED_KS = [0.1, 0.2, 0.4], [12, 24, 36]


def builders(ks, taus, model=None, policies=None, skip=(), splitv=None):
    """Ordered (name, fn(x, raw, gen, done) -> valid); `done` holds the batch's embeddings and earlier settings.

    A policy setting scores every slot with the policy (per-slot coarse pass included, so its cost is timed)
    and splits its top-k regions per slot, like random_split@k / entropy_split@k. With policies, three more families:
    `<name>_clip@k` / `entropy_split_clip@k` split the clip's top 8k regions (same tokens, free allocation over slots), and
    `<name>_native` splits wherever the logit is > 0 (the policy's own budget, variable per clip). The _clip and
    _native families are built for the first policy only. Settings named in `skip` are left out.
    """
    from .train_video_policy import video_policy_logits

    def scores(pol, fb, d):  # recomputed by every setting, so each one's clips/s includes its selection
        return video_policy_logits(pol, model, d["_emb"], fb).float()

    out = [("uniform_fine", lambda x, raw, g, d: uniform(len(x), True, x.device)),
           ("uniform_coarse", lambda x, raw, g, d: uniform(len(x), False, x.device))]
    for k in ks:
        out.append((f"random_split@k{k}", lambda x, raw, g, d, k=k: random_split(len(x), k, x.device, g)))
        out.append((f"entropy_split@k{k}", lambda x, raw, g, d, k=k: entropy_split(raw, k)))
        for name, (pol, fb, _) in (policies or {}).items():
            out.append((f"{name}@k{k}", lambda x, raw, g, d, k=k, pol=pol, fb=fb: from_actions(
                _per_slot_topk(scores(pol, fb, d), k))))
    if policies:
        name, (pol, fb, _) = next(iter(policies.items()))
        for k in ks:
            out.append((f"entropy_split_clip@k{k}", lambda x, raw, g, d, k=k: entropy_split(raw, k, per_clip=True)))
            out.append((f"{name}_clip@k{k}", lambda x, raw, g, d, k=k, pol=pol, fb=fb: from_actions(
                _per_clip_topk(scores(pol, fb, d), k))))
        out.append((f"{name}_native", lambda x, raw, g, d, pol=pol, fb=fb: from_actions(scores(pol, fb, d) > 0)))
    for t in taus:
        out.append((f"rlt@tau{t}", lambda x, raw, g, d, t=t: rlt(x, t)))
        out.append((f"random_drop@tau{t}",
                    lambda x, raw, g, d, t=t: random_fine_drop(N_FULL - n_tokens(d[f"rlt@tau{t}"]), x.device, g)))
    if splitv:
        from .splitv_policy import actions_to_valid, policy_inputs, set_budget

        def act(name, pol, fb, mu, x, d, f=None):  # inputs recomputed per setting, so its clips/s includes selection
            set_budget(pol, f)  # a budget-conditioned policy is told the target; no-op otherwise
            a = pol(policy_inputs(model, d["_emb"], x, fb), mode="mode", mu=mu)[1]
            d[f"_acts_{name}"] = a
            return actions_to_valid(a)

        for name, (pol, fb, mus) in splitv.items():
            out.append((f"{name}_mode", lambda x, raw, g, d, n=name, pol=pol, fb=fb: act(f"{n}_mode", pol, fb, 0.0, x, d)))
            for f, mu in mus.items():
                out.append((f"{name}@r{f}", lambda x, raw, g, d, n=f"{name}@r{f}", pol=pol, fb=fb, mu=mu, f=f:
                            act(n, pol, fb, mu, x, d, float(f))))
                out.append((f"{name}_shuffled@r{f}", lambda x, raw, g, d, n=f"{name}@r{f}":
                            actions_to_valid(shuffle_actions(d[f"_acts_{n}"], g))))
        for k in COMBINED_KS:
            for t in COMBINED_TAUS:
                out.append((f"rlt_entropy_k{k}@tau{t}", lambda x, raw, g, d, t=t, k=k: rlt_entropy(x, raw, t, k)))
        from .splitv_policy import heuristic_actions

        for t in (0.1, 0.2):  # SPLIT-V's warm-start targets: RLT-static regions reused, cosine splits up to budget f
            for f in next(iter(splitv.values()))[2]:
                out.append((f"rlt_cosine_tau{t}@r{f}", lambda x, raw, g, d, t=t, f=f: actions_to_valid(
                    heuristic_actions(policy_inputs(model, d["_emb"], x, 0), f, t))))
    return [(n, f) for n, f in out if n not in skip]


@torch.no_grad()
def calibrate_mu(pol, feat_blocks, model, loader, device, amp, fracs, iters=30):
    """Bisection on SPLIT-V's cost knob mu so the mean token fraction on `loader` (training clips) is about f.
    Returns ({f: mu}, mode_frac)."""
    from .splitv_policy import actions_to_valid, policy_inputs, set_budget

    norm = Normalizer(device)
    inps = []
    for clips, _ in loader:
        x, _ = norm(clips)
        with autocast(device, amp):
            inps.append(policy_inputs(model, model.embed(x), x, feat_blocks))

    def frac(mu):
        t = n = 0
        for inp in inps:
            v = actions_to_valid(pol(inp, mode="mode", mu=mu)[1])
            t += n_tokens(v).sum().item()
            n += v.shape[0]
        return t / n / N_FULL

    mus = {}
    for f in fracs:
        set_budget(pol, f)  # budget-conditioned policies are told the target they are calibrated to
        lo, hi = -20.0, 20.0  # tokens fall as mu rises
        for _ in range(iters):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if frac(mid) > f else (lo, mid)
        mus[f] = (lo + hi) / 2
    set_budget(pol)
    return mus, frac(0.0)


@torch.no_grad()
def run(model, loader, device, amp, ks, taus, policies=None, seed=0, skip=(), splitv=None):
    norm = Normalizer(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    settings = builders(ks, taus, model, policies, skip, splitv)
    rec = defaultdict(lambda: defaultdict(list))
    secs = defaultdict(float)
    labels = []
    t_start = time.time()
    for bi, (clips, y) in enumerate(loader):
        x, raw = norm(clips)
        y = y.to(device)
        sync(device)
        t = time.perf_counter()
        with autocast(device, amp):
            emb = model.embed(x)
        sync(device)
        secs["_embed"] += time.perf_counter() - t
        done = {"_emb": emb}
        for name, build in settings:
            t = time.perf_counter()
            with autocast(device, amp):
                v = build(x, raw, gen, done)
                pred = model(x, v, emb).argmax(1)
            sync(device)
            secs[name] += time.perf_counter() - t
            done[name] = v
            r = rec[name]
            r["correct"].append((pred == y).cpu())
            r["tokens"].append(n_tokens(v).cpu())
            for a, c in action_counts(v).items():
                r[a].append(c.cpu())
        labels.append(y.cpu())
        if (bi + 1) % 20 == 0:
            n = sum(len(l) for l in labels)
            print(f"  {n} clips: full {torch.cat(rec['uniform_fine']['correct']).float().mean():.4f} "
                  f"rlt0.1 {torch.cat(rec['rlt@tau0.1']['correct']).float().mean() if 'rlt@tau0.1' in rec else float('nan'):.4f} "
                  f"({(time.time() - t_start) / 60:.1f} min)",
                  flush=True)
    per_clip = {name: {k: torch.cat(v).numpy() for k, v in r.items()} for name, r in rec.items()}
    return per_clip, torch.cat(labels).numpy(), dict(secs)


@torch.no_grad()
def throughput_curve(model, device, amp, n_splits=(0, 6, 12, 24, 36, 49), bs=16, iters=5):
    """clips/s of the backbone (embed + transformer) at fixed token counts, no padding: ideal packing."""
    x = torch.randn(bs, 16, 3, 224, 224, device=device)
    res = {}
    for k in n_splits:
        v = random_mixed(bs, k, 0, device)
        with autocast(device, amp):
            model(x, v)
            sync(device)
            t = time.perf_counter()
            for _ in range(iters):
                model(x, v)
            sync(device)
        res[int(n_tokens(v)[0])] = bs * iters / (time.perf_counter() - t)
    return res


def selection_gflops(policy, model, feat_blocks, device):
    """Exact GFLOPs per clip of a policy's selection (per-slot coarse pass + SplitPolicy), via FlopCounterMode."""
    from torch.utils.flop_counter import FlopCounterMode

    from .train_video_policy import video_policy_logits

    with torch.no_grad():
        emb = model.embed(torch.randn(1, 16, 3, 224, 224, device=device))
        with FlopCounterMode(display=False) as fc:
            video_policy_logits(policy, model, emb, feat_blocks)
    return fc.get_total_flops() / 1e9


@torch.no_grad()
def splitv_selection_gflops(policy, model, feat_blocks, device):
    """GFLOPs per clip of SPLIT-V's selection (per-slot coarse pass + policy walk), via FlopCounterMode."""
    from torch.utils.flop_counter import FlopCounterMode

    from .splitv_policy import policy_inputs

    x = torch.randn(1, 16, 3, 224, 224, device=device)
    emb = model.embed(x)
    with FlopCounterMode(display=False) as fc:
        policy(policy_inputs(model, emb, x, feat_blocks), mode="mode")
    return fc.get_total_flops() / 1e9


def summarize(per_clip, labels, secs, sel_gflops=None):
    """sel_gflops: {method: GFLOPs per clip of its selection step}, added to the backbone's."""
    n = len(labels)
    embed = secs["_embed"]
    out = {}

    def sel(name):  # a policy's selection cost applies to all its settings (@k, _clip@k, _native)
        owners = [p for p in (sel_gflops or {}) if name.startswith(p)]
        return sel_gflops[max(owners, key=len)] if owners else 0.0
    for name, r in per_clip.items():
        tok = r["tokens"].astype(np.float64)
        cells = N_COARSE
        split_cells = r["split"].astype(np.float64)
        out[name] = {
            "acc": float(r["correct"].mean()),
            "tokens_mean": float(tok.mean()), "tokens_std": float(tok.std()),
            "tokens_min": int(tok.min()), "tokens_max": int(tok.max()), "token_frac": float(tok.mean() / N_FULL),
            "gflops": float(gflops(tok).mean()) + sel(name),
            "clips_per_s": n / (embed + secs[name]),
            "actions": {"drop": float(r["drop"].mean() / cells), "coarse": float(r["coarse"].mean() / cells),
                        "split": float(split_cells.mean() / cells),
                        "fine_dropped": float(r["fine_dropped"].sum() / max(4 * split_cells.sum(), 1))},
        }
    return out


def paired(per_clip, ks, taus, policies=(), splitv=(), perframe=None):
    res = {}
    splitv = list(splitv)

    def mean_r(name):
        fr = sorted(float(k.split("@r")[1]) for k in per_clip if k.startswith(f"{name}@r"))
        return fr, np.mean([per_clip[f"{name}@r{f}"]["correct"].astype(float) for f in fr], 0)

    for i, a in enumerate(splitv):  # every pair of SPLIT-V policies, at the same calibrated budgets
        for b in splitv[i + 1:]:
            (fa, ma), (fb, mb) = mean_r(a), mean_r(b)
            if fa and fa == fb:
                d, lo, hi = paired_bootstrap(ma, mb)
                res[f"{a}_vs_{b}_mean_r"] = {"mean": 100 * d, "lo": 100 * lo, "hi": 100 * hi}
    for name in splitv:
        fr = sorted(float(k.split("@r")[1]) for k in per_clip if k.startswith(f"{name}@r"))
        if not fr:
            continue
        mine = np.mean([per_clip[f"{name}@r{f}"]["correct"].astype(float) for f in fr], 0)
        if all(f"{name}_shuffled@r{f}" in per_clip for f in fr):
            shuf = np.mean([per_clip[f"{name}_shuffled@r{f}"]["correct"].astype(float) for f in fr], 0)
            d, lo, hi = paired_bootstrap(mine, shuf)
            res[f"{name}_vs_{name}_shuffled_mean_r"] = {"mean": 100 * d, "lo": 100 * lo, "hi": 100 * hi}
        for t in (0.1, 0.2):  # vs the warm-start heuristic at the same calibrated budgets
            h = [f"rlt_cosine_tau{t}@r{f}" for f in fr]
            if all(n in per_clip for n in h):
                d, lo, hi = paired_bootstrap(mine, np.mean([per_clip[n]["correct"].astype(float) for n in h], 0))
                res[f"{name}_vs_rlt_cosine_tau{t}_mean_r"] = {"mean": 100 * d, "lo": 100 * lo, "hi": 100 * hi}
        tok = {f: per_clip[f"{name}@r{f}"]["tokens"].mean() for f in fr}
        for base, cands in (("rlt", [f"rlt@tau{t}" for t in taus if f"rlt@tau{t}" in per_clip]),
                            ("perframe", sorted((k for k in per_clip if perframe and k.startswith(f"{perframe}@k")),
                                             key=lambda k: int(k.split("@k")[1])))):
            pairs = []
            for r in cands:  # each baseline budget vs SPLIT-V at the nearest calibrated budget
                f = min(fr, key=lambda f: abs(tok[f] - per_clip[r]["tokens"].mean()))
                pairs.append((f"{name}@r{f}", r))
            for a, r in pairs:
                d, lo, hi = paired_bootstrap(per_clip[a]["correct"].astype(float), per_clip[r]["correct"].astype(float))
                res[f"{a}_vs_{r}"] = {"mean": 100 * d, "lo": 100 * lo, "hi": 100 * hi,
                                      "tokens": float(per_clip[a]["tokens"].mean()),
                                      "tokens_base": float(per_clip[r]["tokens"].mean())}
            if len(pairs) > 1:  # one test over the whole curve: per-clip accuracy averaged over the matched budgets
                d, lo, hi = paired_bootstrap(np.mean([per_clip[a]["correct"].astype(float) for a, _ in pairs], 0),
                                             np.mean([per_clip[r]["correct"].astype(float) for _, r in pairs], 0))
                res[f"{name}_vs_{base}_pooled"] = {
                    "mean": 100 * d, "lo": 100 * lo, "hi": 100 * hi, "n_budgets": len(pairs),
                    "tokens": float(np.mean([per_clip[a]["tokens"].mean() for a, _ in pairs])),
                    "tokens_base": float(np.mean([per_clip[r]["tokens"].mean() for _, r in pairs]))}
    for t in taus:
        a, b = f"rlt@tau{t}", f"random_drop@tau{t}"
        if a in per_clip and b in per_clip:
            d, lo, hi = paired_bootstrap(per_clip[a]["correct"].astype(float), per_clip[b]["correct"].astype(float))
            res[f"{a}_vs_{b}"] = {"mean": 100 * d, "lo": 100 * lo, "hi": 100 * hi}
    if ks:
        mean_k = {m: np.mean([per_clip[f"{m}@k{k}"]["correct"].astype(float) for k in ks], 0)
                  for m in ("entropy_split", "random_split")}
        d, lo, hi = paired_bootstrap(mean_k["entropy_split"], mean_k["random_split"])
        res["entropy_split_vs_random_split_mean_k"] = {"mean": 100 * d, "lo": 100 * lo, "hi": 100 * hi}
        for m in ["entropy_split_clip"] + [f"{pol}{sfx}" for pol in policies for sfx in ("", "_clip")]:
            if f"{m}@k{ks[0]}" in per_clip:
                mean_k[m] = np.mean([per_clip[f"{m}@k{k}"]["correct"].astype(float) for k in ks], 0)
        pairs = [("entropy_split_clip", "entropy_split")]
        for pol in policies:
            pairs += [(pol, "random_split"), (pol, "entropy_split"),
                      (f"{pol}_clip", "entropy_split_clip"), (f"{pol}_clip", pol)]
        for a, b in pairs:
            if a in mean_k and b in mean_k:
                d, lo, hi = paired_bootstrap(mean_k[a], mean_k[b])
                res[f"{a}_vs_{b}_mean_k"] = {"mean": 100 * d, "lo": 100 * lo, "hi": 100 * hi}
    return {k: {kk: float(vv) for kk, vv in v.items()} for k, v in res.items()}


def plot(summary, path, title, exclude=()):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"random_split": ("#b9bec6", "x", "-"), "entropy_split": ("#d4762c", "s", "-"),
             "rlt": ("#1f6feb", "o", "-"), "random_drop": ("#8a8f98", "^", "--"),
             "rlt_entropy_k12": ("#6e7781", "v", ":"), "rlt_entropy_k24": ("#6e7781", "<", ":"),
             "rlt_entropy_k36": ("#6e7781", ">", ":")}
    variants = ("_clip", "_shuffled")  # drawn in their base method's colour, dotted

    def base_of(m):
        for v in variants:
            m = m.removesuffix(v)
        return m

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    groups = defaultdict(list)
    summary = {k: v for k, v in summary.items() if not any(k.startswith(e) for e in exclude)}
    for name, s in summary.items():
        if "@" in name:
            groups[name.split("@")[0]].append((s["tokens_mean"], 100 * s["acc"], name.split("@")[1]))
    policy_colors = itertools.cycle(["#0a7d6e", "#8250df", "#bf3989", "#1a7f37", "#9a6700", "#cf222e"])  # repeats past six
    for m in groups:  # every base method gets one colour
        if base_of(m) not in style:
            style[base_of(m)] = (next(policy_colors), "o", "-")
    for m, pts in groups.items():
        pts.sort()
        c, mk, ls = style[base_of(m)]
        if m != base_of(m):
            mk, ls = "+", ":"
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, marker=mk, ls=ls, lw=1.6, ms=4, label=m)
        if m == "rlt":
            for tok, acc, lab in pts:
                ax.annotate(lab.replace("tau", "τ="), (tok, acc), textcoords="offset points", xytext=(4, -10), fontsize=6,
                            color=c)
    for name, s in summary.items():
        for sfx in ("_native", "_mode"):
            if name.endswith(sfx) and name.removesuffix(sfx) in style:
                ax.plot(s["tokens_mean"], 100 * s["acc"], "P", color=style[name.removesuffix(sfx)][0], ms=8,
                        mec="black", mew=0.6, label=name)
    for name, mk in (("uniform_coarse", "D"), ("uniform_fine", "*")):
        if name in summary:
            ax.plot(summary[name]["tokens_mean"], 100 * summary[name]["acc"], mk, color="black", ms=7, label=name)
    ax.set_xlabel(f"tokens per clip (392 = all coarse, {N_FULL} = all fine)")
    ax.set_ylabel("UCF101 split-1 top-1 (%), 1 clip x 1 crop")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--holdout", action="store_true", help="require a UCF101 development backbone")
    ap.add_argument("--out", default="runs/phase2_ucf101")
    ap.add_argument("--backbone", default=None, help="defaults to <out>/backbone.pt")
    ap.add_argument("--ks", type=int, nargs="*", default=DEFAULT_KS)
    ap.add_argument("--taus", type=float, nargs="*", default=DEFAULT_TAUS)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--policy", nargs="*", default=[], help="Phase 3 per-slot policies (train_video_policy checkpoints)")
    ap.add_argument("--splitv", nargs="*", default=[], help="Phase 4 SPLIT-V policies (train_splitv checkpoints)")
    ap.add_argument("--splitv-fracs", type=float, nargs="*", default=DEFAULT_FRACS,
                    help="token fractions to calibrate SPLIT-V's cost knob to")
    ap.add_argument("--calib-clips", type=int, default=512, help="training clips used to calibrate the knob")
    ap.add_argument("--shuffle", nargs="*", default=None, help="SPLIT-V policies (file stems) that get the shuffled "
                    "control; default all")
    ap.add_argument("--match-rlt", action="store_true", help="calibrate SPLIT-V to RLT's mean token count on the same "
                    "training clips at each --taus threshold, instead of to --splitv-fracs")
    ap.add_argument("--match-perframe", action="store_true", help="calibrate SPLIT-V to per-frame SPLIT's fixed "
                    "token counts at each --ks value (392 + 24k), instead of to --splitv-fracs")
    ap.add_argument("--perframe", default=None, help="setting prefix of a per-frame SPLIT policy (Phase 3, e.g. "
                    "vpolicy_rho0.4_f1) to pair SPLIT-V against: each of its budgets vs SPLIT-V at the nearest one")
    ap.add_argument("--plot-exclude", nargs="*", default=[], help="setting-name prefixes left out of the figure")
    ap.add_argument("--rerun", nargs="*", default=[], help="with --reuse: setting-name prefixes to run again anyway "
                    "(e.g. rlt@ to time them in this run)")
    ap.add_argument("--tag", default=None, help="default: baselines, or the policy names")
    ap.add_argument("--reuse", default=None, help="tag of an earlier run on the same backbone and clips (e.g. baselines): "
                    "its settings are loaded from eval_<tag>.json/_per_clip.npz instead of re-run; uniform_fine is "
                    "re-run to check the clips line up")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    device = pick_device(args.device)
    out = Path(args.out)
    if out.resolve() == Path("runs/phase2_ucf101").resolve():
        ap.error("Choose a separate --out and supply --backbone to preserve the original evaluations")
    out.mkdir(parents=True, exist_ok=True)
    bb = args.backbone or str(out / "backbone.pt")
    model = load_video_backbone(bb, device)
    margs = torch.load(bb, map_location="cpu", weights_only=False)["args"]
    protocol = checkpoint_protocol(Path(bb))
    if protocol.corpus != "ucf101":
        ap.error("Use splitv.study_eval --phase dev or --phase final for SSv2 evaluation")
    if args.holdout and not protocol.holdout:
        ap.error("--holdout requires a backbone fitted without development groups 23–25")
    if protocol.holdout:
        for policy in args.policy + args.splitv:
            validate_protocol(Path(policy), protocol)
    phase = "dev" if protocol.holdout else "final"
    examples = evaluation_items(Path(args.data), protocol, phase)
    loader = centre_loader(subset(examples, args.limit), protocol, args.bs, args.workers)
    n = len(loader.dataset)
    print(f"backbone {bb} (masks={margs['masks']}, pool={margs['pool']}), {n} {phase} clips", flush=True)
    from .train_video_policy import load_video_policy

    policies = {Path(p).stem: load_video_policy(p, model.dim, device) for p in args.policy}
    sel = {name: selection_gflops(pol, model, fb, device) for name, (pol, fb, _) in policies.items()}
    for name, g in sel.items():
        print(f"  policy {name}: coarse pass {policies[name][1]} blocks, selection {g:.2f} GFLOPs per clip", flush=True)
    splitv = {}
    if args.splitv:
        from .splitv_policy import load_splitv

        items, _ = partitions(Path(args.data), protocol)
        items = [items[i] for i in np.random.default_rng(0).permutation(len(items))[:args.calib_clips]]
        calib = centre_loader(items, protocol, 16, args.workers)
        if args.match_perframe:  # per-frame SPLIT spends a fixed 392 + 8 slots x 3 extra tokens x k splits
            args.splitv_fracs = [round((N_FULL // 4 + 24 * k) / N_FULL, 4) for k in args.ks]
        if args.match_rlt:  # budgets = RLT's mean tokens on these training clips, so neither side sees test clips
            norm, tot, m = Normalizer(device), {t: 0.0 for t in args.taus}, 0
            for clips, _ in calib:
                x, _ = norm(clips)
                for t in args.taus:
                    tot[t] += n_tokens(rlt(x, t)).sum().item()
                m += x.shape[0]
            args.splitv_fracs = [round(tot[t] / m / N_FULL, 4) for t in args.taus]
            print("  RLT's token fraction on the calibration clips: " +
                  ", ".join(f"tau {t}: {f}" for t, f in zip(args.taus, args.splitv_fracs)), flush=True)
        for p in args.splitv:
            pol, fb, rho = load_splitv(p, model.dim, device)
            mus, mode_frac = calibrate_mu(pol, fb, model, calib, device, args.amp, args.splitv_fracs)
            splitv[Path(p).stem] = (pol, fb, mus)
            sel[Path(p).stem] = splitv_selection_gflops(pol, model, fb, device)
            print(f"  SPLIT-V {Path(p).stem} (trained at rho {rho}): selection {sel[Path(p).stem]:.2f} GFLOPs per clip; "
                  f"mode uses {mode_frac:.3f} of the tokens on {len(items)} training clips; calibrated mu " +
                  ", ".join(f"{f}: {m:+.3f}" for f, m in mus.items()), flush=True)
    tag = args.tag or ("_".join(list(policies) + list(splitv)) if policies or splitv else "baselines")
    if any((out / f"eval_{tag}{suffix}").exists() for suffix in (".json", "_per_clip.npz", ".png")):
        ap.error("This evaluation already exists. Supply a distinct --tag or --out.")

    prev, skip = None, set()
    if args.reuse:
        prev = json.loads((out / f"eval_{args.reuse}.json").read_text())
        assert prev["backbone"] == bb and prev["n_clips"] == n, "--reuse needs the same backbone and clips"
        skip = {k for k in prev["settings"] if k != "uniform_fine" and not any(k.startswith(r) for r in args.rerun)}
        args.taus = sorted(set(args.taus) | {float(s.split("@tau")[1]) for s in prev["settings"] if s.startswith("rlt@tau")})
        print(f"reusing {len(skip)} settings from eval_{args.reuse}.json", flush=True)

    t0 = time.time()
    noshuf = set() if args.shuffle is None else {
        f"{name}_shuffled@r{f}" for name, (_, _, mus) in splitv.items() if name not in args.shuffle for f in mus}
    per_clip, labels, secs = run(model, loader, device, args.amp, args.ks, args.taus, policies, skip=skip | noshuf,
                                 splitv=splitv)
    summary = summarize(per_clip, labels, secs, sel)
    if prev:
        z = np.load(out / f"eval_{args.reuse}_per_clip.npz")
        assert (z["labels"] == labels).all(), "clip order differs from the reused run"
        same = (z["uniform_fine__correct"] == per_clip["uniform_fine"]["correct"]).mean()
        print(f"uniform_fine agrees with eval_{args.reuse} on {100 * same:.2f}% of clips", flush=True)
        for name in skip:
            per_clip[name] = {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith(name + "__")}
        summary = {**{k: v for k, v in prev["settings"].items() if k in skip}, **summary}
        summary = dict(sorted(summary.items(), key=lambda kv: list(prev["settings"]).index(kv[0])
                              if kv[0] in prev["settings"] else len(prev["settings"])))
    pairs = paired(per_clip, args.ks, args.taus, list(policies), list(splitv), args.perframe)
    curve = throughput_curve(model, device, args.amp)

    print(f"\nUCF101 split {margs['split']} {phase}, {n} clips, 1 clip x 1 crop ({(time.time() - t0) / 60:.1f} min)")
    print(f"{'setting':<30} {'acc%':>6} {'tokens':>7} {'±':>5} {'min':>5} {'max':>5} {'frac':>5} {'GFLOPs':>6} "
          f"{'clip/s':>6}  drop/coarse/split  fine-dropped")
    for name, s in summary.items():
        a = s["actions"]
        print(f"{name:<30} {100 * s['acc']:>6.2f} {s['tokens_mean']:>7.0f} {s['tokens_std']:>5.0f} {s['tokens_min']:>5} "
              f"{s['tokens_max']:>5} {s['token_frac']:>5.2f} {s['gflops']:>6.1f} {s['clips_per_s']:>6.0f}  "
              f"{a['drop']:.2f}/{a['coarse']:.2f}/{a['split']:.2f}  {a['fine_dropped']:.2f}")
    print("\npaired bootstrap over clips (points, 95% CI):")
    for k, v in pairs.items():
        verdict = "BETTER" if v["lo"] > 0 else ("WORSE" if v["hi"] < 0 else "tie (CI spans 0)")
        tok = f"  ({v['tokens']:.0f} vs {v.get('tokens_base', v.get('tokens_rlt')):.0f} tokens)" if "tokens" in v else ""
        print(f"  {k:<56} {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]  {verdict}{tok}")
    print("\nbackbone throughput at fixed token counts (no padding): " +
          "  ".join(f"{t}: {c:.0f} clips/s" for t, c in curve.items()))

    result = {"backbone": bb, "backbone_args": {k: margs[k] for k in ("masks", "pool", "split", "stride", "hf")},
              "n_clips": n, "n_full": N_FULL, "phase": phase, "settings": summary, "paired_bootstrap": pairs,
              "throughput_fixed_tokens": {str(k): v for k, v in curve.items()}, "device": str(device),
              "policies": args.policy, "splitv": args.splitv, "selection_gflops": sel, "reused_from": args.reuse,
              "splitv_mu": {name: {str(f): m for f, m in mus.items()} for name, (_, _, mus) in splitv.items()}}
    (out / f"eval_{tag}.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(out / f"eval_{tag}_per_clip.npz", labels=labels,
                        **{f"{name}__{k}": v for name, r in per_clip.items() for k, v in r.items()})
    title = "SPLIT-V vs baselines" if splitv else "per-frame SPLIT vs baselines" if policies else "Phase 2 baselines"
    plot(summary, out / f"eval_{tag}.png", f"{title}, VideoMAE-S Stage A backbone ({margs['masks']} masks)", args.plot_exclude)
    print(f"saved {out / f'eval_{tag}.json'}, .png and per-clip .npz")


if __name__ == "__main__":
    main()
