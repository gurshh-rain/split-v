"""Phase 1 evaluation: accuracy vs tokens at exactly equal token counts, with paired confidence intervals.

For each split count k, every method splits exactly k of the 49 regions (its top-k scores), so all
methods use 49 + 3k tokens per image. k = 0 is the uniform coarse grid (49 tokens), k = 49 the
uniform fine grid (196 tokens, full-cost upper bound).

Gaps between methods are tested with a paired bootstrap over validation images: for each image,
d = mean over intermediate k of (correct_A - correct_B); 95% CI of mean(d) from 2000 resamples.

    python -m splitv.evaluate --dataset imagewoof --out runs/phase1_imagewoof \\
        --policy runs/phase1_imagewoof/policy_rho0.4.pt runs/phase1_imagewoof/policy_rho0.4_f4.pt
    # Stage C: give methods their own tuned backbones
    ... --backbone-for entropy=runs/.../backbone_entropy.pt policy_rho0.4_f4=runs/.../backbone_policy.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .common import autocast, pick_device, sync
from .data import Batches, build_cache
from .heuristics import cosine_dissimilarity, entropy_scores, random_scores, splits_for_budget, topk_mask
from .mixed_vit import N_FINE
from .train_policy import load_backbone, load_policy, policy_logits

DEFAULT_KS = [0, 6, 12, 18, 23, 30, 36, 42, 49]
BASELINES = ["random", "entropy", "cosine"]


@torch.no_grad()
def per_image_correct(backbones, method_bb, policies, loader, device, ks, amp, seeds=3):
    """Returns {method: {k: float array (N,)}}; random is averaged over seeds."""
    methods = BASELINES + list(policies)
    out = {m: {k: [] for k in ks} for m in methods}
    gens = [torch.Generator(device=device).manual_seed(s) for s in range(seeds)]
    for x, y, raw in loader:
        embs = {}
        for name in set(method_bb.values()):
            with autocast(device, amp):
                embs[name] = backbones[name].embed(x)
        rand = [random_scores(len(y), device, g) for g in gens]
        for m in methods:
            bb_name = method_bb[m]
            model, emb = backbones[bb_name], embs[bb_name]
            if m == "random":
                score_sets = rand
            elif m == "entropy":
                score_sets = [entropy_scores(raw)]
            elif m == "cosine":
                score_sets = [cosine_dissimilarity(emb[0].float(), emb[1].float())]
            else:
                pol, fb, _ = policies[m]
                with autocast(device, amp):
                    score_sets = [policy_logits(pol, model, emb, fb).float()]
            for k in ks:
                acc = torch.zeros(len(y), device=device)
                for s in score_sets:
                    with autocast(device, amp):
                        acc += (model(x, topk_mask(s, k), emb).argmax(1) == y).float()
                out[m][k].append((acc / len(score_sets)).cpu())
    return {m: {k: torch.cat(v).numpy() for k, v in d.items()} for m, d in out.items()}


def paired_bootstrap(a, b, n_boot=2000, seed=0):
    d = a - b
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


@torch.no_grad()
def throughput(model, policies, device, ks, amp, bs=64, iters=10):
    x = torch.randn(bs, 3, 224, 224, device=device)
    res = {}

    def timeit(fn):
        for _ in range(3):
            fn()
        sync(device)
        t = time.perf_counter()
        for _ in range(iters):
            fn()
        sync(device)
        return bs * iters / (time.perf_counter() - t)

    for k in ks:
        split = topk_mask(torch.rand(bs, 49, device=device), k)
        with autocast(device, amp):
            res[k] = timeit(lambda: model(x, split))
    for name, (pol, fb, _) in policies.items():
        with autocast(device, amp):
            res[f"{name}_only"] = timeit(lambda: policy_logits(pol, model, model.embed(x), fb))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--dataset", default="imagenette", choices=["imagenette", "imagewoof"])
    ap.add_argument("--out", default="runs/phase1")
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--policy", nargs="*", default=[])
    ap.add_argument("--backbone-for", nargs="*", default=[], metavar="METHOD=PATH",
                    help="evaluate METHOD (random/entropy/cosine/<policy file stem>) on its own backbone")
    ap.add_argument("--ks", type=int, nargs="+", default=DEFAULT_KS)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    device = pick_device(args.device)
    out = Path(args.out)
    main_bb = args.backbone or str(out / "backbone.pt")
    backbones = {main_bb: load_backbone(main_bb, device)}
    dim = backbones[main_bb].dim
    policies = {Path(p).stem: load_policy(p, dim, device) for p in args.policy}
    method_bb = {m: main_bb for m in BASELINES + list(policies)}
    for spec in args.backbone_for:
        m, path = spec.split("=", 1)
        assert m in method_bb, f"unknown method {m}; choose from {list(method_bb)}"
        if path not in backbones:
            backbones[path] = load_backbone(path, device)
        method_bb[m] = path

    xva, yva = build_cache(Path(args.data), "val", args.dataset)
    val = Batches(xva, yva, 128, device, train=False, limit=args.limit)
    correct = per_image_correct(backbones, method_bb, policies, val, device, args.ks, args.amp)
    curves = {m: {k: float(v.mean()) for k, v in d.items()} for m, d in correct.items()}
    speed = throughput(backbones[main_bb], policies, device, args.ks, args.amp)

    n = len(val.labels)
    names = list(curves)
    print(f"\nval accuracy (%) at equal tokens ({n} images; random = mean of 3 seeds)")
    for m in names:
        if method_bb[m] != main_bb:
            print(f"  {m} uses backbone {method_bb[m]}")
    w = max(9, *(len(m) for m in names))
    print(f"{'k':>3} {'tokens':>6} {'img/s':>6} " + " ".join(f"{m:>{w}}" for m in names))
    for k in args.ks:
        print(f"{k:>3} {49 + 3 * k:>6} {speed[k]:>6.0f} " + " ".join(f"{100 * curves[m][k]:>{w}.2f}" for m in names))

    mid = [k for k in args.ks if 0 < k < 49]
    mean_mid = {m: np.mean([correct[m][k] for k in mid], axis=0) for m in names}
    summary = {}
    if policies:
        print(f"\npaired bootstrap over images, mean over k in {mid} (points, 95% CI):")
        for p in policies:
            print(f"  {p}: coarse pass + policy alone {speed[f'{p}_only']:.0f} img/s")
            for b in BASELINES + [q for q in policies if q != p]:
                d, lo, hi = paired_bootstrap(mean_mid[p], mean_mid[b])
                verdict = "BETTER" if lo > 0 else ("WORSE" if hi < 0 else "tie (CI spans 0)")
                summary[f"{p}_vs_{b}"] = {"mean": float(100 * d), "lo": float(100 * lo), "hi": float(100 * hi)}
                print(f"    vs {b:<22} {100 * d:+.2f}  [{100 * lo:+.2f}, {100 * hi:+.2f}]  {verdict}")

    tag = args.tag or ("_".join(policies) if policies else "baselines")
    result = {"ks": args.ks, "tokens": [49 + 3 * k for k in args.ks], "n_full": N_FINE, "accuracy": curves,
              "throughput": {str(k): v for k, v in speed.items()}, "policies": args.policy,
              "rho": [policies[p][2] for p in policies], "dataset": args.dataset, "backbones": method_bb,
              "paired_bootstrap": summary}
    (out / f"eval_{tag}.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(out / f"eval_{tag}_per_image.npz",
                        **{f"{m}__k{k}": correct[m][k] for m in names for k in args.ks})
    plot(result, out / f"eval_{tag}.png")
    print(f"saved {out / f'eval_{tag}.json'}, .png and per-image .npz")


def plot(result, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=150)
    style = {"entropy": ("#d4762c", "s", 1.4), "cosine": ("#8a8f98", "^", 1.4), "random": ("#b9bec6", "x", 1.4)}
    policy_colors = ["#1f6feb", "#8250df", "#0a7d6e", "#bf3989"]
    tokens = result["tokens"]
    for i, (m, acc) in enumerate(result["accuracy"].items()):
        c, mk, lw = style.get(m, (policy_colors[(i - 3) % len(policy_colors)], "o", 2.2))
        ax.plot(tokens, [100 * acc[str(k)] if str(k) in acc else 100 * acc[k] for k in result["ks"]],
                color=c, marker=mk, lw=lw, ms=4, label=m)
    for r in sorted(set(result.get("rho") or [])):
        ax.axvline(r * result["n_full"], color="#57606a", ls=":", lw=1)
    ax.set_xlabel("tokens per image (49 = all coarse, 196 = all fine)")
    ax.set_ylabel(f"{result.get('dataset', 'imagenette').capitalize()} val top-1 (%)")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    main()
