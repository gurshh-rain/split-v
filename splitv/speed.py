"""End-to-end speed: accuracy vs measured throughput, including every method's own selection cost.

Times the whole pipeline (embed -> scores -> top-k -> mixed-token ViT) per method and budget, takes the
median of several repeats, and joins it with an `evaluate` json to plot accuracy against img/s.

    python -m splitv.speed --dataset imagewoof --out runs/phase1_imagewoof --eval runs/phase1_imagewoof/eval_X.json \\
        --policy runs/phase1_imagewoof/policy_rho0.4.pt runs/phase1_imagewoof/policy_rho0.4_f2.pt
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .common import autocast, pick_device, sync
from .heuristics import cosine_dissimilarity, entropy_scores, random_scores, topk_mask
from .train_policy import load_backbone, load_policy, policy_logits


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imagewoof")
    ap.add_argument("--out", default="runs/phase1_imagewoof")
    ap.add_argument("--eval", required=True, help="evaluate.py json with accuracy for the same methods")
    ap.add_argument("--policy", nargs="*", default=[])
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    out = Path(args.out)
    model = load_backbone(out / "backbone.pt", device)
    policies = {Path(p).stem: load_policy(p, model.dim, device) for p in args.policy}
    result = json.loads(Path(args.eval).read_text())
    ks, acc = result["ks"], result["accuracy"]
    raw = torch.rand(args.bs, 3, 224, 224, device=device)
    x = (raw - 0.45) / 0.225

    def scorer(m):
        if m == "random":
            return lambda emb: random_scores(args.bs, device)
        if m == "entropy":
            return lambda emb: entropy_scores(raw)
        if m == "cosine":
            return lambda emb: cosine_dissimilarity(emb[0].float(), emb[1].float())
        pol, fb, _ = policies[m]
        return lambda emb: policy_logits(pol, model, emb, fb)

    def bench(score, k):
        def step():
            with autocast(device, True):
                emb = model.embed(x)
                return model(x, topk_mask(score(emb).float(), k), emb)

        runs = []
        for _ in range(args.repeats):
            for _ in range(3):
                step()
            sync(device)
            t = time.perf_counter()
            for _ in range(args.iters):
                step()
            sync(device)
            runs.append(args.bs * args.iters / (time.perf_counter() - t))
        return statistics.median(runs)

    methods = ["entropy"] + list(policies)
    missing = [m for m in methods if m not in acc]
    assert not missing, f"{missing} not in {args.eval}"
    speed = {m: {k: bench(scorer(m), k) for k in ks} for m in methods}

    print(f"accuracy (%) vs end-to-end img/s (batch {args.bs}, median of {args.repeats})")
    for m in methods:
        print(f"  {m}")
        for k in ks:
            print(f"    k={k:2d} {49 + 3 * k:3d} tok  {speed[m][k]:6.0f} img/s  {100 * acc[m][str(k)]:.2f}")

    # accuracy at matched speed: interpolate each curve onto a common img/s grid
    lo = max(min(speed[m].values()) for m in methods)
    hi = min(max(speed[m].values()) for m in methods)
    grid = np.linspace(lo, hi, 6)
    print("\naccuracy at matched end-to-end speed (linear interpolation):")
    print("  img/s  " + " ".join(f"{m:>18}" for m in methods))
    matched = {}
    for g in grid:
        row = []
        for m in methods:
            s = np.array([speed[m][k] for k in ks])
            a = np.array([100 * acc[m][str(k)] for k in ks])
            order = np.argsort(s)
            row.append(float(np.interp(g, s[order], a[order])))
        matched[float(g)] = dict(zip(methods, row))
        print(f"  {g:5.0f}  " + " ".join(f"{v:>18.2f}" for v in row))

    (out / "speed_vs_accuracy.json").write_text(json.dumps({"speed": speed, "matched": matched}, indent=1))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=150)
    colors = ["#d4762c", "#1f6feb", "#8250df", "#0a7d6e", "#bf3989", "#57606a"]
    for c, m in zip(colors, methods):
        ax.plot([speed[m][k] for k in ks], [100 * acc[m][str(k)] for k in ks], marker="o", ms=3.5,
                lw=2 if m != "entropy" else 1.4, color=c, label=m)
    ax.set_xlabel(f"end-to-end throughput (img/s, batch {args.bs}, {device.type})")
    ax.set_ylabel(f"{result.get('dataset', args.dataset).capitalize()} val top-1 (%)")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "speed_vs_accuracy.png")
    print(f"saved {out / 'speed_vs_accuracy.json'} and .png")


if __name__ == "__main__":
    main()
