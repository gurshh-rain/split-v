"""Figures of the Phase 1 tokenization on real validation images.

  pipeline_*.png    one image: input -> coarse grid -> policy split probabilities -> mixed tokens -> prediction
  comparison_*.png  several images, each method at the same token count, with the ViT's prediction

    python -m splitv.visualize --dataset imagewoof --out runs/phase1_imagewoof --policy runs/phase1_imagewoof/policy_rho0.4.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

from .common import pick_device
from .data import IMAGENET_MEAN, IMAGENET_STD, build_cache
from .heuristics import cosine_dissimilarity, entropy_scores, random_scores, splits_for_budget, topk_mask
from .mixed_vit import GRID_COARSE
from .train_policy import load_backbone, load_policy, policy_logits

CLASS_NAMES = {
    "imagewoof": ["Shih-Tzu", "Rhodesian ridgeback", "Beagle", "English foxhound", "Border terrier",
                  "Australian terrier", "Golden retriever", "Old English sheepdog", "Samoyed", "Dingo"],
    "imagenette": ["tench", "English springer", "cassette player", "chain saw", "church",
                   "French horn", "garbage truck", "gas pump", "golf ball", "parachute"],
}
FINE_COLOR = "#ffb000"
OK, BAD = "#2da44e", "#cf222e"


def draw_tokens(ax, img, split, dim=0.5):
    """Coarse 32 px tokens are dimmed with a white outline; split regions show their four 16 px tokens."""
    ax.imshow(img)
    for r in range(GRID_COARSE * GRID_COARSE):
        y, x = divmod(r, GRID_COARSE)
        x0, y0 = 32 * x, 32 * y
        if split[r]:
            for a in range(2):
                for b in range(2):
                    ax.add_patch(Rectangle((x0 + 16 * b - 0.5, y0 + 16 * a - 0.5), 16, 16, fill=False,
                                           ec=FINE_COLOR, lw=0.9))
        else:
            ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), 32, 32, fc=(0, 0, 0, dim), ec="white", lw=0.7))
    ax.set_xlim(-0.5, 223.5)
    ax.set_ylim(223.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def plain(ax, img):
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def arrow(ax, label=""):
    ax.axis("off")
    ax.annotate("", xy=(0.95, 0.5), xytext=(0.05, 0.5), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="#57606a", lw=1.6, mutation_scale=14))
    if label:
        ax.text(0.5, 0.44, label, ha="center", va="top", fontsize=7.5, color="#57606a", transform=ax.transAxes)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--dataset", default="imagewoof", choices=list(CLASS_NAMES))
    ap.add_argument("--out", default="runs/phase1_imagewoof")
    ap.add_argument("--policy", nargs="+", default=None,
                    help="one or more policies (each gets a column; the last drives the pipeline figure); "
                         "defaults to the original and the 4-block coarse-pass policy at rho 0.4")
    ap.add_argument("--backbone", default=None, help="defaults to <out>/backbone.pt")
    ap.add_argument("--suffix", default="", help="appended to output file names")
    ap.add_argument("--k", type=int, default=None, help="splits per image; defaults to the policy's budget")
    ap.add_argument("--n", type=int, default=4, help="images in the comparison figure")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    out = Path(args.out)
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    model = load_backbone(args.backbone or out / "backbone.pt", device)
    paths = args.policy or [out / "policy_rho0.4.pt", out / "policy_rho0.4_f4.pt"]
    loaded = [load_policy(p, model.dim, device) for p in paths]

    def label(fb):
        return f"Policy, {fb}-block coarse pass" if fb else "Policy, raw embeddings"

    policy, feat_blocks, rho = loaded[-1]
    main_label = label(feat_blocks)
    k = args.k if args.k is not None else round(splits_for_budget(rho))
    tokens = 49 + 3 * k
    names = CLASS_NAMES[args.dataset]

    xva, yva = build_cache(Path(args.data), "val", args.dataset)
    rng = np.random.default_rng(args.seed)
    classes = rng.choice(10, size=args.n, replace=False)  # one random image from each of n random classes
    idx = [int(rng.choice(np.flatnonzero(yva == c))) for c in classes]
    imgs = np.stack([xva[i] for i in idx])
    labels = torch.as_tensor(yva[idx], device=device)

    raw = torch.from_numpy(imgs).to(device).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    x = (raw - mean) / std
    emb = model.embed(x)
    logits = policy_logits(policy, model, emb, feat_blocks)
    scores = {
        "Random": random_scores(len(idx), device, torch.Generator(device=device).manual_seed(0)),
        "Entropy (APT)": entropy_scores(raw),
        "Cosine (SPLIT warm-start)": cosine_dissimilarity(*emb),
    }
    for pol, fb, _ in loaded:
        scores[label(fb)] = policy_logits(pol, model, emb, fb)
    masks = {m: topk_mask(s, k) for m, s in scores.items()}
    preds = {m: model(x, mk, emb).argmax(1) for m, mk in masks.items()}
    full_pred = model(x, torch.ones_like(masks["Random"]), emb).argmax(1)

    # ---- figure 1: pipeline on one image -------------------------------------------------------
    i = 0
    prob = torch.sigmoid(logits[i]).view(GRID_COARSE, GRID_COARSE).cpu().numpy()
    fig = plt.figure(figsize=(13.2, 3.5), dpi=170)
    gs = fig.add_gridspec(1, 9, width_ratios=[1, 0.42, 1, 0.42, 1, 0.42, 1, 0.42, 0.72], wspace=0.04)
    ax = [fig.add_subplot(gs[0, j]) for j in range(9)]
    plain(ax[0], imgs[i])
    ax[0].set_title("1. Input image\n224 x 224 px", fontsize=9)
    arrow(ax[1], "patchify\n32 px")
    draw_tokens(ax[2], imgs[i], np.zeros(49, bool), dim=0.0)
    ax[2].set_title("2. Coarse pass\n7 x 7 = 49 tokens", fontsize=9)
    n_params = sum(p.numel() for p in policy.parameters())
    arrow(ax[3], (f"{feat_blocks} ViT blocks\non 49 tokens\n+ " if feat_blocks else "") + f"policy\n{n_params / 1e6:.2f}M\nparams")
    ax[4].imshow(imgs[i])
    hm = ax[4].imshow(prob, extent=(-0.5, 223.5, 223.5, -0.5), cmap="magma", alpha=0.62, vmin=0, vmax=1,
                      interpolation="nearest")
    ax[4].set_xticks([])
    ax[4].set_yticks([])
    ax[4].set_title("3. Split probability\nper 32 px region", fontsize=9)
    cax = ax[4].inset_axes([0.1, -0.1, 0.8, 0.045])
    cb = fig.colorbar(hm, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_visible(False)
    arrow(ax[5], f"top-{k}\nsplit")
    draw_tokens(ax[6], imgs[i], masks[main_label][i].cpu().numpy())
    ax[6].set_title(f"4. Mixed tokens: {49 - k} coarse + {4 * k} fine\n= {tokens} of 196 ({100 * tokens / 196:.0f}%)",
                    fontsize=9)
    arrow(ax[7], "DeiT-S")
    ax[8].axis("off")
    p, t = int(preds[main_label][i]), int(labels[i])
    ax[8].text(0.02, 0.5, f"5. Prediction\n\n{names[p]}\n{'correct' if p == t else 'wrong, true: ' + names[t]}",
               fontsize=9, va="center", ha="left", color=OK if p == t else BAD, transform=ax[8].transAxes)
    fig.suptitle(f"SPLIT-V Phase 1: learned 2-level patch splitting on {args.dataset.capitalize()} "
                 f"(policy trained at rho = {rho})", fontsize=11, y=0.93)
    f1 = figdir / f"pipeline_k{k}{args.suffix}.png"
    fig.savefig(f1, bbox_inches="tight")
    plt.close(fig)

    # ---- figure 2: methods side by side at equal tokens ----------------------------------------
    cols = ["Image"] + list(masks)
    fig, axs = plt.subplots(len(idx), len(cols), figsize=(2.35 * len(cols), 2.6 * len(idx)), dpi=150)
    for r in range(len(idx)):
        t = int(labels[r])
        plain(axs[r, 0], imgs[r])
        f = int(full_pred[r])
        axs[r, 0].set_xlabel(f"true: {names[t]}\nall 196 tokens: {'correct' if f == t else names[f]}",
                             fontsize=8)
        for c, m in enumerate(masks, start=1):
            draw_tokens(axs[r, c], imgs[r], masks[m][r].cpu().numpy())
            p = int(preds[m][r])
            axs[r, c].set_xlabel(("correct: " if p == t else "wrong: ") + names[p], fontsize=8,
                                 color=OK if p == t else BAD)
    for c, name in enumerate(cols):
        axs[0, c].set_title(name, fontsize=10)
    fig.suptitle(f"Same budget for every method: {tokens} of 196 tokens ({k} of 49 regions split)   "
                 f"dimmed = one 32 px token, amber = four 16 px tokens", fontsize=10.5, y=1.0)
    fig.tight_layout()
    f2 = figdir / f"comparison_k{k}{args.suffix}.png"
    fig.savefig(f2, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {f1}\nsaved {f2}\nimages: {idx}")


if __name__ == "__main__":
    main()
