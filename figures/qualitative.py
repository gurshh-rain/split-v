"""Qualitative figure: SPLIT-V's and RLT's tokenizations of the same test clips at a matched budget.

    python figures/qualitative.py --tag phase4_seeds --device cpu

Clips are chosen by a fixed rule, not by who got them right: among test clips that both methods classify
correctly, the one where SPLIT-V reuses the most regions (a static scene) and the one where it reuses the fewest
(a moving camera), at the SPLIT-V budget nearest RLT's tau. Each column is one 2-frame slot (its first frame).
Drawn per 32 px region: faded = no new token (REUSE / RLT drop: the previous token stands in), one square = a
coarse token, four squares = fine tokens (RLT also drops single static 16 px tubelets, drawn faded).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_figures import COL2, INK, INK2, save  # noqa: E402  (also applies the rcParams)

from splitv.splitv_policy import actions_to_valid, load_splitv, policy_inputs  # noqa: E402
from splitv.train_video import load_video_backbone  # noqa: E402
from splitv.video_data import Normalizer, UCF101Clips, ucf101_items  # noqa: E402
from splitv.video_tokens import n_tokens, rlt  # noqa: E402

RUNS = ROOT / "runs" / "phase2_ucf101"
SPLIT_EDGE = "#ffffff"
COARSE_EDGE = "#ffd23f"  # coarse squares in a warm tone so they read against the white fine grid


def draw(ax, frame, valid):
    """frame (224, 224, 3) in [0, 1]; valid (49, 5) bool: [coarse, fine0..3], fine in row-major 2x2 order."""
    img = frame.copy()
    for r in range(49):
        y, x = 32 * (r // 7), 32 * (r % 7)
        v = valid[r]
        if not v.any():  # region carries no new token
            img[y:y + 32, x:x + 32] = 0.35 * img[y:y + 32, x:x + 32].mean(-1, keepdims=True) + 0.6
        elif not v[0]:
            for j in range(4):
                if not v[1 + j]:
                    yy, xx = y + 16 * (j // 2), x + 16 * (j % 2)
                    img[yy:yy + 16, xx:xx + 16] = 0.35 * img[yy:yy + 16, xx:xx + 16].mean(-1, keepdims=True) + 0.6
    ax.imshow(img, interpolation="lanczos")
    for r in range(49):
        y, x = 32 * (r // 7), 32 * (r % 7)
        v = valid[r]
        if v[0]:
            ax.add_patch(plt.Rectangle((x + 0.5, y + 0.5), 31, 31, fill=False, ec=COARSE_EDGE, lw=0.55))
        elif v[1:].any():
            for j in range(4):
                if v[1 + j]:
                    yy, xx = y + 16 * (j // 2), x + 16 * (j % 2)
                    ax.add_patch(plt.Rectangle((xx + 0.5, yy + 0.5), 15, 15, fill=False, ec=SPLIT_EDGE, lw=0.3, alpha=0.75))
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def cls_name(c):
    """UCF101 CamelCase class -> words."""
    import re

    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", c).replace("_", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="phase4_seeds")
    ap.add_argument("--policy", default=str(RUNS / "splitv_rho0.4_kl.pt"))
    ap.add_argument("--tau", type=float, default=0.4)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    meta = json.loads((RUNS / f"eval_{args.tag}.json").read_text())
    S = meta["settings"]
    name = Path(args.policy).stem
    r_name = f"rlt@tau{args.tau}"
    budgets = [k for k in S if k.startswith(f"{name}@r")]
    sv = min(budgets, key=lambda k: abs(S[k]["tokens_mean"] - S[r_name]["tokens_mean"]))
    mu = meta["splitv_mu"][name][sv.split("@r")[1]]
    z = np.load(RUNS / f"eval_{args.tag}_per_clip.npz")
    both = z[f"{sv}__correct"] & z[f"{r_name}__correct"]
    reuse = np.where(both, z[f"{sv}__drop"].astype(float), np.nan)
    picks = [int(np.nanargmax(reuse)), int(np.nanargmin(reuse))]

    dev = torch.device(args.device)
    model = load_video_backbone(RUNS / "backbone.pt", dev)
    pol, fb, _ = load_splitv(args.policy, model.dim, dev)
    items, classes = ucf101_items(ROOT / "data", 1, False)
    ds = UCF101Clips(items, False, stride=4)
    norm = Normalizer(dev)

    rows = []
    for i in picks:
        clip, label = ds[i]
        x, raw = norm(clip[None])
        with torch.no_grad():
            a = pol(policy_inputs(model, model.embed(x), x, fb), mode="mode", mu=mu)[1]
            v_sv, v_rlt = actions_to_valid(a)[0], rlt(x, args.tau)[0]
        frames = raw[0, ::2].permute(0, 2, 3, 1).cpu().numpy()  # first frame of each slot
        rows.append((classes[label], frames, v_sv.cpu().numpy(), int(n_tokens(v_sv[None])),
                     v_rlt.cpu().numpy(), int(n_tokens(v_rlt[None]))))

    from matplotlib.patches import Patch

    ratios = []
    for k in range(len(rows)):
        ratios += ([0.32] if k else []) + [1, 1]
    fig = plt.figure(figsize=(COL2, COL2 / 8 * (2 * len(rows) + 0.32 * (len(rows) - 1)) + 0.45))
    gs = fig.add_gridspec(len(ratios), 8, height_ratios=ratios, wspace=0.03, hspace=0.05)
    r0 = 0
    for k, (cls, frames, v_sv, t_sv, v_rlt, t_rlt) in enumerate(rows):
        r0 += 1 if k else 0
        for m, (v, t, meth) in enumerate(((v_sv, t_sv, "SPLIT-V"), (v_rlt, t_rlt, "RLT"))):
            for s in range(8):
                ax = fig.add_subplot(gs[r0 + m, s])
                draw(ax, frames[s], v[s])
                if s == 0:
                    ax.set_ylabel(f"{meth}\n{t} tokens", fontsize=7, color=INK, rotation=0, ha="right",
                                  va="center", labelpad=4)
                    if m == 0:
                        ax.annotate(cls_name(cls), (0, 1.05), xycoords="axes fraction", fontsize=7,
                                    fontweight="bold", color=INK, va="bottom")
                if r0 + m == len(ratios) - 1:
                    ax.set_xlabel(f"slot {s + 1}", fontsize=6.5, color=INK2, labelpad=2)
        r0 += 2
    key = [Patch(fc="#7a7a7a", ec=COARSE_EDGE, lw=1.4, label="coarse token (32 px)"),
           Patch(fc="#7a7a7a", ec="#ffffff", lw=0.6, label="fine tokens (16 px)"),
           Patch(fc="#d9d9d9", ec="none", label="no new token: earlier token reused")]
    fig.legend(handles=key, loc="upper right", ncol=3, bbox_to_anchor=(0.9, 1.0), handlelength=1.1,
               columnspacing=1.2)
    save(fig, "fig6_qualitative")
    print(f"clips {picks}: {[r[0] for r in rows]}; SPLIT-V {sv} (mu {mu:+.3f}) vs {r_name}")


if __name__ == "__main__":
    main()
