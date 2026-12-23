"""Phase 5 development check, on training videos only: does camera-motion compensation make RLT's reuse test
better on moving-camera clips? Decides whether SPLIT-V gets compensated inputs, without touching the test set.

    python -m splitv.mc_check --amp        # the 1,000 training videos of camera_motion.npz, ~5-10 min

Per clip (the evaluation view: centre clip, centre crop), for RLT and motion-compensated RLT at each tau: tokens, the
KL divergence from the all-token prediction (the quantity SPLIT-V's reward is built on) and whether the top-1 class
matches the all-token top-1. The backbone is near-perfect on its training clips, so accuracy is not informative there;
divergence from the all-token prediction is. Writes runs/phase2_ucf101/mc_check_train.npz.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .common import autocast, pick_device
from .motion_comp import global_motion, mc_rlt_diff
from .train_video import load_video_backbone
from .video_data import Normalizer, UCF101Clips, ucf101_items
from .video_tokens import N_REGIONS, SLOTS, from_actions, n_tokens, rlt_diff, uniform

TAUS = (0.025, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/phase2_ucf101")
    ap.add_argument("--save", default=None, help="output .npz (default <out>/mc_check_train.npz)")
    ap.add_argument("--videos", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = pick_device(args.device)
    out = Path(args.out)
    model = load_video_backbone(str(out / "backbone.pt"), device)
    train, _ = ucf101_items(Path(args.data), 1, True)
    keep = np.sort(np.random.default_rng(1234).permutation(len(train))[:args.videos])  # as camera_motion.py
    items = [train[i] for i in keep]
    dl = DataLoader(UCF101Clips(items, train=False), batch_size=args.bs, num_workers=args.workers, shuffle=False)
    norm = Normalizer(device)
    res = {f"{m}@tau{t}__{k}": [] for m in ("rlt", "mc_rlt") for t in TAUS for k in ("tokens", "kl", "agree")}
    res["full_correct"], res["labels"] = [], []
    split = None
    t0 = time.time()
    for bi, (clips, y) in enumerate(dl):
        x, _ = norm(clips)
        if split is None or len(split) != len(x):
            split = torch.ones(len(x), SLOTS, N_REGIONS, dtype=torch.bool, device=device)
        q = global_motion(x)
        scores = {"rlt": rlt_diff(x), "mc_rlt": mc_rlt_diff(x, q)}
        with autocast(device, args.amp):
            emb = model.embed(x)
            full = model.forward_tokens(*model.assemble(*emb, uniform(len(x), True, device))).float()
            logp_full = F.log_softmax(full, 1)
            res["full_correct"].append((full.argmax(1).cpu() == y).numpy())
            res["labels"].append(y.numpy())
            for m, d in scores.items():
                for t in TAUS:
                    v = from_actions(split, fine_keep=d > t)
                    lo = model.forward_tokens(*model.assemble(*emb, v)).float()
                    kl = (logp_full.exp() * (logp_full - F.log_softmax(lo, 1))).sum(1)
                    res[f"{m}@tau{t}__tokens"].append(n_tokens(v).cpu().numpy())
                    res[f"{m}@tau{t}__kl"].append(kl.cpu().numpy())
                    res[f"{m}@tau{t}__agree"].append((lo.argmax(1) == full.argmax(1)).cpu().numpy())
        if bi % 10 == 0:
            print(f"  {(bi + 1) * args.bs}/{len(items)} clips ({(time.time() - t0) / 60:.1f} min)", flush=True)
    res = {k: np.concatenate(v) for k, v in res.items()}
    res["paths"] = np.array([Path(p).name for p, _ in items])
    save = Path(args.save) if args.save else out / "mc_check_train.npz"
    np.savez_compressed(save, **res)
    print(f"wrote {save} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
