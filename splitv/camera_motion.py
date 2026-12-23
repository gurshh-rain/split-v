"""Phase 5 (H2): how much the camera moves in each UCF101 clip, measured on the frames the model sees.

    python -m splitv.camera_motion --check            # recover known synthetic motions first
    python -m splitv.camera_motion                    # all 3,783 test clips + 1,000 training videos (~3 min, CPU)

UCF101 has no camera-motion labels, so we estimate global motion the way video encoders do: between consecutive
frames of the clip (16 frames at stride 4, centre 224 crop, as in evaluation), fit one affine motion to the whole
image by robust, coarse-to-fine Gauss-Newton on brightness constancy (direct parametric alignment). Pixels that move
differently from the dominant motion, usually the actor, get low weight (Geman-McClure IRLS), so the fit follows the
background. Per frame pair we report the mean displacement of that affine field over the image, in pixels of the
224 crop; per clip, the median over its 15 pairs (px per frame step; one step = 4 raw frames, 0.16 s at 25 fps),
leaving out failed fits (displacement above half the crop, or not finite: 15 of about 71,000 pairs).

Also written per clip: the share of the frame difference the global motion explains (1 - residual after / before
compensation), which is low when the frame barely changes or when the change is the actor, not the camera.

Training videos use the same centre clip; they only set the thresholds that split test clips into groups, so the
groups are fixed before looking at any test result. Writes runs/phase2_ucf101/camera_motion.npz.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .video_data import UCF101Clips, ucf101_items

SIZE = 112          # alignment resolution (the 224 crop, halved)
LEVELS = (10, 10, 6)  # Gauss-Newton iterations at 28, 56 and 112 px
PX = 112.0          # pixels of the 224 crop per normalised unit


def gray(x):
    """(B, T, H, W, 3) uint8 -> (B, T, SIZE, SIZE) float in [0, 1]."""
    x = x.float().div(255)
    g = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    b, t, h, w = g.shape
    return F.interpolate(g.view(b * t, 1, h, w), size=(SIZE, SIZE), mode="area").view(b, t, SIZE, SIZE)


def theta(p):
    one = torch.ones_like(p[:, 0])
    return torch.stack([one + p[:, 0], p[:, 1], p[:, 2], p[:, 3], one + p[:, 4], p[:, 5]], 1).view(-1, 2, 3)


def grads(img):
    """Central differences, in intensity per normalised unit."""
    h, w = img.shape[-2:]
    gx = F.pad(img[..., :, 2:] - img[..., :, :-2], (1, 1, 0, 0), mode="replicate") * (w / 4)
    gy = F.pad(img[..., 2:, :] - img[..., :-2, :], (0, 0, 1, 1), mode="replicate") * (h / 4)
    return gx, gy


@torch.no_grad()
def align(i1, i2):
    """Affine p (N, 6) such that i2 sampled at theta(p) @ [x, y, 1] matches i1 (normalised coordinates).
    i1, i2: (N, 1, SIZE, SIZE). Returns p and the mean absolute residual before and after compensation."""
    n = i1.shape[0]
    p = torch.zeros(n, 6, dtype=i1.dtype)
    pyr = [(i1, i2)]
    for _ in range(len(LEVELS) - 1):
        a, b = pyr[-1]
        pyr.append((F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)))
    for (a, b), iters in zip(pyr[::-1], LEVELS):
        h, w = a.shape[-2:]
        bx, by = grads(b)
        stack = torch.cat([b, bx, by, torch.ones_like(b)], 1)
        base = F.affine_grid(theta(torch.zeros(n, 6)), (n, 1, h, w), align_corners=False)
        x, y = base[..., 0].reshape(n, -1), base[..., 1].reshape(n, -1)
        for _ in range(iters):
            grid = F.affine_grid(theta(p), (n, 1, h, w), align_corners=False)
            s = F.grid_sample(stack, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            bw, gx, gy, valid = (s[:, k].reshape(n, -1) for k in range(4))
            valid = (valid > 0.999).float()
            r = (bw - a.reshape(n, -1)) * valid
            # robust scale from the residuals' median absolute value; Geman-McClure weights
            sig = (1.4826 * r.abs().masked_fill(valid == 0, float("nan")).nanmedian(1).values).clamp(min=2e-3)
            c = 2.0 * sig[:, None]
            wgt = valid / (1 + (r / c) ** 2) ** 2
            J = torch.stack([gx * x, gx * y, gx, gy * x, gy * y, gy], -1)  # (n, P, 6)
            Jw = J * wgt[..., None]
            H = Jw.transpose(1, 2) @ J + 1e-6 * torch.eye(6)
            g = (Jw * r[..., None]).sum(1)
            p = p - torch.linalg.solve(H, g)
    grid = F.affine_grid(theta(p), (n, 1, SIZE, SIZE), align_corners=False)
    s = F.grid_sample(torch.cat([i2, torch.ones_like(i2)], 1), grid, align_corners=False)
    valid = (s[:, 1] > 0.999).float()
    before = (i2 - i1).abs().mean((1, 2, 3))
    after = ((s[:, 0] - i1[:, 0]).abs() * valid).sum((1, 2)) / valid.sum((1, 2)).clamp(min=1)
    return p, before, after


def displacement(p):
    """Mean |theta(p) x - x| over the image, in pixels of the 224 crop."""
    g = F.affine_grid(theta(p), (p.shape[0], 1, 16, 16), align_corners=False)
    b = F.affine_grid(theta(torch.zeros_like(p)), (p.shape[0], 1, 16, 16), align_corners=False)
    return (g - b).norm(dim=-1).mean((1, 2)) * PX


MAX_PX = 112.0  # a pair displaced by more than half the crop is a failed fit (15 of ~71k pairs); dropped


def clip_stat(pairs):
    """(clips, pairs) displacements -> per clip median over the pairs whose fit worked (numpy)."""
    pairs = np.asarray(pairs, dtype=float)
    ok = np.isfinite(pairs) & (pairs <= MAX_PX)
    return np.array([np.median(row[m]) if m.any() else np.nan for row, m in zip(pairs, ok)])


def clip_motion(x):
    """x: (B, T, H, W, 3) uint8 clips -> per clip: median displacement, mean displacement, share explained."""
    g = gray(x)
    b, t = g.shape[:2]
    i1 = g[:, :-1].reshape(-1, 1, SIZE, SIZE)
    i2 = g[:, 1:].reshape(-1, 1, SIZE, SIZE)
    p, before, after = align(i1, i2)
    d = displacement(p).view(b, t - 1)
    expl = (1 - after / before.clamp(min=1e-4)).view(b, t - 1)
    ok = torch.isfinite(d) & (d <= MAX_PX)
    med = torch.from_numpy(clip_stat(d.numpy())).float()
    mean = torch.where(ok, d, torch.zeros_like(d)).sum(1) / ok.sum(1).clamp(min=1)
    return med, mean, expl.nan_to_num(0).median(1).values, d


def check():
    """Recover known translations and zooms applied to real frames."""
    items, _ = ucf101_items(Path("data"), 1, False)
    x, _ = UCF101Clips(items[::400][:8], train=False)[0]
    img = gray(x[None])[0, :1].repeat(6, 1, 1)[:, None]       # one frame, six copies
    true = torch.tensor([[0, 0, 0, 0, 0, 0], [0, 0, 0.05, 0, 0, 0], [0, 0, 0, 0, 0, -0.08],
                         [0.04, 0, 0, 0, 0.04, 0], [0, 0, 0.03, 0, 0, 0.03], [-0.03, 0, 0.02, 0, -0.03, 0]], dtype=torch.float)
    warped = F.grid_sample(img, F.affine_grid(theta(true), img.shape, align_corners=False), padding_mode="border",
                           align_corners=False)
    p, before, after = align(warped, img)  # sample img at theta(p) to match warped: p should equal true
    print("true displacement px:", displacement(true).numpy().round(2))
    print("est. displacement px:", displacement(p).numpy().round(2))
    print("max |p - true|:", (p - true).abs().max().item())
    print("residual before / after:", before.numpy().round(4), after.numpy().round(4))


def run(items, workers, bs, tag):
    dl = DataLoader(UCF101Clips(items, train=False), batch_size=bs, num_workers=workers, shuffle=False)
    out = {k: [] for k in ("cam", "cam_mean", "explained", "pairs")}
    t0 = time.time()
    for i, (x, _) in enumerate(dl):
        m, mean, e, d = clip_motion(x)
        out["cam"].append(m), out["cam_mean"].append(mean), out["explained"].append(e), out["pairs"].append(d)
        if i % 20 == 0:
            print(f"  {tag}: {(i + 1) * bs}/{len(items)} clips ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/phase2_ucf101/camera_motion.npz")
    ap.add_argument("--train-videos", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="first N test clips only (smoke test)")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.check:
        return check()
    test, classes = ucf101_items(Path(args.data), 1, False)
    train, _ = ucf101_items(Path(args.data), 1, True)
    keep = np.sort(np.random.default_rng(1234).permutation(len(train))[:args.train_videos])
    train = [train[i] for i in keep]
    if args.limit:
        test, train = test[:args.limit], train[:args.limit]
    res = {}
    for tag, items in (("test", test), ("train", train)):
        r = run(items, args.workers, args.bs, tag)
        res.update({f"{tag}_{k}": v for k, v in r.items()})
        res[f"{tag}_labels"] = np.array([c for _, c in items])
        res[f"{tag}_paths"] = np.array([Path(p).name for p, _ in items])
    np.savez_compressed(args.out, **res)
    for tag in ("train", "test"):
        c = res[f"{tag}_cam"]
        print(f"{tag}: {len(c)} clips, camera motion px/step: median {np.median(c):.2f}, "
              f"terciles {np.quantile(c, [1 / 3, 2 / 3]).round(2)}, 90th pct {np.quantile(c, 0.9):.2f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
