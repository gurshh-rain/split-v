"""Camera-motion compensation for the reuse decision (codec-style "skip with motion").

REUSE drops a region: no new token, its content is assumed to be in the tokens already kept. RLT and SPLIT-V decide
that by comparing a fine tubelet with the same patch a few frames earlier, so when the camera pans every patch looks
changed. A video encoder instead compares with the motion-compensated reference. Here:

  global_motion(x)   per pair of consecutive frames, the robust affine camera motion of splitv/camera_motion.py
                     (Gauss-Newton on 112 px grayscale, actor down-weighted), on the CPU
  mc_rlt_diff(x, q)  RLT's change score (|frame 2t+1 - frame 2t-2|, mean over a 16 x 16 patch and the channels) with
                     frame 2t-2 first warped onto frame 2t+1 by the composed camera motion of the three steps between
                     them. A patch that the warp leaves less than half covered is new content: +inf (always kept).
                     Where the composed motion moves no pixel by 0.5 px or more, the frame is used as is, so clips
                     with a still camera get exactly RLT's score.
  mc_rlt(x, tau)     RLT's tokenization with that score: a fine tubelet is kept if its compensated change > tau.

Only the decision changes: a dropped tubelet is still covered by the token kept at its own position (run length and
coverage as in RLT), so token counts, the backbone and its assembly are unchanged.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .camera_motion import SIZE, align, displacement, theta
from .video_tokens import GRID_FINE, N_REGIONS, SLOTS, _fine_to_regions, from_actions

MIN_PX = 0.5   # below this composed displacement (px of the 224 crop) the frame is not warped
MIN_COVER = 0.5


@torch.no_grad()
def global_motion(x):
    """x: (B, T, 3, H, W) normalised clips -> q (B, T-1, 6) on the CPU: sampling frame k at theta(q[:, k]) x matches
    frame k+1 at x (normalised coordinates)."""
    b, t = x.shape[:2]
    g = x.float().mean(2)                                                      # (B, T, H, W)
    g = F.interpolate(g.flatten(0, 1)[:, None], size=(SIZE, SIZE), mode="area").view(b, t, SIZE, SIZE).cpu()
    i1 = g[:, 1:].reshape(-1, 1, SIZE, SIZE)
    i2 = g[:, :-1].reshape(-1, 1, SIZE, SIZE)
    q, _, _ = align(i1, i2)
    q = torch.nan_to_num(q)
    bad = displacement(q) > 112.0                                              # failed fits: assume no motion
    q[bad] = 0
    return q.view(b, t - 1, 6)


def _mat(q):
    """(..., 6) affine parameters -> (..., 3, 3) homogeneous matrices."""
    m = theta(q.reshape(-1, 6)).view(*q.shape[:-1], 2, 3)
    last = torch.tensor([0.0, 0.0, 1.0]).expand(*q.shape[:-1], 1, 3)
    return torch.cat([m, last], -2)


@torch.no_grad()
def mc_rlt_diff(x, q):
    """RLT's change score with camera-motion compensation. Returns (B, S, 49, 4), slot 0 = +inf."""
    b, t, c, h, w = x.shape
    s = t // 2
    M = _mat(q.float())                                                         # (B, T-1, 3, 3), frame k -> k+1
    later = torch.arange(1, s) * 2 + 1                                         # 3, 5, ..., 15
    earlier = later - 3                                                        # 0, 2, ..., 12
    comp = M[:, earlier] @ M[:, earlier + 1] @ M[:, earlier + 2]               # (B, S-1, 3, 3)
    par = torch.stack([comp[..., 0, 0] - 1, comp[..., 0, 1], comp[..., 0, 2],
                       comp[..., 1, 0], comp[..., 1, 1] - 1, comp[..., 1, 2]], -1)
    moved = displacement(par.reshape(-1, 6)).view(b, s - 1) >= MIN_PX
    comp[~moved] = torch.eye(3)
    grid = F.affine_grid(comp[..., :2, :].reshape(-1, 2, 3).to(x.device), (b * (s - 1), c + 1, h, w),
                         align_corners=False)
    src = x[:, earlier.to(x.device)].float().reshape(b * (s - 1), c, h, w)
    src = torch.cat([src, torch.ones_like(src[:, :1])], 1)
    warped = F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    cover = (warped[:, c:] > 0.999).float()                                    # (N, 1, H, W)
    tgt = x[:, later.to(x.device)].float().reshape(b * (s - 1), c, h, w)
    d = ((tgt - warped[:, :c]).abs().mean(1, keepdim=True) * cover)
    d = F.avg_pool2d(d, 16)
    frac = F.avg_pool2d(cover, 16)
    d = torch.where(frac >= MIN_COVER, d / frac.clamp(min=1e-6), torch.full_like(d, float("inf")))
    d = d.view(b, s - 1, GRID_FINE, GRID_FINE)
    d = torch.cat([torch.full_like(d[:, :1], float("inf")), d], 1)
    return _fine_to_regions(d)


def mc_rlt(x, tau, q=None):
    q = global_motion(x) if q is None else q
    split = torch.ones(x.shape[0], SLOTS, N_REGIONS, dtype=torch.bool, device=x.device)
    return from_actions(split, fine_keep=mc_rlt_diff(x, q) > tau)
