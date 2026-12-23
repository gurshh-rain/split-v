"""Tokenizations of a clip for MixedVideoViT, as bool tensors `valid` (B, S, 49, 5) over [coarse, fine0..3].

Region actions per slot: COARSE (candidate 0), SPLIT (candidates 1-4, any of which may be dropped), DROP (none).
Every builder keeps slot 0 complete. Baselines:
  uniform           all fine (1568 tokens) or all coarse (392)
  random_split      k random regions split per slot, the rest coarse (Phase 1's random baseline, per slot)
  entropy_split     the k regions with the highest pixel entropy per slot (APT's criterion, per slot)
  rlt               RLT's static-tubelet test on fine tokens, as in the official code (see rlt_keep)
  random_fine_drop  drop a given number of fine tokens per clip at random in slots >= 1 (RLT's random baseline)
  random_mixed      Stage A training masks: per slot >= 1, n_drop regions dropped and n_split split
  rlt_entropy       RLT's drops + entropy coarsening: a region with no changed fine token is dropped, the k
                    highest-entropy changed regions per slot are split (keeping RLT's fine tokens), the rest coarse
  shuffle_actions   a clip's REUSE / COARSE / SPLIT actions shuffled over its cells: same counts, random places
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .heuristics import entropy_scores, topk_mask
from .video_vit import GRID_COARSE, GRID_FINE, N_FINE_SLOT, N_REGIONS, SLOTS


def from_actions(split, drop=None, fine_keep=None):
    """split, drop (B, S, 49) bool; fine_keep (B, S, 49, 4) bool -> valid (B, S, 49, 5)."""
    keep = torch.ones_like(split) if drop is None else ~drop
    coarse = keep & ~split
    fine = (keep & split).unsqueeze(-1).expand(*split.shape, 4)
    if fine_keep is not None:
        fine = fine & fine_keep
    return torch.cat([coarse.unsqueeze(-1), fine], -1)


def uniform(b, fine=True, device="cpu"):
    return from_actions(torch.full((b, SLOTS, N_REGIONS), fine, dtype=torch.bool, device=device))


def n_tokens(valid):
    return valid.sum((1, 2, 3))


def action_counts(valid):
    """Per clip: number of (slot, region) cells that are DROP / COARSE / SPLIT, and fine tokens dropped
    inside split regions (RLT's drops). Returns a dict of (B,) long tensors."""
    coarse = valid[..., 0]
    fine = valid[..., 1:]
    split = fine.any(-1)
    return {"drop": (~coarse & ~split).sum((1, 2)), "coarse": coarse.sum((1, 2)), "split": split.sum((1, 2)),
            "fine_dropped": (split.unsqueeze(-1) & ~fine).sum((1, 2, 3))}


def _fine_to_regions(m):
    """(B, S, 14, 14) -> (B, S, 49, 4) with to_regions' child order."""
    b, s = m.shape[:2]
    return m.view(b, s, GRID_COARSE, 2, GRID_COARSE, 2).permute(0, 1, 2, 4, 3, 5).reshape(b, s, N_REGIONS, 4)


def _per_slot_topk(scores, k):
    b, s, r = scores.shape
    return topk_mask(scores.reshape(b * s, r), k).view(b, s, r)


def _per_clip_topk(scores, k):
    """Split the clip's top S*k regions, wherever they are: same tokens as per-slot top-k, free allocation over slots."""
    b, s, r = scores.shape
    return topk_mask(scores.reshape(b, s * r), s * k).view(b, s, r)


# ---- baselines ------------------------------------------------------------------------------
def random_split(b, k, device, generator=None):
    return from_actions(_per_slot_topk(torch.rand(b, SLOTS, N_REGIONS, device=device, generator=generator), k))


def region_entropy(raw):
    """raw (B, T, 3, H, W) in [0, 1] -> (B, S, 49): mean grayscale entropy of each region's two frames."""
    b, t = raw.shape[:2]
    return entropy_scores(raw.flatten(0, 1)).view(b, SLOTS, t // SLOTS, N_REGIONS).mean(2)


def entropy_split(raw, k, per_clip=False):
    """Split the k highest-entropy regions of every slot (per_clip: the clip's top 8k regions)."""
    return from_actions((_per_clip_topk if per_clip else _per_slot_topk)(region_entropy(raw), k))


def rlt_diff(x):
    """RLT's change score per fine tubelet (official code, src/models/static_token_utils.py), on ImageNet-
    normalised frames: tubelet t (frames 2t, 2t+1) vs tubelet t-1 by |frame 2t+1 - frame 2t-2|, averaged over
    the 16 x 16 patch and the 3 channels. The comparison spans 3 frames and is against the previous tubelet,
    not the last kept one. Returns (B, S, 49, 4) with slot 0 = +inf (always new).
    """
    b, t = x.shape[:2]
    d = (x[:, 3::2].float() - x[:, 0:-2:2].float()).abs().mean(2)  # (B, S-1, H, W)
    d = F.avg_pool2d(d.flatten(0, 1), 16).view(b, t // 2 - 1, GRID_FINE, GRID_FINE)
    d = torch.cat([torch.full_like(d[:, :1], float("inf")), d], 1)
    return _fine_to_regions(d)


def rlt_keep(x, tau=0.1):
    """RLT's static test: a fine tubelet is kept if rlt_diff > tau (slot 0 always). Returns (B, S, 49, 4)."""
    return rlt_diff(x) > tau


def rlt(x, tau=0.1):
    split = torch.ones(x.shape[0], SLOTS, N_REGIONS, dtype=torch.bool, device=x.device)
    return from_actions(split, fine_keep=rlt_keep(x, tau))


def rlt_entropy(x, raw, tau, k):
    """Combined heuristic (APT + RLT): drop regions RLT finds fully static, split the k highest-entropy changed
    regions of each slot (with RLT's fine drops inside), keep the other changed regions coarse."""
    keep = rlt_keep(x, tau)
    fresh = keep.any(-1)
    ent = region_entropy(raw).masked_fill(~fresh, float("-inf"))
    split = _per_slot_topk(ent, k) & fresh
    return from_actions(split, drop=~fresh, fine_keep=keep)


def shuffle_actions(actions, generator=None):
    """actions (B, S, 49) in {0 REUSE, 1 COARSE, 2 SPLIT} -> the same actions at random cells of the same clip:
    slot 0's among slot 0's cells, the rest among slots >= 1 (REUSE is never moved into slot 0). Token counts
    per clip are unchanged, so it is a paired random control for a policy."""
    b = actions.shape[0]
    out = actions.clone()
    for sl in (slice(0, 1), slice(1, None)):
        a = actions[:, sl].reshape(b, -1)
        perm = torch.rand(a.shape, device=a.device, generator=generator).argsort(1)
        out[:, sl] = torch.gather(a, 1, perm).view_as(actions[:, sl])
    return out


def random_fine_drop(n_drop, device, generator=None):
    """Drop exactly n_drop[b] fine tokens of clip b, uniformly among slots >= 1 (all regions split)."""
    n_drop = torch.as_tensor(n_drop, device=device)
    b = n_drop.numel()
    scores = torch.rand(b, (SLOTS - 1) * N_FINE_SLOT, device=device, generator=generator)
    rank = scores.argsort(1).argsort(1)
    keep = (rank >= n_drop.view(b, 1)).view(b, SLOTS - 1, GRID_FINE, GRID_FINE)
    keep = torch.cat([torch.ones_like(keep[:, :1]), keep], 1)
    split = torch.ones(b, SLOTS, N_REGIONS, dtype=torch.bool, device=device)
    return from_actions(split, fine_keep=_fine_to_regions(keep))


def random_mixed(b, n_split, n_drop, device, generator=None):
    """In every slot, n_split random regions split; in slots >= 1, another n_drop random regions are dropped.

    Every clip gets the same token count, so a batch needs no padding.
    """
    assert n_split + n_drop <= N_REGIONS
    rank = torch.rand(b, SLOTS, N_REGIONS, device=device, generator=generator).argsort(-1).argsort(-1)
    drop = rank < n_drop
    drop[:, 0] = False
    split = (rank >= n_drop) & (rank < n_drop + n_split)
    split[:, 0] = rank[:, 0] < n_split
    return from_actions(split, drop)
