"""Region scores for the non-learned baselines, and top-k masks for equal-token comparisons."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .mixed_vit import GRID_COARSE, N_REGIONS


def entropy_scores(raw: torch.Tensor, bins: int = 64) -> torch.Tensor:
    """APT's criterion: Shannon entropy (bits) of binned grayscale intensities per 32 x 32 region.

    raw: (B, 3, 224, 224) in [0, 1]. Returns (B, 49).
    """
    gray = (0.299 * raw[:, 0] + 0.587 * raw[:, 1] + 0.114 * raw[:, 2]).unsqueeze(1)
    patches = F.unfold(gray, kernel_size=32, stride=32)  # (B, 1024, 49)
    idx = (patches.clamp(0, 1) * (bins - 1)).round().long().transpose(1, 2)  # (B, 49, 1024)
    b = idx.shape[0]
    counts = torch.zeros(b * N_REGIONS, bins, device=raw.device)
    counts.scatter_add_(1, idx.reshape(b * N_REGIONS, -1), torch.ones_like(idx, dtype=counts.dtype).reshape(b * N_REGIONS, -1))
    p = counts / counts.sum(1, keepdim=True)
    ent = -(p * torch.log2(p.clamp_min(1e-12))).sum(1)
    return ent.view(b, N_REGIONS)


def cosine_dissimilarity(coarse: torch.Tensor, fine: torch.Tensor) -> torch.Tensor:
    """SPLIT's warm-start signal: 1 - mean cosine similarity between a parent token and its 4 children."""
    sim = F.cosine_similarity(coarse.unsqueeze(2), fine, dim=-1)  # (B, 49, 4)
    return 1.0 - sim.mean(-1)


def random_scores(b: int, device, generator=None) -> torch.Tensor:
    return torch.rand(b, N_REGIONS, device=device, generator=generator)


def topk_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    mask = torch.zeros_like(scores, dtype=torch.bool)
    if k > 0:
        mask.scatter_(1, scores.topk(k, dim=1).indices, True)
    return mask


def splits_for_budget(rho: float) -> float:
    """Number of splits k such that (49 + 3k) / 196 = rho."""
    return (rho * 4 * N_REGIONS - N_REGIONS) / 3


assert GRID_COARSE * GRID_COARSE == N_REGIONS
