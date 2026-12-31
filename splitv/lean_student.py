"""Two feedforward policy heads for training-only distillation and fixed-budget routing."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .splitv_policy import TOKENS
from .video_vit import N_REGIONS, SLOTS

WIDTH = 32
ROUTE_MIN = 0.73


class Student(nn.Module):
    """A local spatial network and a motion-only route that never requests parent embeddings."""

    def __init__(self) -> None:
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, WIDTH))
        self.change = nn.Linear(WIDTH, WIDTH)
        self.scores = nn.Linear(5, WIDTH)
        self.local = nn.Conv2d(WIDTH, WIDTH, 3, padding=1, groups=WIDTH)
        self.gates = nn.Linear(WIDTH, 2 * WIDTH)
        self.out = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3))
        self.motion = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 2))
        self.position = nn.Parameter(torch.zeros(1, SLOTS, 1, WIDTH))
        self.bias = nn.Parameter(torch.zeros(1, SLOTS, 1, 2))
        first = torch.arange(SLOTS).view(1, SLOTS, 1, 1) == 0
        self.register_buffer("forbidden", first & (torch.arange(3) == 0))
        self.register_buffer("cost", torch.tensor(TOKENS))

    def forward(self, parent: Tensor, cosine: Tensor, diff: Tensor) -> Tensor:
        with torch.autocast("cuda", enabled=False):
            z = self.project(parent.float())
            delta = z - torch.cat([z[:, :1], z[:, :-1]], 1)
            h = z + self.change(delta) + self.position + self.scores(torch.cat([cosine[..., None], diff], -1))
            spatial = h.reshape(-1, 7, 7, WIDTH).permute(0, 3, 1, 2)
            context = self.local(spatial).permute(0, 2, 3, 1).reshape_as(h)
            a, b = self.gates(h + context).chunk(2, -1)
            return self.out(h + a * F.silu(b)).masked_fill(self.forbidden, -1.e4)

    def cheap(self, diff: Tensor) -> Tensor:
        with torch.autocast("cuda", enabled=False):
            raw = self.motion(diff) + self.bias
            never = raw.new_full((len(raw), SLOTS, N_REGIONS, 1), -1.e4)
            return torch.cat([raw[..., :1], never, raw[..., 1:]], -1).masked_fill(self.forbidden, -1.e4)


def actions(logits: Tensor, cost: Tensor, mu: Tensor) -> Tensor:
    return (logits - cost * mu.reshape(-1, 1, 1, 1)).argmax(-1)


@torch.no_grad()
def calibrate(logits: Tensor, cost: Tensor, fractions: tuple[float, ...]) -> tuple[list[float], list[float]]:
    """Find prices by monotone bisection on the 512 training-only calibration clips."""
    target = logits.new_tensor(fractions)
    lo = torch.full_like(target, -64.)
    hi = torch.full_like(target, 64.)

    def actual(price: Tensor) -> Tensor:
        scores = logits.unsqueeze(0) - cost * price[:, None, None, None, None]
        return cost[scores.argmax(-1)].mean((1, 2, 3)) / 4

    for _ in range(27):
        mid = (lo + hi) / 2
        above = actual(mid) > target
        lo, hi = torch.where(above, mid, lo), torch.where(above, hi, mid)
    price = (lo + hi) / 2
    achieved = actual(price)
    if not torch.isfinite(achieved).all() or (achieved - target).abs().max() > 0.003:
        raise ValueError(f"Calibration outside 0.3 percentage points: {achieved}, targets={fractions}")
    return price.tolist(), achieved.tolist()
