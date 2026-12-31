"""Calibrate token and arithmetic budgets from eligible fitting examples only."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple, TypedDict

import numpy as np
import torch
from torch import Tensor

from .common import autocast
from .policy import SplitPolicy
from .splitv_policy import SplitVPolicy, actions_to_valid, policy_inputs
from .study_data import Item, Protocol, centre_loader, partitions
from .video_data import Normalizer
from .video_tokens import n_tokens, rlt_diff
from .video_vit import N_COARSE, N_FULL, N_REGIONS, MixedVideoViT, gflops

UCF_TAUS = (0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0.025)
SS_FRACTIONS = (0.25, 0.4, 0.6, 0.8)
Inputs = dict[str, Tensor]


class Budget(TypedDict):
    tau: float
    fraction: float
    k: int
    gflops: float


class Knob(TypedDict):
    mu: float
    fraction: float
    gflops: float


class Calibration(NamedTuple):
    items: list[Item]
    grid: list[Budget]
    inputs: dict[int, Inputs]


def coarse_gflops(layers: int) -> float:
    return 2 * N_COARSE * layers * (12 * 384**2 + 2 * N_REGIONS * 384) / 1e9


def policy_gflops(width: int, layers: int) -> float:
    """Projection, scalar and head MLPs, spatial encoder including attention, and GRU. Two FLOPs/MAC."""
    mac: int = (3 * 384 + 8 + 2 * N_REGIONS) * width + 16 * width**2
    return coarse_gflops(layers) + 2 * N_COARSE * mac / 1e9


def frame_gflops(policy: SplitPolicy, layers: int) -> float:
    """One parent query and four child keys and values per region, including the per-cell classifier."""
    if not isinstance(policy.context, torch.nn.Identity):
        raise ValueError("Per-frame cost assumes no subsequent context blocks")
    d: int = policy.cross.embed_dim
    mac: int = 5 * 384 * d + 10 * d**2 + 8 * d + 2 * d**2 + d
    return coarse_gflops(layers) + 2 * N_COARSE * mac / 1e9


def calibration_items(root: Path, protocol: Protocol, count: int) -> list[Item]:
    train, _ = partitions(root, protocol)
    if count > len(train) or count < 1:
        raise ValueError(f"Cannot select {count} fitting clips from {len(train)}")
    return [train[i] for i in np.random.default_rng(0).permutation(len(train))[:count]]


def thresholds(scores: Tensor, protocol: Protocol) -> tuple[float, ...]:
    if protocol.corpus in ("ucf101", "hmdb51"):
        return UCF_TAUS
    # The infinite first slot must always be kept. All four quantiles lie in the other seven slots.
    sorted_scores: Tensor = scores.reshape(-1).sort().values
    return tuple(float(sorted_scores[round((1 - f) * len(sorted_scores)) - 1]) for f in SS_FRACTIONS)


def targets(scores: Tensor, protocol: Protocol, classes: int) -> list[Budget]:
    grid: list[Budget] = []
    for tau in thresholds(scores, protocol):
        lengths: Tensor = (scores > tau).flatten(1).sum(1)
        fraction: float = float(lengths.double().mean()) / N_FULL
        k: int = max(0, min(N_REGIONS, round((fraction * N_FULL - N_COARSE) / 24)))
        grid.append(Budget(tau=tau, fraction=fraction, k=k,
                           gflops=float(gflops(lengths, num_classes=classes).mean())))
    return grid


@torch.no_grad()
def prepare(model: MixedVideoViT, root: Path, protocol: Protocol, layers: set[int], count: int,
            workers: int, device: torch.device) -> Calibration:
    items: list[Item] = calibration_items(root, protocol, count)
    norm = Normalizer(device)
    cached: dict[int, list[Inputs]] = {n: [] for n in layers}
    scores: list[Tensor] = []
    for clips, _ in centre_loader(items, protocol, 16, workers):
        x, _ = norm(clips)
        scores.append(rlt_diff(x).cpu())
        with autocast(device, True):
            emb = model.embed(x)
            for n in layers:
                cached[n].append(policy_inputs(model, emb, x, n))
    inputs: dict[int, Inputs] = {n: {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
                                  for n, batches in cached.items()}
    return Calibration(items, targets(torch.cat(scores), protocol, model.head.out_features), inputs)


def counts(policy: SplitVPolicy, features: Inputs, mus: Tensor) -> Tensor:
    """Batched bisection. A policy decision can depend only on its own clip and its cost knob."""
    size: int = features["parent"].shape[0]
    chunk: int = max(1, 256 // len(mus))
    rows: list[Tensor] = []
    for first in range(0, size, chunk):
        b: int = min(chunk, size - first)
        inp: Inputs = {k: v[first:first+b].repeat((len(mus),) + (1,) * (v.ndim - 1))
                       for k, v in features.items()}
        actions: Tensor = policy(inp, mode="mode", mu=mus.float().repeat_interleave(b))[1]
        rows.append(n_tokens(actions_to_valid(actions)).reshape(len(mus), b))
    return torch.cat(rows, dim=1)


@torch.no_grad()
def calibrate(policy: SplitVPolicy, layers: int, cache: Calibration, classes: int,
              cost_grid: list[float]) -> list[Knob]:
    """Fit one knob per threshold, followed by optional equal-compute targets. Report achieved costs too."""
    if policy.rho_set:
        raise ValueError("The fixed-rho comparison requires an unconditioned policy")
    features: Inputs = cache.inputs[layers]
    device: torch.device = features["parent"].device
    n: int = len(cache.grid)
    selection: float = policy_gflops(policy.d, layers)
    targets_all = torch.tensor([row["fraction"] for row in cache.grid] + cost_grid,
                               device=device, dtype=torch.double)
    lo, hi = torch.full_like(targets_all, -20), torch.full_like(targets_all, 20)
    for _ in range(30):
        mid: Tensor = (lo + hi) / 2
        length: Tensor = counts(policy, features, mid)
        frac: Tensor = length[:n].double().mean(1) / N_FULL
        arithmetic: Tensor = gflops(length[n:], num_classes=classes).mean(1) + selection
        above: Tensor = torch.cat((frac, arithmetic)) > targets_all
        lo, hi = torch.where(above, mid, lo), torch.where(above, hi, mid)
    mu: Tensor = (lo + hi) / 2
    actual: Tensor = counts(policy, features, mu)
    fractions: Tensor = actual.double().mean(1) / N_FULL
    costs: Tensor = gflops(actual, num_classes=classes).mean(1) + selection
    return [Knob(mu=m, fraction=f, gflops=g) for m, f, g in zip(mu.tolist(), fractions.tolist(), costs.tolist())]
