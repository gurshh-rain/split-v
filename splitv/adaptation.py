"""Stage 3 selectors. Train-only calibration fixes the budget grid before any backbone updates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from .budgets import Budget, Knob
from .policy import SplitPolicy, video_policy_logits
from .splitv_policy import SplitVPolicy, actions_to_valid, load_splitv, policy_inputs
from .study_data import Protocol, validate_protocol
from .train_policy import load_policy
from .video_tokens import _per_slot_topk, from_actions, rlt, shuffle_actions
from .video_vit import MixedVideoViT


class Adaptation(NamedTuple):
    grid: list[Budget]
    policy: SplitVPolicy | SplitPolicy | None
    layers: int
    knobs: list[Knob]
    shuffle_rng: torch.Generator


def load_adaptation(args: argparse.Namespace, protocol: Protocol, model: MixedVideoViT,
                    device: torch.device) -> Adaptation:
    if not args.init or args.masks == "full" or not 1 <= args.freeze_blocks < len(model.blocks):
        raise ValueError("Adaptation needs --init, a compression method and a frozen feature prefix")
    meta: dict = json.loads(Path(args.budget_grid).read_text("utf-8"))
    if meta["protocol"] != protocol._asdict() or meta["phase"] not in ("dev", "fit"):
        raise ValueError(f"Invalid calibration source for {protocol}: {args.budget_grid}")
    grid: list[Budget] = meta["grid"]
    if not grid:
        raise ValueError(f"No training budgets in {args.budget_grid}")
    rng: torch.Generator = torch.Generator(device=device).manual_seed(args.seed)
    if args.masks == "rlt":
        if args.selector:
            raise ValueError("RLT uses thresholds, omit --selector")
        return Adaptation(grid, None, 0, [], rng)
    if not args.selector:
        raise ValueError(f"{args.masks} adaptation requires a policy checkpoint via --selector")
    path: Path = Path(args.selector)
    validate_protocol(path, protocol)
    if args.masks == "perframe":
        policy, layers, _ = load_policy(path, model.dim, device)
        knobs: list[Knob] = []
    else:
        policy, layers, _ = load_splitv(path, model.dim, device)
        knobs = meta["knobs"][path.stem][:len(grid)]
        if len(knobs) != len(grid):
            raise ValueError(f"Missing calibration for {path} in {args.budget_grid}")
    if layers > args.freeze_blocks:
        raise ValueError("Freeze every block used by the policy for stable inputs")
    return Adaptation(grid, policy.requires_grad_(False), layers, knobs, rng)


@torch.no_grad()
def adaptive_mask(plan: Adaptation, method: str, model: MixedVideoViT, x: Tensor,
                  emb: tuple[Tensor, Tensor], index: int) -> Tensor:
    budget: Budget = plan.grid[index]
    if method == "rlt":
        return rlt(x, budget["tau"])
    if method == "perframe" and isinstance(plan.policy, SplitPolicy):
        z: Tensor = video_policy_logits(plan.policy, model, emb, plan.layers)
        return from_actions(_per_slot_topk(z.float(), budget["k"]))
    if method in ("random", "splitv") and isinstance(plan.policy, SplitVPolicy):
        inp: dict[str, Tensor] = policy_inputs(model, emb, x, plan.layers)
        actions: Tensor = plan.policy(inp, mode="mode", mu=plan.knobs[index]["mu"])[1]
        if method == "random":
            actions = shuffle_actions(actions, plan.shuffle_rng)
        return actions_to_valid(actions)
    raise ValueError(f"Method {method} is incompatible with the loaded selector")
