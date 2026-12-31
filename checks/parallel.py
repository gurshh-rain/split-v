"""Locked UCF101 split-1 study of parallel memoryless inference on the RTX 5070."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from splitv.budgets import UCF_TAUS, policy_gflops
from splitv.common import seed_all
from splitv.cuda_benchmark import POLICY, Emb, Method, Selector, split_selector, successful_check, threshold
from splitv.splitv_policy import SplitVPolicy, actions_to_valid, load_splitv, policy_inputs
from splitv.study_data import Item, Protocol, centre_loader, checkpoint_protocol, evaluation_items
from splitv.train_video import load_video_backbone
from splitv.video_vit import N_COARSE, MixedVideoViT

from .job import ROOT, digest
from .series import ORIG, SEEDS, completed
from .timing import ORIGINAL, PARITY, verify_original, verify_parity

OUT = ROOT / "parallel"
BATCHES = (8, 1, 32)
TARGETS = ("0.2285", "0.2848", "0.3698", "0.5093", "0.6291", "0.7358", "0.8277")
DEVICE = torch.device("cuda")


class Checkpoint(NamedTuple):
    name: str
    policy: SplitVPolicy
    depth: int
    prices: dict[float, float]


class Study(NamedTuple):
    protocol: Protocol
    model: MixedVideoViT
    original: list[Checkpoint]
    memoryless: list[Checkpoint]


def policies(stem: str, settings: str) -> list[Checkpoint]:
    knobs: dict[str, dict[str, float]] = json.loads((ORIG / settings).read_bytes())["splitv_mu"]
    group: list[Checkpoint] = []
    for seed in SEEDS:
        name = stem + (f"_s{seed}" if seed else "")
        policy, depth, rho = load_splitv(ORIG / f"{name}.pt", 384, DEVICE)
        if (policy.memory != (stem == POLICY) or not policy.reuse or depth != 1 or rho != 0.4
                or set(knobs[name]) != set(TARGETS)):
            raise ValueError(f"Unexpected policy or calibration in {name}")
        prices = {t: knobs[name][f] for t, f in zip(UCF_TAUS, TARGETS, strict=True)}
        group.append(Checkpoint(name, policy, depth, prices))
    return group


def study() -> Study:
    verify_original()
    verify_parity()
    successful_check(PARITY)
    seed_all(0)
    protocol = checkpoint_protocol(ORIGINAL)
    if protocol.corpus != "ucf101" or protocol.split != 1 or protocol.holdout:
        raise ValueError(f"Unexpected protocol {protocol}")
    print(json.dumps({"device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                      "cuda": torch.version.cuda, "protocol": protocol._asdict()}))
    return Study(protocol, load_video_backbone(ORIGINAL, DEVICE), policies(POLICY, "eval_phase4_seeds.json"),
                 policies(POLICY + "_nomem", "eval_phase6_ablation.json"))


def checked_study() -> Study:
    meta = completed("parallel/check")
    for source, sha in meta["source_sha256"].items():
        if (source.startswith("splitv/") or source in {"checks/parallel.py", "checks/parallel_check.py"}) and (
                digest(Path(source)) != sha):
            raise RuntimeError(f"Source changed after parity check: {source}")
    if not json.loads((OUT / "parity.json").read_bytes())["passed"]:
        raise RuntimeError("Check the memoryless selector before running on evaluation videos")
    return study()


def final_items(protocol: Protocol) -> list[Item]:
    items = evaluation_items(Path("data"), protocol, "final")
    if len(items) != 3783 or len({p for p, _ in items}) != 3783:
        raise ValueError("Expected the full UCF101 split-1 test set")
    return items


def decoded(items: list[Item], protocol: Protocol) -> tuple[Tensor, Tensor]:
    batches = list(centre_loader(items, protocol, 16, 6))
    return torch.cat([x for x, _ in batches]), torch.cat([y for _, y in batches])


def parallel_selector(model: MixedVideoViT, pol: SplitVPolicy, depth: int, mu: float) -> Selector:
    def select(x: Tensor, emb: Emb) -> Tensor:
        return actions_to_valid(pol.parallel_mode(policy_inputs(model, emb, x, depth), mu)[1])
    return select


def methods(data: Study) -> list[Method]:
    grid: list[Method] = []
    for tau, fraction in zip(UCF_TAUS, TARGETS, strict=True):
        grid.append(Method(f"rlt_0_{tau}", f"rlt@tau{tau}", threshold(tau), 0.))
        for family, group, selector in (("original", data.original, split_selector),
                                        ("loop", data.memoryless, split_selector),
                                        ("parallel", data.memoryless, parallel_selector)):
            for seed, ck in enumerate(group):
                cost = policy_gflops(ck.policy.d, ck.depth)
                if not ck.policy.memory:
                    cost -= 2 * N_COARSE * 384 * ck.policy.d / 1e9  # no stale-token projection
                grid.append(Method(f"{family}_{seed}_{tau}", f"{ck.name}@r{fraction}",
                                   selector(data.model, ck.policy, ck.depth, ck.prices[tau]), cost))
    return grid
