"""One-view development or final evaluation with a fixed training-only budget correspondence."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from .budgets import Budget, Knob, calibrate, frame_gflops, policy_gflops, prepare
from .common import autocast, log_memory, seed_all
from .policy import SplitPolicy
from .splitv_policy import SplitVPolicy, actions_to_valid, load_splitv, policy_inputs
from .study_data import (SSV2_HF, Protocol, centre_loader, checkpoint_protocol, evaluation_items, subset,
                         validate_protocol)
from .train_video import load_video_backbone
from .train_video_policy import load_video_policy, video_policy_logits
from .video_data import Normalizer
from .video_tokens import _per_slot_topk, from_actions, n_tokens, rlt, uniform
from .video_vit import N_FULL, MixedVideoViT, gflops

Embeddings = tuple[Tensor, Tensor]
Temporal = dict[str, tuple[SplitVPolicy, int]]
Spatial = dict[str, tuple[SplitPolicy, int]]


class Sweep(NamedTuple):
    grid: list[Budget]
    temporal: Temporal
    spatial: Spatial
    knobs: dict[str, list[Knob]]


def mask_stream(sweep: Sweep, model: MixedVideoViT, x: Tensor, emb: Embeddings) -> Iterator[tuple[str, Tensor]]:
    yield "full", uniform(len(x), True, x.device)
    for i, budget in enumerate(sweep.grid):
        yield f"rlt/t{i}", rlt(x, budget["tau"])
    for name, (frame, layers) in sweep.spatial.items():
        z: Tensor = video_policy_logits(frame, model, emb, layers).float()
        for i, budget in enumerate(sweep.grid):
            yield f"{name}/t{i}", from_actions(_per_slot_topk(z, budget["k"]))
    for name, (policy, layers) in sweep.temporal.items():
        inp: dict[str, Tensor] = policy_inputs(model, emb, x, layers)
        n: int = len(sweep.grid)
        for i, knob in enumerate(sweep.knobs[name]):
            token: str = f"t{i}" if i < n else f"g{i-n}"
            yield f"{name}/{token}", actions_to_valid(policy(inp, mode="mode", mu=knob["mu"])[1])


def evaluate(model: MixedVideoViT, sweep: Sweep, args: argparse.Namespace, protocol: Protocol,
             device: torch.device, calibration: list[str]) -> dict[str, np.ndarray]:
    items = subset(evaluation_items(args.data, protocol, args.phase), args.limit)
    ids: list[str] = [Path(p).stem for p, _ in items]
    if len(set(ids)) != len(ids) or (args.phase != "fit" and set(ids).intersection(calibration)):
        raise ValueError("Duplicate example or calibration leakage detected")
    norm = Normalizer(device)
    arrays: dict[str, list[Tensor]] = defaultdict(list)
    loader = centre_loader(items, protocol, args.bs, args.workers)
    for batch, (clips, y) in enumerate(loader):
        x, _ = norm(clips)
        arrays["labels"].append(y)
        with autocast(device, True):
            emb = model.embed(x)
            for key, mask in mask_stream(sweep, model, x, emb):
                logits: Tensor = model(x, mask, emb).float()
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(f"Nonfinite predictions for {key} on batch {batch}")
                arrays[key + "__pred"].append(logits.argmax(1).short().cpu())
                arrays[key + "__tokens"].append(n_tokens(mask).short().cpu())
        if (batch + 1) % 20 == 0:
            print(json.dumps({"batch": batch + 1, "batches": len(loader)}), flush=True)
    data: dict[str, np.ndarray] = {k: torch.cat(v).numpy() for k, v in arrays.items()}
    return {"ids": np.asarray(ids), **data, **{k.removesuffix("__pred") + "__correct": v == data["labels"]
                                             for k, v in data.items() if k.endswith("__pred")}}


def summary(data: dict[str, np.ndarray], classes: int, costs: dict[str, float]) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    for k, lengths in data.items():
        if k.endswith("__tokens"):
            name: str = k.removesuffix("__tokens")
            selection: float = costs[name.split("/")[0]]
            rows[name] = {"accuracy": float(data[name + "__correct"].mean()), "tokens": float(lengths.mean()),
                          "reduction": 1 - float(lengths.mean()) / N_FULL,
                          "gflops": float(gflops(lengths, num_classes=classes).mean()) + selection}
    return rows


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    seed_all(0)
    device = torch.device("cuda")
    dest: Path = args.output
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.with_suffix(".json").exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(f"Use a fresh output prefix instead of {dest}")
    if args.pretrained_ssv2:
        if args.phase != "dev" or args.splitv or args.perframe or args.compute:
            raise ValueError("Pretrained SSv2 check is limited to all tokens on the development split")
        protocol = Protocol("ssv2", 1, 4, True, 1.0)
        model = MixedVideoViT(174, SSV2_HF, pretrained=True, pool="coverage").to(device).eval()
    else:
        protocol = checkpoint_protocol(args.backbone)
        model = load_video_backbone(args.backbone, device)
    if args.holdout and not protocol.holdout:
        raise ValueError("Development protocol requires a backbone trained without the held-out clips")
    if args.phase == "final" and (args.limit or protocol.fraction != 1.0 or args.compute):
        raise ValueError("Final evaluation requires full training, all final examples and locked token points")
    classes: int = model.head.out_features
    temporal: Temporal = {}
    spatial: Spatial = {}
    costs: dict[str, float] = {"full": 0., "rlt": 0.}
    params: dict[str, int] = {}
    for path in args.splitv + args.perframe:
        validate_protocol(path, protocol)
        if path.stem in costs:
            raise ValueError(f"Ambiguous checkpoint name {path}")
        if path in args.splitv:
            pol, layers, _ = load_splitv(path, model.dim, device)
            temporal[path.stem] = (pol, layers)
            costs[path.stem] = policy_gflops(pol.d, layers)
        else:
            pol, layers, _ = load_video_policy(path, model.dim, device)
            spatial[path.stem] = (pol, layers)
            costs[path.stem] = frame_gflops(pol, layers)
        params[path.stem] = sum(p.numel() for p in pol.parameters())
    knobs: dict[str, list[Knob]] = {}
    calibration: list[str] = []
    grid: list[Budget] = []
    cost_grid: list[float] = []
    if not args.pretrained_ssv2:
        cache = prepare(model, args.data, protocol, {n for _, n in temporal.values()},
                        args.calib_clips, args.workers, device)
        calibration = [Path(p).stem for p, _ in cache.items]
        grid = cache.grid
        cost_grid = [b["gflops"] for b in grid] if args.compute else []
        for name, (p, layers) in temporal.items():
            knobs[name] = calibrate(p, layers, cache, classes, cost_grid)
            print(json.dumps({"policy": name, "train_calibration": knobs[name]}), flush=True)
        del cache
    data = evaluate(model, Sweep(grid, temporal, spatial, knobs), args, protocol, device, calibration)
    result: dict = {"protocol": protocol._asdict(), "phase": args.phase, "n": len(data["ids"]),
                    "parameters": params, "selection_gflops": costs, "calibration_ids": calibration,
                    "grid": grid, "compute_targets": cost_grid, "knobs": knobs,
                    "settings": summary(data, classes, costs)}
    np.savez_compressed(dest.with_suffix(".npz"), **data)
    dest.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"output": str(dest), "n": result["n"], "full": result["settings"]["full"]}))
    log_memory(device)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--backbone", type=Path)
    source.add_argument("--pretrained-ssv2", action="store_true")
    ap.add_argument("--phase", required=True, choices=("fit", "dev", "final"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--calib-clips", type=int, default=512)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--perframe", type=Path, nargs="+", default=[])
    ap.add_argument("--splitv", type=Path, nargs="+", default=[])
    ap.add_argument("--compute", action="store_true", help="Also match total analytical RLT GFLOPs on fitting clips")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
