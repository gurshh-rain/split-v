"""Apply all preselected classifiers to one pass over the same videos. Never fit a budget here."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from splitv.budgets import Budget, Knob, calibration_items
from splitv.common import autocast, log_memory, seed_all
from splitv.splitv_policy import load_splitv
from splitv.study_data import CLASSES, Protocol, centre_loader, evaluation_items, validate_protocol
from splitv.study_eval import Spatial, Sweep, Temporal, mask_stream, summary
from splitv.train_video import load_video_backbone
from splitv.train_video_policy import load_video_policy
from splitv.video_data import Normalizer
from splitv.video_tokens import n_tokens
from splitv.video_vit import MixedVideoViT

from .adapt_series import Head
from .job import digest
from .series import read


class Group(NamedTuple):
    model: MixedVideoViT
    sweep: Sweep
    names: dict[str, list[str]]


def load_group(heads: list[Head], grid: list[Budget], device: torch.device) -> Group:
    model: MixedVideoViT = load_video_backbone(heads[0].backbone, device)
    temporal: Temporal = {}
    spatial: Spatial = {}
    knobs: dict[str, list[Knob]] = {}
    aliases: dict[str, list[str]] = defaultdict(list)
    for h in heads:
        if h.method in ("full", "rlt"):
            aliases[h.method].append(h.name)
        elif h.method == "splitv" and h.policy:
            policy, layers, _ = load_splitv(h.policy, model.dim, device)
            temporal[h.name] = (policy, layers)
            knobs[h.name] = read(h.calibration)["knobs"][h.policy.stem]
            if len(knobs[h.name]) != len(grid):
                raise ValueError(f"Missing training budgets for {h.name}")
            aliases[h.name].append(h.name)
        elif h.method == "perframe" and h.policy:
            frame, layers, _ = load_video_policy(h.policy, model.dim, device)
            spatial[h.name] = (frame, layers)
            aliases[h.name].append(h.name)
        else:
            raise ValueError(f"Invalid inference head {h}")
    return Group(model, Sweep(grid, temporal, spatial, knobs), dict(aliases))


def parse_heads(lock: dict, protocol: Protocol) -> list[Head]:
    for file, expected in lock["sha256"].items():
        path: Path = Path(file)
        if digest(path) != expected:
            raise ValueError(f"Changed after calibration lock: {path}")
        if path.suffix == ".pt":
            validate_protocol(path, protocol)
    return [Head(h["name"], Path(h["backbone"]), Path(h["calibration"]),
                 Path(h["policy"]) if h["policy"] else None, h["method"]) for h in lock["heads"]]


def predict(group: Group, x: Tensor) -> dict[str, Tensor]:
    arrays: dict[str, Tensor] = {}
    emb = group.model.embed(x)
    for key, mask in mask_stream(group.sweep, group.model, x, emb):
        method, _, point = key.partition("/")
        if method not in group.names:
            continue
        logits: Tensor = group.model(x, mask, emb)
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"Invalid logits from {key} in the joint evaluation")
        pred: Tensor = logits.argmax(1).short().cpu()
        lengths: Tensor = n_tokens(mask).short().cpu()
        for alias in group.names[method]:
            name: str = f"{alias}/{point}" if point else alias
            arrays[name + "__pred"] = pred
            arrays[name + "__tokens"] = lengths
    return arrays


@torch.no_grad()
def run(lockfile: Path) -> None:
    out: Path = lockfile.parent
    if (out / "joint.npz").exists() or (out / "joint.json").exists():
        raise FileExistsError(f"Final predictions already exist under {out}")
    lock: dict = read(lockfile)
    protocol = Protocol(**lock["protocol"])
    seed_all(lock["seed"])
    device = torch.device("cuda")
    heads: list[Head] = parse_heads(lock, protocol)
    source: dict = read(heads[0].calibration)
    calibration: list[str] = source["calibration_ids"]
    root = Path("data")
    if calibration != [Path(path).stem for path, _ in calibration_items(root, protocol, 512)]:
        raise ValueError("Frozen calibration set differs from the expected training-only sample")
    grid: list[Budget] = source["grid"]
    by_backbone: dict[Path, list[Head]] = defaultdict(list)
    params: dict[str, int] = {}
    costs: dict[str, float] = {}
    for h in heads:
        by_backbone[h.backbone].append(h)
        fit: dict = read(h.calibration)
        costs[h.name] = fit["selection_gflops"][h.policy.stem] if h.policy else 0.
        if h.policy:
            params[h.name] = fit["parameters"][h.policy.stem]
    groups: list[Group] = [load_group(model_heads, grid, device) for model_heads in by_backbone.values()]
    classes: int = CLASSES[protocol.corpus]
    if any(g.model.head.out_features != classes for g in groups):
        raise ValueError(f"Expected {classes} output classes")
    items = evaluation_items(root, protocol, lock["phase"])
    ids: list[str] = [Path(path).stem for path, _ in items]
    expected: int = {("ucf101", "final"): 3783, ("ucf101", "dev"): 1584, ("hmdb51", "final"): 1530,
                     ("ssv2", "final"): 24777, ("ssv2", "dev"): 1740}[protocol.corpus, lock["phase"]]
    if (len(ids) != expected or len(set(ids)) != expected or set(ids).intersection(calibration)
            or {label for _, label in items} != set(range(classes))):
        raise ValueError(f"Incorrect sample count or calibration leakage in {lockfile}")
    norm = Normalizer(device)
    loader = centre_loader(items, protocol, lock["bs"], lock["workers"])
    tensors: dict[str, list[Tensor]] = defaultdict(list)
    for i, (clips, y) in enumerate(loader):
        tensors["labels"].append(y)
        x, _ = norm(clips)
        with autocast(device, True):
            for group in groups:
                for key, value in predict(group, x).items():
                    tensors[key].append(value)
        if (i + 1) % 20 == 0:
            print(json.dumps({"batch": i + 1, "batches": len(loader)}), flush=True)
    data: dict[str, np.ndarray] = {k: torch.cat(v).numpy() for k, v in tensors.items()}
    if any(len(v) != expected for v in data.values()):
        raise ValueError("Mismatched or incomplete predictions in joint evaluation")
    correct: dict[str, np.ndarray] = {k.removesuffix("__pred") + "__correct": a == data["labels"]
                                      for k, a in data.items() if k.endswith("__pred")}
    arrays: dict[str, np.ndarray] = {**data, **correct, "ids": np.asarray(ids)}
    settings = summary(arrays, classes, costs)
    expected_keys: set[str] = {key for h in heads for key in (
        [h.name] if h.method == "full" else [f"{h.name}/t{j}" for j in range(len(grid))])}
    if set(settings) != expected_keys:
        raise ValueError(f"Predictions disagree with locked settings: {set(settings) ^ expected_keys}")
    result: dict = {"lock_sha256": digest(lockfile), "protocol": protocol._asdict(), "phase": lock["phase"],
                    "n": expected, "parameters": params, "selection_gflops": costs, "calibration_ids": calibration,
                    "grid": grid, "compute_targets": [], "settings": settings,
                    "knobs": {k: v for g in groups for k, v in g.sweep.knobs.items()}}
    np.savez_compressed(out / "joint.npz", **arrays)
    with (out / "joint.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({"source": str(lockfile), "n": expected, "settings": len(settings)}))
    log_memory(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", required=True, type=Path)
    args = parser.parse_args()
    run(args.lock)


if __name__ == "__main__":
    main()
