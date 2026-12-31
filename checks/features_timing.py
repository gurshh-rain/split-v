"""Randomized, paired RTX 5070 timings and an independent replay check for the optimized selector."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from splitv.budgets import UCF_TAUS
from splitv.common import autocast
from splitv.cuda_benchmark import Method, trial, utilization
from splitv.study_data import subset
from splitv.video_data import Normalizer
from splitv.video_tokens import n_tokens

from .features_accuracy import action_counts, grid, identified
from .features_gate import Frozen, locked
from .features_profile import OUT
from .job import digest
from .parallel import BATCHES, DEVICE, final_items
from .parallel_identity import schedule
from .parallel_timing import direct, observe_load
from .series import SEEDS, completed


def cohort(frozen: Frozen) -> tuple[Tensor, Tensor, list[str]]:
    protocol = frozen.study.protocol
    items = subset(final_items(protocol), 512)
    expected = [Path(p).stem for p in schedule(items, protocol, 16)]
    batches = list(identified(items, protocol, 16))
    ids = [name for _, _, names in batches for name in names]
    labels = torch.cat([y for _, y, _ in batches])
    if ids != expected or labels.tolist() != [y for _, y in items]:
        raise ValueError("Timing loader did not return the requested clips in order")
    return torch.cat([x for x, _, _ in batches]), labels, ids


def audit(frozen: Frozen, frames: Tensor, ids: list[str], bs: int) -> None:
    """Recreate masks outside all timers on the same clips, grouped exactly as in measurement."""
    methods = grid(frozen, bs)
    norm = Normalizer(DEVICE)
    counts: list[Tensor] = []
    lengths: list[Tensor] = []
    choices: list[Tensor] = []
    for part in frames.split(bs):
        x = norm(part)[0]
        with autocast(DEVICE, True):
            emb = frozen.study.model.embed(x)
            masks = {m.key: m.selector(x, emb) for m in methods}
            counts.append(action_counts(masks).cpu())
            lengths.append(torch.stack([n_tokens(v) for v in masks.values()]).cpu())
            cells = torch.stack([masks[m.key].sum(-1, dtype=torch.uint8) for m in methods
                                 if not m.key.startswith("rlt_")])
            if (cells[:, :, 0] == 0).any():
                raise ValueError("REUSE in slot zero")
            choices.append(cells.cpu())
    changed = torch.stack(counts).sum(0)
    with (OUT / f"decisions_{bs}.npz").open("xb") as f:
        np.savez_compressed(f, ids=ids, keys=[m.key for m in methods], changed_actions=changed.numpy(),
                            lengths=torch.cat(lengths, 1).numpy(),
                            cell_keys=[m.key for m in methods if not m.key.startswith("rlt_")],
                            cell_tokens=torch.cat(choices, 1).numpy())
    print(json.dumps({"audited_batch": bs, "changed_cells": int(changed.sum())}))


def order(methods: list[Method], repeat: int, bs: int) -> list[Method]:
    """Randomized near-neighbor pairs within seed and target. Interleave the deterministic RLT control."""
    rng = random.Random(5070 + 100 * repeat + bs)
    lookup = {m.key: m for m in methods}
    targets = list(UCF_TAUS) if repeat < 3 else [0.4]
    rng.shuffle(targets)
    schedule: list[Method] = []
    for t in targets:
        seeds = list(SEEDS)
        rng.shuffle(seeds)
        block: list[Method] = []
        for seed in seeds:
            pair = [lookup[f"{k}_{seed}_{t}"] for k in ("optimized", "parallel")]
            rng.shuffle(pair)
            block.extend(pair)
        block.insert(rng.randrange(len(block) + 1), lookup[f"rlt_0_{t}"])
        schedule.extend(block)
    return schedule


@torch.no_grad()
def main() -> None:
    record = completed("features/accuracy")
    for path in ("splitv/fast_features.py", "checks/features_accuracy.py", "checks/features_gate.py"):
        if record["source_sha256"][path] != digest(Path(path)):
            raise ValueError(f"Code changed since full-set evaluation: {path}")
    print(json.dumps({"benchmark_pid": os.getpid()}))
    start = time.perf_counter()
    frozen = locked(BATCHES)
    torch.cuda.synchronize()
    print(json.dumps({"setup_s_including_model_and_audits": time.perf_counter() - start,
                      "allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved()}))
    pixels, labels, ids = cohort(frozen)
    for bs in BATCHES:
        audit(frozen, pixels[64:], ids[64:], bs)
    directory = OUT / "timing"
    directory.mkdir()
    model = frozen.study.model
    with observe_load(OUT / "engine.csv"), utilization() as read:
        for repeat in range(5):
            sizes = list(BATCHES)
            random.Random(5070 + repeat).shuffle(sizes)
            for bs in sizes:
                offset = 64 - 2 * bs
                for method in order(grid(frozen, bs), repeat, bs):
                    begin = time.time_ns()
                    result = trial(model, pixels[offset:], labels[offset:], method, "packed", bs, repeat, read)
                    end = time.time_ns()
                    if result["n"] != 448:
                        raise ValueError(f"Wrong measured size for {method.key} at {bs}")
                    row = {**result, "warmup_ids": ids[offset:64], "ids": ids[64:], "start_ns": begin, "end_ns": end}
                    if method.key.endswith("_0.4"):
                        row["direct"] = direct(model, pixels[offset:], method, bs)
                        row["direct_end_ns"] = time.time_ns()
                    with (directory / f"{bs}_{repeat}_{method.key}.json").open("x", encoding="utf-8") as f:
                        json.dump(row, f, allow_nan=False)
                    print(json.dumps({k: result[k] for k in ("bs", "trial", "method", "ms_clip", "gpu_pct")}))


if __name__ == "__main__":
    main()
