"""Fit-only selector ablation. Include all feature work, copying, inference and mask construction."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from pathlib import Path
from statistics import median

import torch
from torch import Tensor

from splitv.budgets import calibration_items
from splitv.common import autocast
from splitv.cuda_benchmark import Emb, Selector, stamp, threshold
from splitv.fast_features import Replay, context, cosine, eager, log_changes, replay
from splitv.heuristics import cosine_dissimilarity
from splitv.splitv_policy import actions_to_valid
from splitv.video_data import Normalizer
from splitv.video_tokens import rlt_diff

from .features_gate import Frozen, locked
from .features_profile import OUT
from .parallel import BATCHES, DEVICE, decoded, parallel_selector
from .parallel_timing import observe_load
from .series import SEEDS


def partial_selector(state: Replay, price: float, parent: Callable[[Tensor], Tensor],
                     dissimilarity: Callable[[Tensor, Tensor], Tensor]) -> Selector:
    def select(x: Tensor, emb: Emb) -> Tensor:
        coarse, fine = emb
        inp = {"parent": parent(coarse), "cos": dissimilarity(coarse, fine), "diff": log_changes(rlt_diff(x))}
        return actions_to_valid(state.policy.parallel_mode(inp, price)[1])
    return select


def variants(frozen: Frozen, bs: int, seed: int) -> dict[str, Selector]:
    state = frozen.states[bs][seed]
    model = state.model
    price = frozen.study.memoryless[seed].prices[0.4]

    def baseline_cos(coarse: Tensor, fine: Tensor) -> Tensor:
        return cosine_dissimilarity(coarse.flatten(0, 1), fine.flatten(0, 1)).view(*coarse.shape[:3])

    def faster_cos(coarse: Tensor, fine: Tensor) -> Tensor:
        return cosine(state.kernel, coarse.contiguous(), fine)

    def faster_parent(coarse: Tensor) -> Tensor:
        return context(model, state.weights, coarse.contiguous())

    return {"parallel": parallel_selector(model, state.policy, 1, price),
            "coarse_only": partial_selector(state, price, faster_parent, baseline_cos),
            "cosine_only": partial_selector(state, price, lambda c: model.coarse_context(c, 1), faster_cos),
            "both_eager": eager(model, state.weights, state.kernel, state.policy, price),
            "optimized": replay(state, price), "rlt": threshold(0.4)}


def times(select: Selector, inputs: list[tuple[Tensor, Emb]]) -> list[float]:
    for _ in range(2):
        select(*inputs[0])
    runs: list[float] = []
    for x, emb in inputs:
        start = stamp()
        mask = select(x, emb)
        runs.append(stamp() - start)
        del mask
    return runs


@torch.no_grad()
def main() -> None:
    frozen = locked(BATCHES)
    data = frozen.study
    items = calibration_items(Path("data"), data.protocol, 736)[672:]
    frames, _ = decoded(items, data.protocol)
    norm = Normalizer(DEVICE)
    output = OUT / "selector_repeats.jsonl"
    with output.open("x", encoding="utf-8") as f, observe_load(OUT / "ablation_engine.csv"), autocast(DEVICE, True):
        for bs in BATCHES:
            xs = [norm(part)[0] for part in frames.split(bs)]
            inputs = [(x, data.model.embed(x)) for x in xs]
            for seed in SEEDS:
                methods = variants(frozen, bs, seed)
                values: dict[str, list[float]] = {name: [] for name in methods}
                for x, emb in inputs:
                    expected = methods["parallel"](x, emb)
                    for name, select in methods.items():
                        if name != "rlt" and not torch.equal(select(x, emb), expected):
                            raise ValueError(f"Check {name}, batch {bs}, seed {seed}")
                for repeat in range(5):
                    order = list(methods)
                    random.Random(5070 + repeat + 5 * seed + 100 * bs).shuffle(order)
                    for name in order:
                        t0 = time.time_ns()
                        durations = times(methods[name], inputs)
                        t1 = time.time_ns()
                        ms = 1000 * sum(durations) / len(items)
                        values[name].append(ms)
                        row = {"bs": bs, "seed": seed, "repeat": repeat, "name": name, "start_ns": t0,
                               "end_ns": t1, "ms_clip": ms, "batch_s": durations, "ids": [Path(p).stem for p, _ in items]}
                        print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print(json.dumps({"bs": bs, "seed": seed, "median_ms": {k: median(v) for k, v in values.items()}}))
            del inputs, xs


if __name__ == "__main__":
    main()
