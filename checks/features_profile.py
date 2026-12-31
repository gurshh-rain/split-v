"""Training-only profiling. Freeze the implementation before any new test comparisons."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path
from statistics import median

import torch
from torch import Tensor

from splitv.budgets import calibration_items
from splitv.common import autocast
from splitv.cuda_benchmark import stamp, threshold
from splitv.fast_features import compile_cosine, context, cosine, eager, features, freeze, prepare, replay
from splitv.heuristics import cosine_dissimilarity
from splitv.splitv_policy import policy_inputs
from splitv.video_data import Normalizer
from splitv.video_tokens import rlt_diff

from .job import ROOT
from .parallel import BATCHES, DEVICE, checked_study, decoded, parallel_selector

OUT = ROOT / "features"


def measure(tasks: dict[str, Callable[[], object]], bs: int) -> dict[str, list[float]]:
    values: dict[str, list[float]] = {k: [] for k in tasks}
    for i in range(42):
        order = list(tasks)
        random.Random(5070 + i).shuffle(order)
        for name in order:
            start = stamp()
            result = tasks[name]()
            elapsed = (stamp() - start) * 1000 / bs
            del result
            if i >= 12:
                values[name].append(elapsed)
    return values


@torch.no_grad()
def main() -> None:
    data = checked_study()
    model = data.model
    ck = data.memoryless[0]
    kernel = compile_cosine()
    weights = freeze(model)
    items = calibration_items(Path("data"), data.protocol, 64)[32:]
    frames, _ = decoded(items, data.protocol)
    norm = Normalizer(DEVICE)
    results: dict[int, dict[str, list[float]]] = {}
    for bs in BATCHES:
        state = prepare(model, weights, kernel, ck.policy, bs)
        price = ck.prices[0.4]
        orig = parallel_selector(model, ck.policy, 1, price)
        fast = eager(model, weights, kernel, ck.policy, price)
        graph = replay(state, price)
        x = norm(frames[:bs])[0]
        with autocast(DEVICE, True):
            emb = model.embed(x)
            coarse: Tensor = emb[0].contiguous()
            raw = policy_inputs(model, emb, x, 1)
            new = features(model, weights, kernel, x, emb)
            print(json.dumps({"bs": bs, "error": {k: float((v - raw[k]).abs().max()) for k, v in new.items()},
                              "eager_changed": int((fast(x, emb) != orig(x, emb)).sum()),
                              "graph_changed": int((graph(x, emb) != orig(x, emb)).sum())}))
            tasks: dict[str, Callable[[], object]] = {
                "coarse": lambda: model.coarse_context(emb[0], 1),
                "coarse_contiguous": lambda: model.coarse_context(emb[0].contiguous(), 1),
                "coarse_opt": lambda: context(model, weights, emb[0].contiguous()),
                "cosine": lambda: cosine_dissimilarity(emb[0].flatten(0, 1), emb[1].flatten(0, 1)),
                "cosine_opt": lambda: cosine(kernel, coarse, emb[1]),
                "diff": lambda: rlt_diff(x),
                "inputs": lambda: policy_inputs(model, emb, x, 1),
                "inputs_opt": lambda: features(model, weights, kernel, x, emb),
                "parallel": lambda: orig(x, emb),
                "eager": lambda: fast(x, emb),
                "replay": lambda: graph(x, emb),
                "rlt": lambda: threshold(0.4)(x, emb)}
            values = measure(tasks, bs)
            results[bs] = values
            print(json.dumps({"bs": bs, "median_ms": {k: round(median(v), 5) for k, v in values.items()}}))
    with (OUT / "fit_profile.json").open("x", encoding="utf-8") as f:
        json.dump({"fit_ids": [Path(p).stem for p, _ in items], "ms": results}, f, allow_nan=False)


if __name__ == "__main__":
    main()
