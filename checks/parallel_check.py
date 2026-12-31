"""Check decision parity and profile feature extraction separately on fitting clips."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path
from statistics import median

import torch
from torch import Tensor

from splitv.budgets import Inputs, UCF_TAUS, calibration_items
from splitv.common import autocast
from splitv.cuda_benchmark import Emb, stamp
from splitv.packed import forward_packed, pack
from splitv.splitv_policy import REUSE, actions_to_valid, policy_inputs
from splitv.video_data import Normalizer

from .parallel import BATCHES, DEVICE, OUT, Study, decoded, study
from .series import SEEDS


def compare(data: Study, emb: Emb, inp: Inputs, seed: int) -> dict[str, float | int]:
    ck = data.memoryless[seed]
    b = len(emb[0])
    max_error = 0.
    for tau in UCF_TAUS:
        price = ck.prices[tau]
        ref, a = ck.policy(inp, mu=price)
        logits, z = ck.policy.parallel_mode(inp, price)
        torch.testing.assert_close(logits, ref, atol=1e-4, rtol=1e-5)
        error = (ref - logits).abs().masked_fill(torch.isneginf(ref), 0)
        max_error = max(max_error, float(error.max()))
        if (a != z).any() or (z[:, 0] == REUSE).any() or not logits[:, 0, :, REUSE].isneginf().all():
            raise ValueError(f"Action or first-slot mismatch, batch={b} seed={seed} tau={tau}")
        left, right = actions_to_valid(a), actions_to_valid(z)
        if not torch.equal(left, right):
            raise ValueError(f"Different token masks, batch={b} seed={seed} tau={tau}")
        if tau == 0.4:
            p = forward_packed(data.model, pack(*emb, left)).argmax(1)
            q = forward_packed(data.model, pack(*emb, right)).argmax(1)
            if not torch.equal(p, q):
                raise ValueError(f"Different predictions, batch={b} seed={seed}")
    # Changing one slot's cosine input must leave every other spatial sequence alone.
    altered = inp["cos"].clone()
    altered[0, 3] = 0.
    prices = torch.linspace(-0.1, 0.3, b, device=DEVICE)
    base, actions = ck.policy.parallel_mode(inp, prices)
    perturbed, _ = ck.policy.parallel_mode({**inp, "cos": altered}, prices)
    if not torch.equal(actions, ck.policy(inp, mu=prices)[1]):
        raise ValueError("Vector price changes decisions")
    unchanged = torch.all(base == perturbed, (-1, -2))
    if bool(unchanged[0, 3]) or int(unchanged.sum()) != unchanged.numel() - 1:
        raise ValueError(f"Check isolation of clips and slots, batch={b} seed={seed}")
    return {"bs": b, "seed": seed, "actions": z.numel() * len(UCF_TAUS),
            "max_abs_logit_error": max_error, "changed_actions": 0, "changed_masks": 0, "changed_top1_at_04": 0}


def profile(data: Study, x: Tensor, emb: Emb, inp: Inputs) -> dict[str, list[float]]:
    """Synchronized, standalone stage measurements. Do not add these to the end-to-end timings."""
    ck, full = data.memoryless[0], data.original[0]
    tasks: dict[str, Callable[[], object]] = {
        "features": lambda: policy_inputs(data.model, emb, x, ck.depth),
        "original_core": lambda: full.policy(inp, mu=full.prices[0.4]),
        "loop_core": lambda: ck.policy(inp, mu=ck.prices[0.4]),
        "parallel_core": lambda: ck.policy.parallel_mode(inp, ck.prices[0.4])}
    actions = ck.policy.parallel_mode(inp, ck.prices[0.4])[1]
    tasks["valid_mask"] = lambda: actions_to_valid(actions)
    results: dict[str, list[float]] = {key: [] for key in tasks}
    for i in range(40):
        keys = list(tasks)
        random.Random(5070 + i).shuffle(keys)
        for key in keys:
            start = stamp()
            result = tasks[key]()
            elapsed = (stamp() - start) * 1000 / len(x)
            del result
            if i >= 10:
                results[key].append(elapsed)
    return results


@torch.no_grad()
def main() -> None:
    data = study()
    items = calibration_items(Path("data"), data.protocol, 32)
    frames, _ = decoded(items, data.protocol)
    norm = Normalizer(DEVICE)
    rows: list[dict[str, float | int]] = []
    timings: dict[int, dict[str, list[float]]] = {}
    for bs in BATCHES:
        for i, part in enumerate(frames.split(bs)):
            x = norm(part)[0]
            with autocast(DEVICE, True):
                emb = data.model.embed(x)
                inp = policy_inputs(data.model, emb, x, 1)
                rows.extend(compare(data, emb, inp, seed) for seed in SEEDS)
                if i == 0:
                    timings[bs] = profile(data, x, emb, inp)
                    print(json.dumps({"bs": bs, "median_ms_clip": {k: median(v) for k, v in timings[bs].items()}}))
        print(json.dumps({"bs": bs, "checked": len(items)}))
    report = {"passed": True, "fit_ids": [Path(p).stem for p, _ in items], "checks": rows, "profile_ms_clip": timings}
    with (OUT / "parity.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
