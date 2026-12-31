"""Sequential implementation ablation on 64 separate fitting clips. No classifier or feature timing."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from splitv.budgets import Inputs, UCF_TAUS, calibration_items
from splitv.common import autocast
from splitv.cuda_benchmark import stamp
from splitv.splitv_policy import REUSE, SPLIT, TOKENS, SplitVPolicy, policy_inputs
from splitv.video_data import Normalizer

from .parallel import BATCHES, DEVICE, OUT, Checkpoint, checked_study, decoded
from .parallel_timing import observe_load
from .series import SEEDS, completed

Output = tuple[Tensor, Tensor]
Variant = Callable[[SplitVPolicy, Inputs, float], Output]


def slots(p: SplitVPolicy, features: Tensor, mu: float | Tensor, cost: Tensor, mask: Tensor) -> Iterator[Output]:
    """The same serial neural work for each control, including mask and price application."""
    b, s, r, d = features.shape
    h = features.new_zeros(b * r, d)
    for t in range(s):
        x = p.spatial(features[:, t])
        h = p.gru(x.reshape(b * r, d), torch.zeros_like(h))
        logits = p.head(h).view(b, r, 3)
        if t == 0:
            logits = logits.masked_fill(mask, float("-inf"))
        yield logits, (F.log_softmax(logits, -1) - mu * cost).argmax(-1)


def history(p: SplitVPolicy, inp: Inputs, mu: Tensor, cost: Tensor, mask: Tensor) -> Output:
    """Preserve all of the original history work, even though it cannot affect a no-memory decision."""
    parent = inp["parent"]
    b, _, r, _ = parent.shape
    with torch.autocast(parent.device.type, enabled=False):
        features = p._static_features(inp)
        prev = torch.zeros(b, r, dtype=torch.long, device=parent.device)
        held = torch.zeros(b, r, dtype=torch.long, device=parent.device)
        age = torch.zeros(b, r, dtype=torch.long, device=parent.device)
        src = parent[:, 0]
        logits: list[Tensor] = []
        actions: list[Tensor] = []
        for t, (z, a) in enumerate(slots(p, features, mu, cost, mask)):
            logits.append(z)
            actions.append(a)
            fresh = a != REUSE
            prev = a + 1
            held = torch.where(fresh, torch.where(a == SPLIT, 2, 1), held)
            age = torch.where(fresh, 1, age + 1)
            src = torch.where(fresh.unsqueeze(-1), parent[:, t], src)
        return torch.stack(logits, 1), torch.stack(actions, 1)


def without_history(p: SplitVPolicy, inp: Inputs, mu: float | Tensor, cost: Tensor, mask: Tensor) -> Output:
    """Identical cached serial control, minus all history initialization and updates."""
    with torch.autocast(inp["parent"].device.type, enabled=False):
        features = p._static_features(inp)
        logits: list[Tensor] = []
        actions: list[Tensor] = []
        for z, a in slots(p, features, mu, cost, mask):
            logits.append(z)
            actions.append(a)
        return torch.stack(logits, 1), torch.stack(actions, 1)


def vector(inp: Inputs, mu: float) -> Tensor:
    return torch.full((len(inp["parent"]), 1, 1), mu, device=DEVICE)


def uncached(p: SplitVPolicy, inp: Inputs, mu: float) -> Output:
    return history(p, inp, vector(inp, mu), torch.tensor(TOKENS, device=DEVICE), torch.arange(3, device=DEVICE) == REUSE)


def cached(p: SplitVPolicy, inp: Inputs, mu: float) -> Output:
    return history(p, inp, vector(inp, mu), p._action_cost, p._reuse_mask[0, 0, 0])


def trimmed(p: SplitVPolicy, inp: Inputs, mu: float) -> Output:
    return without_history(p, inp, vector(inp, mu), p._action_cost, p._reuse_mask[0, 0, 0])


def scalar(p: SplitVPolicy, inp: Inputs, mu: float) -> Output:
    return without_history(p, inp, mu, p._action_cost, p._reuse_mask[0, 0, 0])


VARIANTS: dict[str, Variant] = {"loop": lambda p, inp, mu: p(inp, mu=mu), "uncached": uncached,
                               "cached": cached, "trimmed": trimmed, "scalar": scalar,
                               "parallel": lambda p, inp, mu: p.parallel_mode(inp, mu)}


def agreement(ck: Checkpoint, inputs: list[Inputs]) -> dict[str, float]:
    """Check each intermediate against the deployed serial loop for all seven prices."""
    results: dict[str, list[Tensor]] = {v: [] for v in VARIANTS if v != "loop"}
    for inp in inputs:
        for tau in UCF_TAUS:
            ref, a = ck.policy(inp, mu=ck.prices[tau])
            for name, errors in results.items():
                variant = VARIANTS[name]
                logits, z = variant(ck.policy, inp, ck.prices[tau])
                diff = (ref - logits).abs().masked_fill(ref.isneginf() & logits.isneginf(), 0)
                errors.append(torch.stack((diff.max(), (a != z).sum())))
    maxima: dict[str, float] = {}
    for name, errors in results.items():
        observed = torch.stack(errors)
        if not torch.isfinite(observed).all() or observed[:, 0].max() > 1e-4 or observed[:, 1].sum():
            raise ValueError(f"Ablation parity failure: {ck.name}, {name}, {observed.amax(0).tolist()}")
        maxima[name] = float(observed[:, 0].max())
    return maxima


def measure(ck: Checkpoint, inputs: list[Inputs], name: str) -> list[float]:
    """Synchronized wall times, excluding two additional warm-up calls."""
    variant = VARIANTS[name]
    price = ck.prices[0.4]
    for _ in range(2):
        variant(ck.policy, inputs[0], price)
    durations: list[float] = []
    for inp in inputs:
        start = stamp()
        result = variant(ck.policy, inp, price)
        durations.append(stamp() - start)
        del result
    return durations


@torch.no_grad()
def main() -> None:
    completed("parallel/audit")
    data = checked_study()
    items = calibration_items(Path("data"), data.protocol, 608)[544:]
    frames, _ = decoded(items, data.protocol)
    norm = Normalizer(DEVICE)
    report: list[dict[str, object]] = []
    with observe_load(OUT / "ablation_engine.csv"), autocast(DEVICE, True):
        for bs in BATCHES:
            xs = [norm(batch)[0] for batch in frames.split(bs)]
            inputs = [policy_inputs(data.model, data.model.embed(x), x, 1) for x in xs]
            del xs
            for seed, ck in enumerate(data.memoryless):
                errors = agreement(ck, inputs)
                print(json.dumps({"bs": bs, "seed": seed, "max_abs_logit_errors": errors}))
                for repeat in range(5):
                    schedule = list(VARIANTS)
                    random.Random(5070 + 5 * seed + repeat).shuffle(schedule)
                    for name in schedule:
                        begin = time.time_ns()
                        durations = measure(ck, inputs, name)
                        end = time.time_ns()
                        report.append({"bs": bs, "seed": seed, "repeat": repeat, "variant": name,
                                       "start_ns": begin, "end_ns": end, "batch_s": durations,
                                       "ms_clip": 1000 * sum(durations) / len(items)})
            del inputs
    if len(report) != len(BATCHES) * len(SEEDS) * len(VARIANTS) * 5:
        raise ValueError("Incomplete implementation ablation")
    with (OUT / "ablation_trials.json").open("x", encoding="utf-8") as f:
        json.dump({"ids": [Path(p).stem for p, _ in items], "tau": 0.4, "warmup_batches": 2,
                   "changed_actions": 0, "trials": report}, f, allow_nan=False)


if __name__ == "__main__":
    main()
