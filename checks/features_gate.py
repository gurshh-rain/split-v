"""Training-only equivalence checks before freezing the one-block CUDA optimization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from splitv.budgets import UCF_TAUS, calibration_items
from splitv.common import autocast
from splitv.fast_features import Replay, compile_cosine, cosine, features, freeze, prepare, replay
from splitv.packed import forward_packed, pack
from splitv.splitv_policy import actions_to_valid, policy_inputs
from splitv.video_data import Normalizer

from .features_profile import OUT
from .job import digest
from .parallel import BATCHES, DEVICE, Study, checked_study, decoded
from .parallel_audit import synthetic
from .series import SEEDS, completed


class Frozen(NamedTuple):
    study: Study
    states: dict[int, list[Replay]]


def initialize(study: Study, sizes: tuple[int, ...]) -> Frozen:
    kernel = compile_cosine()
    weights = freeze(study.model)
    return Frozen(study, {n: [prepare(study.model, weights, kernel, ck.policy, n)
                              for ck in study.memoryless] for n in sizes})


def locked(sizes: tuple[int, ...]) -> Frozen:
    meta = completed("features/gate")
    for key in ("splitv/fast_features.py", "checks/features_gate.py", "checks/parallel.py"):
        if digest(Path(key)) != meta["source_sha256"][key]:
            raise RuntimeError(f"Optimized inference changed since validation: {key}")
    if not json.loads((OUT / "equivalence.json").read_bytes())["passed"]:
        raise RuntimeError("Review fitting-data equivalence before opening the test set")
    return initialize(checked_study(), sizes)


def mask_changes(a: Tensor, b: Tensor) -> Tensor:
    # REUSE, COARSE and SPLIT have unique patterns, count each changed cell just once.
    return (a != b).any(-1).sum()


def batch_check(frozen: Frozen, frames: Tensor) -> dict[str, float | int]:
    model = frozen.study.model
    states = frozen.states[len(frames)]
    state = states[0]
    x = Normalizer(DEVICE)(frames)[0]
    emb = model.embed(x)
    raw = policy_inputs(model, emb, x, 1)
    fast = features(model, state.weights, state.kernel, x, emb)
    parent_error = float((raw["parent"] - fast["parent"]).abs().max())
    cos_error = float((raw["cos"] - fast["cos"]).abs().max())
    if (not torch.equal(raw["parent"], fast["parent"]) or not torch.equal(raw["diff"], fast["diff"])
            or not torch.isfinite(fast["cos"]).all() or cos_error > 2e-6):
        raise ValueError(f"Feature mismatch: coarse={parent_error}, cosine={cos_error}")
    logit_errors: list[Tensor] = []
    counts: list[Tensor] = []
    for ck, graph in zip(frozen.study.memoryless, states, strict=True):
        logits, _ = ck.policy.parallel_mode(raw, 0.)
        actual, _ = ck.policy.parallel_mode(fast, 0.)
        torch.testing.assert_close(actual, logits, atol=1e-4, rtol=1e-5)
        logit_errors.append((actual - logits).masked_fill(logits.isneginf(), 0).abs().max())
        for tau in UCF_TAUS:
            price = ck.prices[tau]
            orig = actions_to_valid(ck.policy.parallel_mode(raw, price)[1])
            changed = replay(graph, price)(x, emb)
            counts.append(mask_changes(orig, changed))
    return {"n": len(frames), "cosine_max": cos_error, "parent_max": parent_error,
            "logit_max": float(torch.stack(logit_errors).max()), "changed": int(torch.stack(counts).sum())}


def edge_check(frozen: Frozen, frames: Tensor) -> dict[str, int | float]:
    model = frozen.study.model
    norm = Normalizer(DEVICE)
    differences: list[Tensor] = []
    for part in frames.split(32):
        states = frozen.states[len(part)]
        x = norm(part)[0]
        emb = model.embed(x)
        inputs = policy_inputs(model, emb, x, 1)
        for ck, state in zip(frozen.study.memoryless, states, strict=True):
            for tau, mu in ck.prices.items():
                reference = actions_to_valid(ck.policy.parallel_mode(inputs, mu)[1])
                test = replay(state, mu)(x, emb)
                # Interleave another request to detect stale buffers and aliasing of a previous output.
                replay(state, mu + 5.)(x.flip(1), (emb[0].flip(1), emb[1].flip(1)))
                if not torch.equal(reference, test):
                    raise ValueError(f"Different edge masks for {ck.name}, tau={tau}")
                a = forward_packed(model, pack(*emb, reference))
                b = forward_packed(model, pack(*emb, test))
                torch.testing.assert_close(a, b, atol=0, rtol=0)
                differences.append((a - b).abs().max())
    return {"vector_pairs": len(frames) * len(SEEDS) * len(UCF_TAUS),
            "classifier_max": float(torch.stack(differences).max())}


@torch.no_grad()
def main() -> None:
    completed("features/fit_profile_run")
    data = checked_study()
    items = calibration_items(Path("data"), data.protocol, 544)
    frames, _ = decoded(items, data.protocol)
    frozen = initialize(data, (*BATCHES, 7, 16))
    kernel = frozen.states[1][0].kernel
    parent = torch.zeros(1, 8, 49, 384, device=DEVICE)
    fine = torch.zeros(1, 8, 49, 4, 384, device=DEVICE)
    for sign, scale in ((1., 0.), (1., 1.e-12), (-1., 1.), (1., 1.)):
        p, f = parent + scale, fine + sign * scale
        exact = 1 - torch.nn.functional.cosine_similarity(p.unsqueeze(3), f, dim=-1).mean(-1)
        torch.testing.assert_close(cosine(kernel, p, f), exact, atol=2.e-6, rtol=0.)
    checks: list[dict[str, int | float]] = []
    with autocast(DEVICE, True):
        for bs in (*BATCHES, 16):
            part = frames[:512] if bs == 16 else frames[:64]
            rows = [batch_check(frozen, y) for y in part.split(bs)]
            report = {"bs": bs, "clips": len(part), "changed": sum(int(r["changed"]) for r in rows),
                      **{field: max(r[field] for r in rows) for field in ("cosine_max", "parent_max", "logit_max")}}
            print(json.dumps(report))
            checks.append(report)
        edges = edge_check(frozen, torch.cat([frames[512:], synthetic()]))
    changed = sum(int(r["changed"]) for r in checks)
    result = {"passed": changed == 0, "fit_ids": [Path(p).stem for p, _ in items],
              "checks": checks, "edges": edges, "tau": UCF_TAUS, "seeds": SEEDS}
    with (OUT / "equivalence.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    if changed:
        raise ValueError(f"Review {changed} changed actions on fitting clips")


if __name__ == "__main__":
    main()
