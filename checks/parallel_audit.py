"""Independent decision audit on fitting clips, controlled inputs and the common timing cohort.

No parameter or budget is estimated here. Only the fitting pass reads the original calibration videos.
The timing cohort is forwarded without labels. The primary accuracy pass is separately locked.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from splitv.budgets import Inputs, UCF_TAUS, calibration_items
from splitv.common import autocast
from splitv.cuda_benchmark import Emb
from splitv.packed import forward_packed, pack
from splitv.splitv_policy import COARSE, REUSE, SPLIT, SplitVPolicy, actions_to_valid, policy_inputs
from splitv.study_data import subset
from splitv.video_data import Normalizer
from splitv.video_tokens import n_tokens, rlt
from splitv.video_vit import N_FULL

from .parallel import BATCHES, DEVICE, OUT, TARGETS, Study, checked_study, decoded, final_items
from .series import SEEDS, completed


class Pair(NamedTuple):
    serial: Tensor
    parallel: Tensor
    errors: Tensor


def decision_pair(policy: SplitVPolicy, inp: Inputs, price: float | Tensor) -> Pair:
    ref, a = policy(inp, mu=price)
    logits, z = policy.parallel_mode(inp, price)
    # Require a valid mask and finite values elsewhere. Never compare infinities by subtraction.
    expected = torch.zeros_like(logits, dtype=torch.bool)
    expected[:, :1 if policy.reuse else None, :, REUSE] = True
    invalid = ((ref.isneginf() != expected) | (logits.isneginf() != expected)
               | ((~ref.isfinite() | ~logits.isfinite()) & ~expected)).any()
    error = (ref.masked_fill(expected, 0) - logits.masked_fill(expected, 0)).abs().max()
    violation = ((a == REUSE) | (z == REUSE)) & expected[..., REUSE]
    return Pair(a, z, torch.stack((error, invalid.float(), violation.any().float())))


def validate(errors: Tensor) -> float:
    maxima = errors.reshape(-1, 3).amax(0)
    if not torch.isfinite(maxima).all() or maxima[0] > 1e-4 or maxima[1:].any():
        raise ValueError(f"Logit, masking or first-slot error: {maxima.tolist()}")
    return float(maxima[0])


def inventory(data: Study, frames: Tensor) -> list[dict[str, float | int | str]]:
    """Measure token spend on the 512 original calibration clips, without adjusting any price."""
    keys: list[tuple[str, int, float, float, float]] = []
    for tau, frac in zip(UCF_TAUS, TARGETS, strict=True):
        keys.append(("rlt", 0, tau, float(frac), tau))
        for name, group in (("original", data.original), ("memoryless", data.memoryless)):
            keys.extend((name, seed, tau, float(frac), ck.prices[tau]) for seed, ck in enumerate(group))
    norm = Normalizer(DEVICE)
    observations: list[Tensor] = []
    errors: list[Tensor] = []
    for batch in frames.split(16):
        x = norm(batch)[0]
        with autocast(DEVICE, True):
            inp = policy_inputs(data.model, data.model.embed(x), x, 1)
            counts: list[Tensor] = []
            for name, seed, _, _, price in keys:
                if name == "rlt":
                    valid = rlt(x, price)
                elif name == "original":
                    valid = actions_to_valid(data.original[seed].policy(inp, mu=price)[1])
                else:
                    pair = decision_pair(data.memoryless[seed].policy, inp, price)
                    errors.append(torch.cat((pair.errors, (pair.serial != pair.parallel).sum().float()[None])))
                    valid = actions_to_valid(pair.parallel)
                counts.append(n_tokens(valid))
            observations.append(torch.stack(counts))
    metrics = torch.stack(errors).view(-1, len(UCF_TAUS), len(SEEDS), 4)
    validate(metrics[..., :3])
    fractions = torch.cat(observations, 1).double().mean(1).cpu().tolist()
    rows: list[dict[str, float | int | str]] = []
    for (name, seed, tau, frac, price), tokens in zip(keys, fractions, strict=True):
        rows.append({"family": name, "seed": seed, "tau": tau, "target_fraction": frac,
                     "threshold_or_mu": price, "tokens": tokens, "actual_fraction": tokens / N_FULL,
                     "error_tokens": tokens - frac * N_FULL})
        if name == "memoryless":
            m = metrics[:, UCF_TAUS.index(tau), seed]
            rows[-1].update(max_logit_error=float(m[:, 0].max()), changed_actions=int(m[:, 3].sum()))
    return rows


def synthetic() -> Tensor:
    """Looping, constant, cut and high-frequency video cases, all in the decoder's uint8 format."""
    t = torch.arange(16).view(16, 1, 1, 1)
    u = torch.arange(224)
    checker = (u[:, None] + u[None, :]).view(1, 224, 224, 1) % 2
    patterns = [0 * t, 255 + 0 * t, 128 + 0 * t, 255 * (t >= 8), 255 * (t % 2),
                255 * checker, 255 * ((t // 2 + checker) % 2)]
    return torch.stack([a.expand(16, 224, 224, 3).to(torch.uint8) for a in patterns])


def guard_tests(data: Study, inp: Inputs) -> dict[str, int]:
    """New synthetic policies test edge configurations without modifying any checkpoint."""
    for unsupported in (data.original[0].policy, SplitVPolicy(memory=False).to(DEVICE).train()):
        try:
            unsupported.parallel_mode(inp, 0.)
        except ValueError as exc:
            if "eval-mode checkpoint" not in str(exc):
                raise
        else:
            raise AssertionError("A recurrent or training policy was accepted")
    free = SplitVPolicy(memory=False).to(DEVICE).eval()
    blocked = SplitVPolicy(memory=False, reuse=False, rho_set=[0.2, 0.8]).to(DEVICE).eval()
    b = len(inp["parent"])
    price = torch.arange(b, dtype=torch.float32, device=DEVICE) - b // 2
    for p in (free, blocked):
        # The initialized final head is zero, so ties must use the first legal action.
        for mu in (-1e3, 0., 1e3, price):
            pair = decision_pair(p, inp, mu)
            validate(pair.errors)
            wants_fine = (mu if isinstance(mu, Tensor) else torch.full((b,), mu, device=DEVICE)) < 0
            coarse = torch.full_like(pair.serial, COARSE)
            if p.reuse:
                coarse[:, 1:] = REUSE
            expected = torch.where(wants_fine[:, None, None], SPLIT, coarse)
            if not torch.equal(pair.serial, expected) or not torch.equal(pair.parallel, expected):
                raise AssertionError("Tie breaking, REUSE eligibility or price broadcasting failed")
    return {"guard_rejections": 2, "zero_head_price_cases": 8}


def edge_outputs(data: Study, frames: Tensor) -> list[dict[str, int | float]]:
    """Compare the full classifier vectors for each batch, including seven-clip tails."""
    rows: list[dict[str, int | float]] = []
    norm = Normalizer(DEVICE)
    for bs in BATCHES:
        for i, batch in enumerate(frames.split(bs)):
            x = norm(batch)[0]
            with autocast(DEVICE, True):
                emb: Emb = data.model.embed(x)
                inp = policy_inputs(data.model, emb, x, 1)
                metrics: list[Tensor] = []
                errors: list[Tensor] = []
                for ck in data.memoryless:
                    for price in ck.prices.values():
                        pair = decision_pair(ck.policy, inp, price)
                        errors.append(pair.errors)
                        a, b = actions_to_valid(pair.serial), actions_to_valid(pair.parallel)
                        left = forward_packed(data.model, pack(*emb, a))
                        right = forward_packed(data.model, pack(*emb, b))
                        metrics.append(torch.stack(((pair.serial != pair.parallel).sum(),
                                                    (n_tokens(a) != n_tokens(b)).sum(),
                                                    (left.argmax(1) != right.argmax(1)).sum(),
                                                    (left.float() - right.float()).abs().max())))
                scores = torch.stack(metrics)
                if not torch.isfinite(scores).all():
                    raise ValueError("Non-finite classifier outputs")
                rows.append({"bs": bs, "start": i * bs, "n": len(batch), "pairs": len(scores) * len(batch),
                             "max_logit_error": validate(torch.stack(errors)),
                             "changed_actions": int(scores[:, 0].sum()), "changed_lengths": int(scores[:, 1].sum()),
                             "changed_top1": int(scores[:, 2].sum()), "max_class_error": float(scores[:, 3].max())})
    return rows


def timed_actions(data: Study, frames: Tensor, bs: int) -> tuple[Tensor, Tensor]:
    norm = Normalizer(DEVICE)
    actions: list[Tensor] = []
    errors: list[Tensor] = []
    for batch in frames.split(bs):
        x = norm(batch)[0]
        with autocast(DEVICE, True):
            inp = policy_inputs(data.model, data.model.embed(x), x, 1)
            pairs = [decision_pair(ck.policy, inp, ck.prices[t]) for ck in data.memoryless for t in UCF_TAUS]
            actions.append(torch.stack([torch.stack((p.serial, p.parallel)) for p in pairs]).byte())
            errors.append(torch.stack([p.errors for p in pairs]))
    values = torch.cat(actions, 2).cpu()
    quality = torch.stack(errors).cpu()
    validate(quality)
    return values, quality[:, :, 0].amax(0)


@torch.no_grad()
def main() -> None:
    completed("parallel/accuracy")
    data = checked_study()
    items = calibration_items(Path("data"), data.protocol, 544)
    test = final_items(data.protocol)
    if {p for p, _ in items} & {p for p, _ in test}:
        raise ValueError("Training and test manifests overlap")
    fit, _ = decoded(items, data.protocol)
    calibration = inventory(data, fit[:512])
    print(json.dumps({"calibration": len(calibration)}))
    edges = torch.cat((fit[512:], synthetic()))
    x = Normalizer(DEVICE)(edges[-7:])[0]
    with autocast(DEVICE, True):
        guards = guard_tests(data, policy_inputs(data.model, data.model.embed(x), x, 1))
    details = edge_outputs(data, edges)
    with (OUT / "fit_audit.json").open("x", encoding="utf-8") as f:
        json.dump({"ids": [Path(p).stem for p, _ in items], "calibration": calibration, "edge_cases": details,
                   **guards}, f, allow_nan=False, indent=2)
    print(json.dumps({"edge_cases": len(details), **guards}))
    del edges, fit
    sample = subset(test, 512)[64:]
    frames, _ = decoded(sample, data.protocol)
    for bs in BATCHES:
        actions, errors = timed_actions(data, frames, bs)
        with (OUT / f"decisions_{bs}.npz").open("xb") as f:
            np.savez_compressed(f, actions=actions.numpy(), errors=errors.numpy(),
                                ids=[Path(p).stem for p, _ in sample], taus=UCF_TAUS, seeds=SEEDS)
        print(json.dumps({"batch": bs, "changed": int((actions[:, 0] != actions[:, 1]).sum()),
                          "max_logit_error": float(errors.max())}))


if __name__ == "__main__":
    main()
