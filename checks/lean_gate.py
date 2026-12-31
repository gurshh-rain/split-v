"""Training-only CUDA validation and downstream latency measurements for the eight-stage study."""

from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch import Tensor

from splitv import fast_features as old
from splitv import lean_features as lean
from splitv.budgets import calibration_items
from splitv.common import autocast
from splitv.cuda_benchmark import stamp
from splitv.fast_pack import PackKernels, compile_pack, fast_pack
from splitv.packed import forward_packed, pack
from splitv.splitv_policy import policy_inputs
from splitv.video_data import Normalizer
from splitv.video_tokens import random_fine_drop, random_mixed, rlt, rlt_diff, uniform
from splitv.video_vit import MixedVideoViT

from .features_gate import mask_changes
from .job import ROOT, digest
from .parallel import DEVICE, checked_study, decoded
from .parallel_audit import synthetic
from .parallel_timing import observe_load

OUT = ROOT / "lean"
CODE = ("splitv/lean_features.py", "splitv/fast_pack.py", "splitv/fast_features.py", "checks/lean_gate.py")


def compare(ops: PackKernels, model: MixedVideoViT, emb: tuple[Tensor, Tensor], valid: Tensor) -> int:
    expected = pack(*emb, valid)
    actual = fast_pack(ops, emb[0] if valid[..., 0].any() else None, emb[1], valid)
    for field in expected._fields:
        a, b = getattr(expected, field), getattr(actual, field)
        if not (torch.equal(a, b) if isinstance(a, Tensor) else a == b):
            raise ValueError(f"Incorrect packed {field}, batch {len(valid)}")
    if actual.cover.sum() != 1568 * len(valid):
        raise ValueError("Coverage failed")
    torch.testing.assert_close(forward_packed(model, expected), forward_packed(model, actual), atol=0, rtol=0)
    return len(valid)


def latency(model: MixedVideoViT, ops: PackKernels, emb: tuple[Tensor, Tensor]) -> dict[str, object]:
    """Fit a non-negative per-clip slope and curvature for the packed transformer on training clips."""
    sizes = [196, 320, 448, 576, 704, 832, 960, 1088, 1216, 1344, 1472, 1568]
    rng = torch.Generator(device=DEVICE).manual_seed(41)
    batch = len(emb[1])
    packed = {n: fast_pack(ops, None, emb[1], random_fine_drop(
        torch.full((batch,), 1568 - n, device=DEVICE), DEVICE, rng)) for n in sizes}
    readings: dict[int, list[float]] = {n: [] for n in sizes}
    for i in range(9):
        for n in random.Random(884 + i).sample(sizes, len(sizes)):
            begin = stamp()
            forward_packed(model, packed[n])
            took = (stamp() - begin) * 1000 / batch
            if i >= 2:
                readings[n].append(took)
    x = np.asarray(sizes) / 1568
    y = np.array([median(readings[n]) for n in sizes])
    design = np.stack([np.ones_like(x), x, x**2], 1)
    coeff = np.linalg.lstsq(design, y, rcond=None)[0]
    rms = np.sqrt(np.mean((design @ coeff - y)**2))
    if coeff[1] <= 0 or coeff[1] + 2 * coeff[2] <= 0 or not np.isfinite(rms):
        raise ValueError(f"Non-monotone latency fit at batch {batch}: {coeff}")
    return {"bs": batch, "samples_ms": readings, "coefficients_ms": coeff.tolist(), "rmse_ms": float(rms)}


@torch.no_grad()
def main() -> None:
    data = checked_study()
    model = data.model
    norm = Normalizer(DEVICE)
    items = calibration_items(Path("data"), data.protocol, 512)
    frames, _ = decoded(items, data.protocol)
    print(json.dumps({"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
                      "sm": torch.cuda.get_device_capability(), "fit": len(items)}))
    weights, cos, mk, ops = old.freeze(model), old.compile_cosine(), lean.compile_motion(), compile_pack()
    rng = torch.Generator(device=DEVICE).manual_seed(1)
    checks: list[dict[str, int | float]] = []
    for size in (1, 8, 32, 7, 16):
        examples = {1: frames[:64], 8: frames[:64], 32: frames[:64], 7: synthetic(), 16: frames}[size]
        states = [(ck, old.prepare(model, weights, cos, ck.policy, size),
                   lean.prepare(model, weights, cos, mk, ck.policy, size, lean.simplified))
                  for ck in data.memoryless]
        changes = raw_changes = packed = nonidentical = 0
        maximum = 0.
        for index, part in enumerate(examples.split(size)):
            x = norm(part)[0]
            with autocast(DEVICE, True):
                emb = model.embed(x)
                if not torch.equal(emb[1], lean.fine_embed(model, x)):
                    raise ValueError(f"Different fine embeddings at batch {size}")
                for layout in (x, x.contiguous()):
                    a, b = rlt_diff(layout), lean.motion(mk, layout)
                    nonidentical += int((a != b).sum())
                    maximum = max(maximum, float((a[:, 1:] - b[:, 1:]).abs().max()))
                if index == 0:
                    masks = [uniform(size, True, DEVICE), uniform(size, False, DEVICE),
                             random_mixed(size, 12, 19, DEVICE, rng), rlt(x, 0.4),
                             random_fine_drop(torch.arange(size, device=DEVICE) * 43, DEVICE, rng)]
                    for mask in masks:
                        packed += compare(ops, model, emb, mask)
                feats = old.features(model, weights, cos, x, emb)
                for ck, base, state in states:
                    logits = lean.simplified_logits(ck.policy, feats)
                    torch.testing.assert_close(logits, ck.policy.parallel_mode(feats, 0.)[0], atol=0, rtol=0)
                    for tau, mu in ck.prices.items():
                        original = old.replay(base, mu)(x, emb)
                        candidate = lean.replay(state, mu)(x, emb)
                        changes += int(mask_changes(original, candidate))
                        price = x.new_full((size,), mu)
                        raw_changes += int((lean.scored(logits, price, ck.policy) != lean.raw(logits, price, ck.policy)).sum())
                        if index == 0 and tau == 0.4:
                            packed += compare(ops, model, emb, candidate)
        row = {"bs": size, "clips": len(examples), "motion_errors": nonidentical,
               "motion_max": maximum, "mask_errors": changes, "raw_errors": raw_changes,
               "packed_logits_pairs": packed}
        print(json.dumps(row))
        checks.append(row)
        del states
    if any(r["motion_errors"] or r["mask_errors"] for r in checks):
        raise ValueError("Review motion and selector parity before promoting kernels")
    with observe_load(OUT / "profile_engine.csv"), autocast(DEVICE, True):
        profiles = [latency(model, ops, model.embed(norm(frames[:bs])[0])) for bs in (8, 32)]
    with (OUT / "verified.json").open("x", encoding="utf-8") as f:
        json.dump({"checks": checks, "profiles": profiles, "ids": [Path(p).stem for p, _ in items],
                   "code": {p: digest(Path(p)) for p in CODE},
                   "choice": "simplified GRU with log_softmax retained to preserve tie rounding"},
                  f, indent=2, allow_nan=False)
    print(json.dumps({"verified": True, "profiles": [p["coefficients_ms"] for p in profiles],
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated()}))


if __name__ == "__main__":
    main()
