"""Check replay and packing against independent fitting examples, then score every held-out ID."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from splitv.common import autocast
from splitv.fast_features import cosine, log_changes
from splitv.lean_student import ROUTE_MIN, actions
from splitv.packed import forward_packed
from splitv.splitv_policy import actions_to_valid
from splitv.video_data import Normalizer
from splitv.video_tokens import rlt_diff

from .job import digest
from .lean_data import CASES, Spec, batches, evaluation, spec, training
from .lean_fit import FIT_N, REWARD_N, folder
from .lean_infer import FAMILIES, Engine, Method, build, methods
from .parallel import DEVICE
from .parallel_audit import synthetic
from .series import read


@torch.no_grad()
def check(engine: Engine) -> None:
    s = engine.spec
    clips = training(s, FIT_N + REWARD_N + 32)[-32:]
    frames, _, _ = next(batches(s, clips, 32, 0))
    for part in (frames[:1], frames[:8], frames, synthetic()):
        grid = methods(engine, len(part))
        x = Normalizer(DEVICE)(part)[0]
        with autocast(DEVICE, True):
            parent, fine = engine.model.embed(x)
            diff = log_changes(rlt_diff(x))
            cos = cosine(engine.cos, parent.contiguous(), fine)
            seen: dict[tuple[str, int], Tensor] = {}
            for m in grid:
                k = m.index
                result = m.select(x, (parent, fine))
                seen[m.name, k] = result
                if m.name in ("rlt", "parallel"):
                    continue
                if m.name in ("fine_rlt", "lean"):
                    reference = seen["rlt" if m.name == "fine_rlt" else "parallel", k]
                else:
                    key = "aware" if m.name == "aware" else "student"
                    net, mu = engine.students[key], engine.knobs[key]
                    if m.name != "student" and s.fractions[k] >= ROUTE_MIN:
                        logits, price = net.cheap(diff), mu.cheap[k]
                    else:
                        logits, price = net(parent.contiguous(), cos, diff), mu.rich[k]
                    reference = actions_to_valid(actions(logits, net.cost, x.new_tensor(price)))
                if not torch.equal(reference, result):
                    raise ValueError(f"Replay or action mismatch on fitting examples: {m.name}, {k}, {len(x)}")
            for m in grid:
                if not torch.equal(seen[m.name, m.index], m.select(x, (parent, fine))):
                    raise ValueError(f"State leaked between inference calls for {m.name} at batch {len(x)}")
        print(json.dumps({"verified_shape": len(part), "settings": len(grid)}))


def verify_pairs(masks: Tensor, predictions: Tensor) -> None:
    for left, right in (("rlt", "fine_rlt"), ("parallel", "lean")):
        a, b = FAMILIES.index(left), FAMILIES.index(right)
        if not torch.equal(masks[a], masks[b]) or not torch.equal(predictions[a], predictions[b]):
            raise ValueError(f"Implementation parity lost: {left}, {right}")


def collect(engine: Engine, grid: list[Method], x: Tensor) -> tuple[Tensor, Tensor]:
    with autocast(DEVICE, True):
        parent, fine = engine.model.embed(x)
        cache = {"full": (parent, fine), "fine": (None, grid[1].embed(x)[1])}
        if not torch.equal(fine, cache["fine"][1]):
            raise ValueError("The two embedding paths differ on fine tokens")
        masks: list[Tensor] = []
        predictions: list[Tensor] = []
        for m in grid:
            routed = m.name in ("conditional", "aware") and engine.spec.fractions[m.index] >= ROUTE_MIN
            emb = cache["fine" if m.name == "fine_rlt" or routed else "full"]
            valid = m.select(x, emb)
            masks.append(valid)
            if m.name == "conditional" and not routed:
                if not torch.equal(valid, masks[-2]):
                    raise ValueError("Active deep route must reproduce the student")
                predictions.append(predictions[-1])
            else:
                predictions.append(forward_packed(engine.model, m.pack(emb, valid)).argmax(1))
        shape = (len(engine.spec.taus), len(FAMILIES), len(x))
        y = torch.stack(predictions).view(*shape).transpose(0, 1)
        a = torch.stack(masks).view(*shape, 8, 49, 5).transpose(0, 1)
        verify_pairs(a, y)
        if not a[:, :, :, 0].any(-1).all() or (a[..., 0] & a[..., 1:].any(-1)).any():
            raise ValueError("Invalid first-slot or mixed candidate selection")
        return y.cpu(), a.sum((3, 4, 5)).cpu()


@torch.no_grad()
def evaluate(s: Spec) -> None:
    out = folder(s)
    engine = build(s)
    check(engine)
    items = evaluation(s)
    source = read(out / "locked.json")
    excluded = set(source["calibration_ids"] + source["train_ids"] + source["reward_ids"])
    if excluded & {Path(p).stem for p, _ in items}:
        raise ValueError("A final ID appeared in student training")
    sizes = {32, len(items) % 32} - {0}
    grids = {bs: methods(engine, bs) for bs in sizes}
    order = [(i, name) for i in range(len(s.taus)) for name in FAMILIES]
    if any([(m.index, m.name) for m in grid] != order for grid in grids.values()):
        raise ValueError("Unexpected method order")
    norm = Normalizer(DEVICE)
    ids: list[str] = []
    labels: list[Tensor] = []
    pred: list[Tensor] = []
    counts: list[Tensor] = []
    for frames, target, names in batches(s, items, 32, 3):
        p, c = collect(engine, grids[len(frames)], norm(frames)[0])
        pred.append(p)
        counts.append(c)
        labels.append(target)
        ids.extend(names)
        if len(ids) % 256 == 0 or len(ids) == len(items):
            print(json.dumps({"verified_clips": len(ids), "total": len(items), "case": s.case, "seed": s.seed}))
    tmp = out / f"accuracy_{os.getpid()}.tmp"
    with tmp.open("xb") as f:
        np.savez_compressed(f, ids=ids, labels=torch.cat(labels).numpy(), families=FAMILIES,
                            predictions=torch.cat(pred, 2).numpy(), lengths=torch.cat(counts, 2).numpy(),
                            taus=s.taus, fractions=s.fractions, lock=digest(out / "locked.json"),
                            code=digest(Path(__file__)), implementation_pairs=len(items) * len(s.taus) * 392)
    tmp.rename(out / "accuracy.npz")
    print(json.dumps({"peak_allocated_bytes": torch.cuda.max_memory_allocated(), "changed_pairs": 0}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("seed", type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    evaluate(spec(args.case, args.seed))
