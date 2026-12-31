"""Untimed sensitivity to regrouping 64 separate fitting examples. Never reads test clips."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor

from splitv.budgets import Inputs, UCF_TAUS, calibration_items
from splitv.common import autocast
from splitv.splitv_policy import policy_inputs
from splitv.video_data import Normalizer

from .parallel import DEVICE, OUT, Study, checked_study, decoded
from .series import completed


def extract(data: Study, frames: Tensor, bs: int) -> Inputs:
    norm = Normalizer(DEVICE)
    pieces: list[Inputs] = []
    with autocast(DEVICE, True):
        for part in frames.split(bs):
            x = norm(part)[0]
            pieces.append(policy_inputs(data.model, data.model.embed(x), x, 1))
    return {key: torch.cat([p[key] for p in pieces]) for key in pieces[0]}


def actions(data: Study, features: Inputs, bs: int) -> Tensor:
    batches: list[Tensor] = []
    for i in range(0, len(features["parent"]), bs):
        inp = {key: value[i:i + bs] for key, value in features.items()}
        batches.append(torch.stack([ck.policy.parallel_mode(inp, ck.prices[t])[1].byte()
                                    for ck in data.memoryless for t in UCF_TAUS]))
    return torch.cat(batches, 1)


@torch.no_grad()
def main() -> None:
    completed("parallel/audit")
    data = checked_study()
    items = calibration_items(Path("data"), data.protocol, 672)[608:]
    frames, _ = decoded(items, data.protocol)
    frozen = extract(data, frames, 32)
    ref = actions(data, frozen, 32)
    rows: list[dict[str, int | float]] = []
    for bs in (1, 8, 32):
        fresh = extract(data, frames, bs)
        controlled = actions(data, frozen, bs)
        observed = actions(data, fresh, bs)
        row: dict[str, int | float] = {"bs": bs, "decisions": ref.numel(),
                                       "frozen_input_changes": int((controlled != ref).sum()),
                                       "fresh_input_changes": int((observed != ref).sum())}
        for key in frozen:
            delta = (frozen[key] - fresh[key]).abs()
            row[f"{key}_max_abs"] = float(delta.max())
            row[f"{key}_changed_values"] = int(delta.count_nonzero())
            # Substitute one component at a time. Effects may overlap.
            mixed = {**frozen, key: fresh[key]}
            isolated = actions(data, mixed, bs) if row[f"{key}_changed_values"] else controlled
            row[f"{key}_alone_changes"] = int((isolated != controlled).sum())
        rows.append(row)
        print(json.dumps(row))
    with (OUT / "boundaries.json").open("x", encoding="utf-8") as f:
        json.dump({"ids": [Path(p).stem for p, _ in items], "reference_bs": 32, "rows": rows},
                  f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
