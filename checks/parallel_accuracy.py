"""Evaluate all fixed operating points on every UCF101 split-1 test clip, independently of timing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from splitv.budgets import UCF_TAUS
from splitv.common import autocast
from splitv.packed import forward_packed, pack
from splitv.study_data import centre_loader
from splitv.video_data import Normalizer
from splitv.video_tokens import n_tokens

from .parallel import DEVICE, OUT, checked_study, final_items, methods
from .series import SEEDS


def differences(masks: dict[str, Tensor]) -> Tensor:
    """Every no-memory action has a unique five-bit pattern. Count differing cells once each."""
    return torch.stack([(masks[f"loop_{s}_{t}"] != masks[f"parallel_{s}_{t}"]).any(-1).sum()
                        for s in SEEDS for t in UCF_TAUS]).view(len(SEEDS), len(UCF_TAUS))


@torch.no_grad()
def main() -> None:
    data = checked_study()
    grid = methods(data)
    items = final_items(data.protocol)
    norm = Normalizer(DEVICE)
    predictions: list[Tensor] = []
    lengths: list[Tensor] = []
    changes: list[Tensor] = []
    total = 0
    for frames, labels in centre_loader(items, data.protocol, 32, 6):
        if labels.tolist() != [label for _, label in items[total:total + len(labels)]]:
            raise ValueError(f"Evaluation order changed at offset {total}")
        x = norm(frames)[0]
        with autocast(DEVICE, True):
            # Share the fixed embedding only for accuracy. Every method executes its own packed forward.
            emb = data.model.embed(x)
            masks = {m.key: m.selector(x, emb) for m in grid}
            changes.append(differences(masks).cpu())
            lengths.append(torch.stack([n_tokens(mask) for mask in masks.values()]).cpu())
            predictions.append(torch.stack([forward_packed(data.model, pack(*emb, mask)).argmax(1)
                                            for mask in masks.values()]).cpu())
        total += len(labels)
        if total % 256 == 0 or total == len(items):
            print(json.dumps({"clips": total, "of": len(items), "changed_actions": int(torch.stack(changes).sum())}))
    if total != len(items):
        raise ValueError(f"Incomplete evaluation, saw {total} of {len(items)} clips")
    with (OUT / "accuracy.npz").open("xb") as f:
        np.savez_compressed(f, ids=[Path(p).stem for p, _ in items], labels=[y for _, y in items],
                            keys=[m.key for m in grid], predictions=torch.cat(predictions, 1).numpy(),
                            lengths=torch.cat(lengths, 1).numpy(), changed_actions=torch.stack(changes).sum(0).numpy())


if __name__ == "__main__":
    main()
