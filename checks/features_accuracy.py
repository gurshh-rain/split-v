"""Evaluate the locked policy and two live controls on the same complete test manifest."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from splitv.budgets import UCF_TAUS
from splitv.common import autocast
from splitv.cuda_benchmark import Method
from splitv.fast_features import replay
from splitv.packed import forward_packed, pack
from splitv.study_data import Item, Protocol
from splitv.video_data import Normalizer, UCF101Clips, _worker_init
from splitv.video_tokens import n_tokens

from .features_gate import Frozen, locked, mask_changes
from .features_profile import OUT
from .parallel import DEVICE, final_items, methods
from .parallel_identity import schedule
from .series import SEEDS


class IdentifiedClips(Dataset[tuple[Tensor, int, str]]):
    """Carry the source filename through worker delivery, including within-class ordering."""

    def __init__(self, items: list[Item], protocol: Protocol) -> None:
        self.clips = UCF101Clips(items, False, stride=protocol.stride)

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> tuple[Tensor, int, str]:
        path, label = self.clips.items[index]
        clip, target = self.clips[index]
        if label != target:
            raise ValueError(f"Unexpected class for {path}")
        return clip, target, Path(path).stem


def identified(items: list[Item], protocol: Protocol, bs: int) -> DataLoader:
    return DataLoader(IdentifiedClips(items, protocol), batch_size=bs, num_workers=6, worker_init_fn=_worker_init,
                      generator=torch.Generator().manual_seed(0), shuffle=False, drop_last=False, in_order=True)


def grid(frozen: Frozen, bs: int) -> list[Method]:
    reference = [m for m in methods(frozen.study) if m.key.startswith(("rlt_", "parallel_"))]
    optimized: list[Method] = []
    for m in reference:
        kind, seed, tau = m.key.split("_")
        if kind == "parallel":
            mu = frozen.study.memoryless[int(seed)].prices[float(tau)]
            optimized.append(Method(f"optimized_{seed}_{tau}", m.setting,
                                    replay(frozen.states[bs][int(seed)], mu), m.overhead))
    return reference + optimized


def action_counts(masks: dict[str, Tensor]) -> Tensor:
    return torch.stack([mask_changes(masks[f"parallel_{s}_{t}"], masks[f"optimized_{s}_{t}"])
                        for s in SEEDS for t in UCF_TAUS]).reshape(len(SEEDS), len(UCF_TAUS))


@torch.no_grad()
def main() -> None:
    frozen = locked((32, 7))
    model, protocol = frozen.study.model, frozen.study.protocol
    grids = {bs: grid(frozen, bs) for bs in frozen.states}
    items = final_items(protocol)
    expected = [Path(p).stem for p in schedule(items, protocol, 32)]
    norm = Normalizer(DEVICE)
    ids: list[str] = []
    targets: list[int] = []
    predictions: list[Tensor] = []
    lengths: list[Tensor] = []
    changes: list[Tensor] = []
    for frames, labels, names in identified(items, protocol, 32):
        batch = len(frames)
        if list(names) != expected[len(ids):len(ids) + batch]:
            raise ValueError(f"Worker identity mismatch at {len(ids)}")
        ids.extend(names)
        targets.extend(labels.tolist())
        x = norm(frames)[0]
        with autocast(DEVICE, True):
            emb = model.embed(x)
            masks = {m.key: m.selector(x, emb) for m in grids[batch]}
            changes.append(action_counts(masks).cpu())
            lengths.append(torch.stack([n_tokens(mask) for mask in masks.values()]).cpu())
            predictions.append(torch.stack([forward_packed(model, pack(*emb, mask)).argmax(1)
                                            for mask in masks.values()]).cpu())
        if len(ids) % 256 == 0 or len(ids) == len(items):
            print(json.dumps({"clips": len(ids), "of": len(items), "changed_cells": int(torch.stack(changes).sum())}))
    if ids != expected or targets != [label for _, label in items]:
        raise ValueError("Evaluation identity or label mismatch")
    with (OUT / "accuracy.npz").open("xb") as f:
        np.savez_compressed(f, ids=ids, labels=targets, keys=[m.key for m in grids[32]],
                            predictions=torch.cat(predictions, 1).numpy(), lengths=torch.cat(lengths, 1).numpy(),
                            changed_actions=torch.stack(changes).sum(0).numpy())


if __name__ == "__main__":
    main()
