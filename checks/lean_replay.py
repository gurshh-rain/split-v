"""Replay all changed historical RLT decisions in their original grouping to localize numerical drift."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from splitv.common import autocast
from splitv.packed import forward_packed, pack
from splitv.train_video import load_video_backbone
from splitv.video_data import Normalizer
from splitv.video_tokens import rlt
from splitv.video_vit import MixedVideoViT

from .job import ROOT
from .lean_data import CASES, Spec, batches, evaluation, spec
from .lean_fit import folder
from .parallel import DEVICE
from .series import SEEDS, read

PATH = Path("../lean_study/archive_replay.csv")


def compare(model: MixedVideoViT, x: Tensor, tau: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    emb = model.embed(x)
    mask = rlt(x, tau)
    logits = model(x, mask, emb).float()
    packed = forward_packed(model, pack(*emb, mask)).float()
    if not torch.isfinite(logits).all() or not torch.isfinite(packed).all():
        raise ValueError("Nonfinite classifier outputs in historical numerical audit")
    return mask, logits, packed, emb[1]


def differences(s: Spec, writer: csv.DictWriter) -> int:
    source = s.backbone.parent
    if read(source / "locked.json")["bs"] != 16:
        raise ValueError(f"Expected archival grouping by 16 in {source}")
    items = evaluation(s)
    with np.load(folder(s) / "accuracy.npz") as current, np.load(source / "joint.npz") as prior:
        if not np.array_equal(current["ids"], prior["ids"]):
            raise ValueError("Different raw archive order")
        cur = current["predictions"][current["families"].tolist().index("rlt")]
        old = np.stack([prior[f"rlt_s{s.seed}/t{t}__pred"] for t in range(len(s.taus))])
    idx = np.flatnonzero((cur != old).any(0))
    if not len(idx):
        return 0
    blocks = sorted({int(j // 32) for j in idx})
    subset = [item for k in blocks for item in items[k * 32:k * 32 + 32]]
    model = load_video_backbone(s.backbone, DEVICE)
    norm = Normalizer(DEVICE)
    written = 0
    for block, (frames, _, names) in zip(blocks, batches(s, subset, 32, 3), strict=True):
        start = block * 32
        x = norm(frames)[0]
        with autocast(DEVICE, True):
            for t, tau in enumerate(s.taus):
                changed = np.flatnonzero(cur[t, start:start + len(x)] != old[t, start:start + len(x)])
                if not len(changed):
                    continue
                mask, p32, k32, emb32 = compare(model, x, tau)
                for h, part in enumerate(x.split(16)):
                    js = [int(j) for j in changed if h * 16 <= j < (h + 1) * 16]
                    if not js:
                        continue
                    m16, p16, k16, emb16 = compare(model, part, tau)
                    for j in js:
                        r, key = j % 16, start + j
                        results = {"padded16": p16[r], "packed16": k16[r], "padded32": p32[j], "packed32": k32[j]}
                        codes = {name: int(v.argmax()) for name, v in results.items()}
                        if (not torch.equal(mask[j], m16[r]) or names[j] != Path(items[key][0]).stem
                                or int(old[t, key]) != codes["padded16"] or int(cur[t, key]) != codes["packed32"]):
                            raise ValueError(f"Changed endpoint or mask at {s.case}, seed {s.seed}, {names[j]}, t={t}")
                        row = {"case": s.case, "seed": s.seed, "index": t, "id": names[j], "label": items[key][1],
                               **codes, "embedding_max": float((emb32[j] - emb16[r]).abs().max()),
                               "logit_max": float((p16[r] - k32[j]).abs().max()),
                               "padded16_margin": float(-torch.diff(p16[r].topk(2).values)[0])}
                        writer.writerow(row)
                        written += 1
    if written != int(np.count_nonzero(cur != old)):
        raise ValueError(f"Incomplete archive replay in {source}")
    return written


@torch.no_grad()
def main() -> None:
    columns = ["case", "seed", "index", "id", "label", "padded16", "packed16", "padded32", "packed32",
               "embedding_max", "logit_max", "padded16_margin"]
    tmp = PATH.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for case in CASES[1:]:
            for seed in SEEDS:
                n = differences(spec(case, seed), writer)
                f.flush()
                print(json.dumps({"case": case, "seed": seed, "verified_endpoints": n}))
    tmp.rename(PATH)


if __name__ == "__main__":
    main()
