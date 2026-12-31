"""Score all methods with the same worker-verified samples and preserve every mixed-resolution mask."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from numpy.typing import NDArray

from splitv.common import autocast, seed_all
from splitv.video_data import Normalizer

from .job import digest
from .lean_data import CASES, FINAL_SIZE, Spec, batches, evaluation, spec, training
from .lean_fit import folder as prior
from .parallel import DEVICE
from .parallel_audit import synthetic
from .rapid_fit import RESERVE, count, folder
from .rapid_gate import validate
from .rapid_infer import FAMILIES, Engine, Method, build, methods
from .rapid_stats import read_result
from .series import SEEDS, read

Bits = NDArray[np.uint8]


def score(e: Engine, grid: list[Method], x: Tensor) -> tuple[Tensor, Tensor, Tensor, Bits]:
    # Share only identical embedding calls within a full-accuracy batch. No timing path shares computation.
    old_fine, old_both = grid[0].embed(x), grid[1].embed(x)
    raw, both = grid[2].embed(x), grid[3].embed(x)
    inputs = (old_fine, old_both, raw, both, raw, raw, both)
    masks: list[Tensor] = []
    predictions: list[Tensor] = []
    margins: list[Tensor] = []
    for k, m in enumerate(grid):
        v = inputs[k % len(FAMILIES)]
        mask = m.select(x,v)
        masks.append(mask)
        logits = m.classify(m.pack(v,mask)).float()
        predictions.append(logits.argmax(1))
        margins.append(-logits.topk(2,1).values.diff(dim=1).squeeze(1))
    shape = (len(e.spec.taus),len(FAMILIES),len(x))
    y = torch.stack(predictions).view(*shape).transpose(0,1)
    confidence = torch.stack(margins).view(*shape).transpose(0,1)
    valid = torch.stack(masks).view(*shape,8,49,5).transpose(0,1)
    lengths = valid.sum((3,4,5))
    if (not torch.isfinite(confidence).all() or not torch.equal(valid[0],valid[2])
            or not (valid[:,:,:,0,:,:1] | valid[:,:,:,0,:,1:]).all()
            or (valid[...,0] & valid[...,1:].any(-1)).any()):
        raise ValueError(f"Nonfinite scores, different RLT masks, or coverage error on {e.spec.case}")
    for index, q in ((5,e.quotas),(6,e.full_quotas)):
        counts = valid[index,...,0].sum((2,3))
        if (not torch.equal(lengths[index],lengths.new_tensor([z.tokens for z in q])[:,None].expand_as(counts))
                or not torch.equal(counts,counts.new_tensor([z.parents for z in q])[:,None].expand_as(counts))):
            raise ValueError(f"Fixed region counts violated in {FAMILIES[index]}")
    bits = np.packbits(valid.flatten(3).cpu().numpy(),axis=-1)
    return y.cpu(),lengths.cpu(),confidence.cpu(),bits


@torch.no_grad()
def evaluate(s: Spec) -> None:
    seed_all(s.seed)
    e = build(s)
    out = folder(s)
    lock = read(out / "locked.json")
    ids = lock["train_ids"]+lock["calibration_ids"]+lock["validation_ids"]
    if len(ids) != len(set(ids)) or len(ids) != count(s)+RESERVE+512:
        raise ValueError(f"Overlapping development inputs at {out}")
    norm = Normalizer(DEVICE)
    n = FINAL_SIZE[s.protocol.corpus] % 32
    grids = {b:methods(e,b) for b in sorted({32,n,7}-{0})}
    order = [(i,k) for i in range(len(s.taus)) for k in FAMILIES]
    if any([(m.index,m.name) for m in grid] != order for grid in grids.values()):
        raise ValueError("Unexpected evaluation order")
    extra = training(s,count(s)+RESERVE)[-32:]
    frames,_,names = next(batches(s,extra,32,0))
    if list(names) != lock["validation_ids"][-32:]:
        raise ValueError("Training-only verification cohort changed")
    with autocast(DEVICE,True):
        for group in (frames,synthetic(),frames[:n]):
            if len(group):
                print(json.dumps({"preflight":validate(e,grids[len(group)],norm(group)[0])}))
    items = evaluation(s)
    if set(ids) & {Path(path).stem for path,_ in items}:
        raise ValueError(f"Study input leaked into evaluation at {out}")
    predictions: list[Tensor] = []
    lengths: list[Tensor] = []
    margins: list[Tensor] = []
    masks: list[Bits] = []
    names_seen: list[str] = []
    labels: list[Tensor] = []
    for frames, y, names in batches(s,items,32,3):
        with autocast(DEVICE,True):
            pred,c,margin,mask = score(e,grids[len(frames)],norm(frames)[0])
        predictions.append(pred)
        lengths.append(c)
        margins.append(margin)
        masks.append(mask)
        names_seen.extend(names)
        labels.append(y)
        if len(names_seen)%512==0 or len(names_seen)==len(items):
            print(json.dumps({"verified_clips":len(names_seen),"total":len(items)}))
    file = out / "accuracy.npz"
    if file.exists():
        raise FileExistsError(file)
    tmp = out / f"accuracy_{os.getpid()}.tmp"
    with tmp.open("xb") as stream:
        np.savez_compressed(stream,ids=names_seen,labels=torch.cat(labels).numpy(),families=FAMILIES,
                            predictions=torch.cat(predictions,2).numpy(),lengths=torch.cat(lengths,2).numpy(),
                            margins=torch.cat(margins,2).numpy(),masks=np.concatenate(masks,axis=2),
                            lock=digest(out/"locked.json"),code=digest(Path(__file__)),
                            historical=digest(prior(s)/"accuracy.npz"),taus=s.taus,fractions=s.fractions)
    read_result(tmp,s.case)
    tmp.rename(file)
    print(json.dumps({"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"sha256":digest(file),
                      "completed":s.case,"seed":s.seed}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    evaluate(spec(args.case,args.seed))
