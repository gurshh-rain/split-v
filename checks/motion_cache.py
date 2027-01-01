"""Rehydrate the earlier centre crops without overwriting any original manifests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .flux_cache import SHAPE, load
from .job import digest
from .lean_data import CASES, batches, calibration, evaluation, spec, training
from .rapid_fit import RESERVE, count

ROOT = Path("runs/rtx5070/motion")
DATA = Path("data/processed/motion")


def restore(case: str) -> None:
    s = spec(case,0)
    chunks,ids,labels = load(s)
    items = evaluation(s)
    offsets = [0]
    todo: list[int] = []
    for i,c in enumerate(chunks):
        offsets.append(offsets[-1]+c.count)
        if c.path.exists():
            if digest(c.path)!=c.sha256:
                raise ValueError(f"Different pixels at {c.path}")
        else:
            todo.append(i)
    if not todo:
        return
    clips = [item for i in todo for item in items[offsets[i]:offsets[i+1]]]
    cursor = 0
    block = torch.empty((256,*SHAPE),dtype=torch.uint8)
    start = 0
    for pixels,y,names in batches(s,clips,16,4):
        i = todo[cursor]
        c = chunks[i]
        a = offsets[i]+start
        if ids[a:a+len(names)]!=names or labels[a:a+len(names)]!=y.tolist():
            raise ValueError(f"Unmatched clip at {case} {a}")
        block[start:start+len(names)].copy_(pixels)
        start += len(names)
        if start==c.count:
            values = block[:start].numpy()
            if hashlib.sha256(values).hexdigest()!=c.sha256:
                raise ValueError(f"Pixels differ from original at {case} chunk {i}")
            c.path.parent.mkdir(exist_ok=True,parents=True)
            tmp = c.path.with_suffix(".tmp")
            with tmp.open("xb") as f:
                values.tofile(f)
            tmp.rename(c.path)
            print(json.dumps({"case":case,"verified":i+1,"chunks":len(chunks)}),flush=True)
            start = 0
            cursor += 1
    if cursor!=len(todo):
        raise ValueError(f"Missing decoder batches for {case}")


def development(case: str) -> None:
    """The same 512 calibration identities and a disjoint training probe (128 on HMDB, 512 elsewhere)."""
    s = spec(case,0)
    fit = training(s,count(s)+RESERVE)
    candidates = training(s,len(fit)+512)[len(fit):] if s.protocol.corpus!="hmdb51" else fit[-RESERVE:]
    items = calibration(s)+candidates
    root = DATA/case
    root.mkdir(exist_ok=True,parents=True)
    ids = [Path(k).stem for k,_ in items]
    y = [v for _,v in items]
    if set(ids).intersection(load(s)[1]) or len(set(ids))!=len(ids):
        raise ValueError(f"Unexpected development overlap in {case}")
    for seed in (0,1,2):
        lock = json.loads((Path("runs/rtx5070/flux")/case/f"seed{seed}"/"locked.json").read_text())
        if lock["calibration_ids"]!=ids[:512] or set(ids[512:]).intersection(lock["train_ids"]):
            raise ValueError(f"Training split mismatch in {case} seed {seed}")
    hashes: list[str] = []
    for i,(x,_,_) in enumerate(batches(s,items,64,4)):
        key = hashlib.sha256(x.numpy()).hexdigest()
        path = root/f"{i}.bin"
        if not path.exists():
            with path.open("xb") as stream:
                x.numpy().tofile(stream)
        if key!=digest(path):
            raise ValueError(f"Development pixels differ at {path}")
        hashes.append(key)
    doc = {"ids":ids,"labels":y,"hashes":hashes}
    (root/"manifest.json").write_text(json.dumps(doc))
    print(json.dumps({"development":case,"samples":len(ids)}),flush=True)


if __name__=="__main__":
    for name in CASES:
        development(name)
    for name in CASES:
        restore(name)
