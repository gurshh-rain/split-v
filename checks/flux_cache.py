"""Short-lived, local evaluation pixels bound to ordered decoder identities and checksums."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from .flux_fit import BASE
from .job import digest
from .lean_data import CASES, Spec, batches, evaluation, spec
from .series import read

CHUNK = 256
SHAPE = (16,224,224,3)
PIXELS = Path("data/processed/flux")
MANIFEST = BASE/"pixels"


class Chunk(NamedTuple):
    path: Path
    count: int
    sha256: str


def load(s: Spec) -> tuple[list[Chunk],list[str],list[int]]:
    path = MANIFEST/f"{s.case}.json"
    doc = read(path)
    items = evaluation(s)
    ids = [Path(name).stem for name,_ in items]
    labels = [y for _,y in items]
    if (doc["ids"]!=ids or doc["labels"]!=labels or doc["case"]!=s.case or doc["code"]!=digest(Path(__file__))
            or len(set(ids))!=len(ids) or len(doc["hashes"])!=(len(ids)+CHUNK-1)//CHUNK):
        raise ValueError(f"Evaluation manifest differs at {path}")
    chunks = [Chunk(PIXELS/s.case/f"{i}.bin",min(CHUNK,len(ids)-i*CHUNK),key)
              for i,key in enumerate(doc["hashes"])]
    return chunks,ids,labels


def pixels(record: Chunk) -> Tensor:
    data = np.fromfile(record.path,dtype=np.uint8)
    if hashlib.sha256(data).hexdigest()!=record.sha256:
        raise ValueError(f"Decoder output changed at {record.path}")
    return torch.from_numpy(data.reshape(record.count,*SHAPE))


def prepare(s: Spec) -> None:
    folder = PIXELS/s.case
    folder.mkdir(parents=True,exist_ok=True)
    MANIFEST.mkdir(parents=True,exist_ok=True)
    items = evaluation(s)
    ids: list[str] = []
    labels: list[int] = []
    hashes: list[str] = []
    for x,y,names in batches(s,items,16,2):
        offset = len(ids)%CHUNK
        if offset==0:
            chunk = torch.empty((min(CHUNK,len(items)-len(ids)),*SHAPE),dtype=torch.uint8)
        chunk[offset:offset+len(x)].copy_(x)
        ids.extend(names)
        labels.extend(y.tolist())
        if offset+len(x)==len(chunk):
            path = folder/f"{len(hashes)}.bin"
            key = hashlib.sha256(chunk.numpy()).hexdigest()
            if path.exists():
                if digest(path)!=key:
                    raise ValueError(f"Previous decode differs at {path}")
            else:
                tmp = path.with_suffix(".tmp")
                with tmp.open("xb") as stream:
                    chunk.numpy().tofile(stream)
                tmp.rename(path)
            hashes.append(key)
            print(json.dumps({"case":s.case,"verified":len(ids),"total":len(items)}),flush=True)
    path = MANIFEST/f"{s.case}.json"
    with path.open("x",encoding="utf8") as f:
        json.dump({"ids":ids,"labels":labels,"case":s.case,"hashes":hashes,"code":digest(Path(__file__))},f)
    load(s)
    print(json.dumps({"peak_allocated_bytes":0,"sha256":digest(path),"case":s.case,"clips":len(ids)}))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case",choices=CASES)
    args = parser.parse_args()
    prepare(spec(args.case,0))
