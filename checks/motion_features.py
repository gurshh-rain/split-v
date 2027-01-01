"""Fixed activity diagnostics, independent of the camera annotations and the target grid."""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from splitv.lean_features import compile_motion, motion
from splitv.video_data import Normalizer

from .flux_cache import SHAPE
from .job import digest
from .lean_data import CASES
from .motion_cache import DATA, ROOT
from .parallel import DEVICE
from .series import read

OUT = Path("reports/motion_study")


class Signals(NamedTuple):
    total: Tensor
    hot: Tensor
    peak: Tensor


class Bounds(NamedTuple):
    quiet: int
    median: int
    busy: int


def signals(raw: Tensor) -> Signals:
    changes = raw[:,1:]>0.4
    regional = changes.sum((1,3),dtype=torch.int32)
    return Signals(regional.sum(1,dtype=torch.int32),regional.amax(1),
                   changes.sum((2,3),dtype=torch.int32).amax(1))


def quiet(x: Signals, cuts: Bounds) -> Tensor:
    return (x.total<=cuts.quiet)&(x.hot<24)&(x.peak<80)


def groups(x: Signals, cuts: Bounds) -> dict[str,Tensor]:
    return {"calm":quiet(x,cuts),"localized":(x.total<=cuts.median)&(x.hot>=24),
            "burst":(x.peak>=80)&(x.peak*3>=x.total),"busy":x.total>=cuts.busy}


def foreground(raw: Tensor) -> Tensor:
    """Protect a persistent single child even if its other three neighbours stay static."""
    return (raw[:,1:]>.8).sum(1,dtype=torch.int32).amax((1,2))>=6


def protected_groups(raw: Tensor, cuts: Bounds) -> dict[str,Tensor]:
    x = signals(raw)
    base = groups(x,cuts)
    small = foreground(raw)
    return {**base,"calm":base["calm"]&~small,
            "localized":base["localized"]|((x.total<=cuts.median)&small)}


def development(case: str, i: int) -> Tensor:
    path = DATA/case/f"{i}.bin"
    frames = np.fromfile(path,dtype=np.uint8)
    if digest(path)!=read(path.parent/"manifest.json")["hashes"][i]:
        raise ValueError(f"Development input changed at {path}")
    return torch.from_numpy(frames.reshape(64,*SHAPE))


@torch.no_grad()
def calibrate(case: str) -> None:
    op = compile_motion()
    norm = Normalizer(DEVICE)
    case_dir = ROOT/case
    case_dir.mkdir(exist_ok=True,parents=True)
    manifest = DATA/case/"manifest.json"
    raw = torch.cat([motion(op,norm(development(case,i))[0]) for i in range(len(read(manifest)["hashes"]))])
    x = signals(raw)
    bounds = Bounds(*(int(v) for v in np.quantile(x.total[:512].cpu().numpy(),[.35,.5,.7])))
    counts = {name:int(mask[:512].sum()) for name,mask in groups(x,bounds).items()}
    np.savez_compressed(case_dir/"train.npz",raw=raw.cpu().numpy(),bounds=bounds,manifest=digest(manifest))
    print(json.dumps({"case":case,"cuts":bounds,"counts":counts}),flush=True)


if __name__=="__main__":
    for name in CASES:
        calibrate(name)
