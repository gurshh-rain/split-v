"""Frozen teacher and clip manifests for the RTX 5070 student study."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from splitv.budgets import SS_FRACTIONS, UCF_TAUS, calibration_items
from splitv.cuda_benchmark import POLICY
from splitv.study_data import Item, Protocol, SSv2Clips, centre_dataset, evaluation_items, subset
from splitv.video_data import AVIClips, _worker_init

from .job import ROOT, digest
from .parallel import TARGETS
from .series import ORIG, SEEDS, read

CASES = ("ucf101", "hmdb51_1", "hmdb51_2", "hmdb51_3", "ssv2")
DATA = Path("data")
CALIBRATION = 512
TRAIN_SIZE = {"ucf101": 9537, "hmdb51": 3570, "ssv2": 167173}
FINAL_SIZE = {"ucf101": 3783, "hmdb51": 1530, "ssv2": 24777}


class Spec(NamedTuple):
    case: str
    seed: int
    protocol: Protocol
    backbone: Path
    teacher: Path
    memory: bool
    taus: tuple[float, ...]
    fractions: tuple[float, ...]
    prices: tuple[float, ...]


def _verify(path: Path, expected: str) -> None:
    if digest(path) != expected:
        raise ValueError(f"File differs from the locked study input: {path}")


def _source(protocol: Protocol) -> Path:
    if protocol.corpus == "hmdb51":
        return ROOT / "hmdb51" / f"split{protocol.split}"
    if protocol.corpus == "ssv2":
        return ROOT / "stage4/full"
    raise ValueError(f"Expected a transfer protocol, got {protocol}")


def _original(seed: int) -> Spec:
    stem = POLICY + "_nomem" + (f"_s{seed}" if seed else "")
    model, teacher, settings = ORIG / "backbone.pt", ORIG / f"{stem}.pt", ORIG / "eval_phase6_ablation.json"
    manifest: list[dict[str, str]] = json.loads(Path("records/m5-inputs.json").read_text("utf-8-sig"))
    hashes = {row["name"]: row["sha256"] for row in manifest}
    for path in (model, teacher, settings):
        _verify(path, hashes[path.name])
    knobs: dict[str, float] = read(settings)["splitv_mu"][stem]
    if set(knobs) != set(TARGETS):
        raise ValueError(f"Unexpected original target grid in {settings}")
    return Spec("ucf101", seed, Protocol("ucf101", 1, 4, False, 1.), model, teacher, False, UCF_TAUS,
                tuple(map(float, TARGETS)), tuple(knobs[k] for k in TARGETS))


def spec(case: str, seed: int) -> Spec:
    """Check the exact original backbone, selector and training-only prices for this split and seed."""
    if case not in CASES or seed not in SEEDS:
        raise ValueError(f"Invalid study case or seed: {case}, {seed}")
    if case == "ucf101":
        return _original(seed)
    protocol = (Protocol("ssv2", 1, 4, True, 1.) if case == "ssv2"
                else Protocol("hmdb51", int(case[-1]), 4, False, 1.))
    folder = _source(protocol)
    path = folder / "locked.json"
    locks = (read(folder / "analysis_lock.json") if case == "ssv2"
             else read(folder.parent / "analysis_lock.json")["locks"])
    _verify(path, locks[path.as_posix()])
    lock = read(path)
    name = f"splitv_s{seed}"
    model, teacher, settings = folder / f"backbone_s{seed}.pt", folder / f"{name}.pt", folder / f"fit_s{seed}.json"
    for file in (model, teacher, settings):
        _verify(file, lock["sha256"][file.as_posix()])
    fit = read(settings)
    if (lock["phase"] != "final" or fit["phase"] != "fit" or lock["protocol"] != protocol._asdict()
            or fit["protocol"] != lock["protocol"]):
        raise ValueError(f"Protocol mismatch between {settings} and {path}")
    taus = tuple(row["tau"] for row in fit["grid"])
    fractions = tuple(row["fraction"] for row in fit["grid"])
    prices = tuple(row["mu"] for row in fit["knobs"][name])
    result = Spec(case, seed, protocol, model, teacher, True, taus, fractions, prices)
    if (len(taus) != len(prices) or not np.isfinite(taus + fractions + prices).all()
            or (case == "ssv2" and (len(taus) != len(SS_FRACTIONS)
                                    or not np.allclose(fractions, SS_FRACTIONS, atol=2e-6, rtol=0)))
            or (case != "ssv2" and taus != UCF_TAUS)
            or fit["calibration_ids"] != _ids(calibration(result))):
        raise ValueError(f"Unexpected fitting cohort or grid in {settings}")
    return result


def _ids(items: list[Item]) -> list[str]:
    return [Path(path).stem for path, _ in items]


@cache
def _eligible(protocol: Protocol) -> tuple[Item, ...]:
    """Keep the seed-0 fitting permutation shared with the existing calibration procedure."""
    size = TRAIN_SIZE[protocol.corpus]
    items = calibration_items(DATA, protocol, size)
    if len(set(_ids(items))) != size:
        raise ValueError(f"Duplicate training identities for {protocol}")
    return tuple(items)


def calibration(s: Spec) -> list[Item]:
    return list(_eligible(s.protocol)[:CALIBRATION])


def training(s: Spec, count: int) -> list[Item]:
    """Draw a reproducible nested sample disjoint from calibration, development and final clips."""
    items = _eligible(s.protocol)
    if not 0 < count <= len(items) - CALIBRATION:
        raise ValueError(f"Requested {count} training examples for {s.case}, maximum {len(items) - CALIBRATION}")
    return list(items[CALIBRATION:CALIBRATION + count])


def evaluation(s: Spec) -> list[Item]:
    """Open the official test split (SSv2 official validation) only for locked evaluation."""
    items = evaluation_items(DATA, s.protocol, "final")
    ids = _ids(items)
    source = (ROOT / "features/accuracy.npz" if s.case == "ucf101" else _source(s.protocol) / "joint.npz")
    with np.load(source) as prior:
        if (len(items) != FINAL_SIZE[s.protocol.corpus] or len(set(ids)) != len(ids)
                or ids != prior["ids"].tolist() or [y for _, y in items] != prior["labels"].tolist()
                or set(ids).intersection(_ids(list(_eligible(s.protocol))))):
            raise ValueError(f"Final manifests differ or overlap fitting data for {s.case} at {source}")
    return items


def timing(s: Spec) -> list[Item]:
    """Reserve the first 64 slots for warmup and time the same remaining 448 at every batch size."""
    items = subset(evaluation(s), 512)
    if s.case == "ucf101":
        path = ROOT / "parallel/identity.csv"
        _verify(path, read(path.with_suffix(".json"))["manifest"])
        with path.open(encoding="utf-8", newline="") as f:
            expected = {int(row["sample_index"]): Path(row["id"]).stem
                        for row in csv.DictReader(f) if row["sample_index"]}
        if expected != dict(enumerate(_ids(items))):
            raise ValueError(f"Timing identities differ from {path}")
    return items


class IdentifiedClips(Dataset[tuple[Tensor, int, str]]):
    """Return each decoded sample's filename from the worker's actual backing dataset."""

    def __init__(self, items: list[Item], protocol: Protocol) -> None:
        source = centre_dataset(items, protocol)
        if not isinstance(source, (AVIClips, SSv2Clips)) or source.items != items:
            raise ValueError(f"Unexpected clip dataset or order for {protocol}")
        self.source = source

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> tuple[Tensor, int, str]:
        path, label = self.source.items[index]
        clip, target = self.source[index]
        if target != label or clip.shape != (16, 224, 224, 3) or clip.dtype != torch.uint8:
            raise ValueError(f"Worker returned unexpected pixels or class for {path}")
        return clip, target, Path(path).stem


def batches(s: Spec, items: list[Item], bs: int, workers: int) -> Iterator[tuple[Tensor, Tensor, list[str]]]:
    """Validate delivered IDs and labels against the supplied manifest, including partial batches."""
    expected = _ids(items)
    if not items or len(set(expected)) != len(items):
        raise ValueError(f"Empty or duplicate items for {s.case}")
    loader = DataLoader(IdentifiedClips(items, s.protocol), batch_size=bs, num_workers=workers, shuffle=False,
                        in_order=True, drop_last=False, worker_init_fn=_worker_init,
                        generator=torch.Generator().manual_seed(0))
    offset = 0
    for clips, labels, names in loader:
        end = offset + len(clips)
        if list(names) != expected[offset:end] or labels.tolist() != [y for _, y in items[offset:end]]:
            raise ValueError(f"Out-of-order identities or labels for {s.case} at offset {offset}")
        yield clips, labels, list(names)
        offset = end
    if offset != len(items):
        raise ValueError(f"Received {offset} of {len(items)} expected clips for {s.case}")
