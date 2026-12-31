"""Data boundaries for the 5070 experiments. Training monitors never read official evaluation examples."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Literal, NamedTuple, TypedDict

import av
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .video_data import AVIClips, UCF101Clips, _worker_init, ucf101_items

Item = tuple[str, int]
Corpus = Literal["ucf101", "ssv2", "hmdb51"]
CLASSES: dict[Corpus, int] = {"ucf101": 101, "ssv2": 174, "hmdb51": 51}
Phase = Literal["fit", "dev", "final"]
SSV2_HF = "MCG-NJU/videomae-small-finetuned-ssv2"


class Protocol(NamedTuple):
    corpus: Corpus
    split: int
    stride: int
    holdout: bool
    fraction: float


class SSRow(TypedDict):
    id: str
    template: str


def protocol_from_args(args: argparse.Namespace) -> Protocol:
    return Protocol(getattr(args, "dataset", "ucf101"), args.split, args.stride,
                    getattr(args, "holdout", False), getattr(args, "fraction", 1.0))


def checkpoint_protocol(path: Path) -> Protocol:
    return protocol_from_args(argparse.Namespace(**torch.load(path, map_location="cpu", weights_only=True)["args"]))


def validate_protocol(path: Path, expected: Protocol) -> None:
    observed: Protocol = checkpoint_protocol(path)
    if observed != expected:
        raise ValueError(f"Checkpoint {path} uses {observed}, expected {expected}")


def group_id(path: str) -> int:
    match = re.search(r"_g(\d{2})_c\d+\.avi$", path)
    if match is None:
        raise ValueError(f"Unrecognized UCF101 group in {path}")
    return int(match.group(1))


def hmdb_items(root: Path, protocol: Protocol, use: Literal["fit", "final"]) -> list[Item]:
    """Read official 70/30 membership. Exclude the unused rows separately for each split."""
    if protocol.split not in (1, 2, 3) or protocol.holdout or protocol.fraction != 1.0:
        raise ValueError(f"HMDB51 requires one complete official split, got {protocol}")
    base = root / "raw/hmdb51"
    members: list[Item] = []
    files = sorted((base / "testTrainMulti_7030_splits").glob(f"*_test_split{protocol.split}.txt"))
    if len(files) != CLASSES["hmdb51"]:
        raise ValueError(f"Incomplete HMDB51 annotation set at {base}")
    tag: str = {"fit": "1", "final": "2"}[use]
    for label, file in enumerate(files):
        action: str = file.name.split("_test_split")[0]
        rows = [line.rsplit(None, 1) for line in file.read_text("utf-8").splitlines() if line.strip()]
        chosen = [(str(base / "videos" / action / name), label) for name, item in rows if item == tag]
        if len(chosen) != {"fit": 70, "final": 30}[use]:
            raise ValueError(f"Wrong {use} count in {file}")
        members.extend(chosen)
    return members


def hmdb_dataset(items: list[Item], protocol: Protocol, view: Literal["augment", "centre"]) -> AVIClips:
    path = Path(items[0][0]).parents[2] / "frames.json"
    counts: dict[str, int] = json.loads(path.read_text("utf-8"))
    selected: dict[str, int] = {Path(p).stem: counts[Path(p).stem] for p, _ in items}
    if len(selected) != len(items) or min(selected.values()) < 1:
        raise ValueError(f"Missing or duplicate HMDB51 videos in {path}")
    return AVIClips(items, view == "augment", 16, protocol.stride, 224, selected)


def ssv2_items(root: Path, split: Literal["train", "validation"]) -> list[Item]:
    folder: Path = root / "raw/ssv2"
    labels: dict[str, str] = json.loads((folder / "labels/labels.json").read_text("utf-8"))
    rows: list[SSRow] = json.loads((folder / f"labels/{split}.json").read_text("utf-8"))
    if sorted(map(int, labels.values())) != list(range(174)):
        raise ValueError("Expected the official 174 SSv2 labels")
    return [(str(folder / "20bn-something-something-v2" / (row["id"] + ".webm")),
             int(labels[row["template"].replace("[", "").replace("]", "")])) for row in rows]


def partitions(root: Path, protocol: Protocol) -> tuple[list[Item], list[Item]]:
    """Return eligible fitting data and development data. Pilot selection happens after the split."""
    if protocol.corpus == "ucf101":
        items, _ = ucf101_items(root, protocol.split, True)
        dev: set[int] = {i for i, (path, _) in enumerate(items) if group_id(path) in (23, 24, 25)}
        if protocol.holdout and (protocol.split != 1 or len(dev) != 1584 or len(items) != 9537):
            raise ValueError("The group 23–25 protocol requires unmodified UCF101 split 1")
    elif protocol.corpus == "hmdb51":
        return hmdb_items(root, protocol, "fit"), []
    elif protocol.corpus == "ssv2":
        items = ssv2_items(root, "train")
        # Keep ten examples per class out of all local SSv2 fitting and calibration.
        order: np.ndarray = np.random.default_rng(5070).permutation(len(items))
        counts: list[int] = [0] * 174
        dev = set()
        for i in order.tolist():
            label: int = items[i][1]
            if counts[label] < 10:
                dev.add(i)
                counts[label] += 1
        if len(dev) != 1740 or not protocol.holdout:
            raise ValueError("SSv2 requires a 1,740-video development partition")
    else:
        raise ValueError(f"Unknown corpus {protocol.corpus}")
    if not protocol.holdout:
        dev = set()
    train: list[Item] = [item for i, item in enumerate(items) if i not in dev]
    if not 0 < protocol.fraction <= 1:
        raise ValueError("Training fraction must be in (0, 1]")
    if protocol.fraction < 1:
        keep: int = round(len(train) * protocol.fraction)
        indices: np.ndarray = np.sort(np.random.default_rng(1234).permutation(len(train))[:keep])
        train = [train[i] for i in indices]
    return train, [items[i] for i in sorted(dev)]


def evaluation_items(root: Path, protocol: Protocol, phase: Phase) -> list[Item]:
    if phase == "final":
        if protocol.corpus == "hmdb51":
            return hmdb_items(root, protocol, "final")
        if protocol.corpus == "ssv2":
            return ssv2_items(root, "validation")
        if protocol.holdout:
            raise ValueError("A UCF101 development backbone cannot be used in the final test protocol")
        return ucf101_items(root, protocol.split, False)[0]
    train, dev = partitions(root, protocol)
    if phase == "dev":
        if not dev:
            raise ValueError("Development evaluation requires a held-out backbone")
        return dev
    return train


def segment_centres(count: int) -> np.ndarray:
    return ((np.arange(16) + 0.5) * count / 16).astype(np.int64)


def sample_segments(count: int, rng: np.random.Generator) -> np.ndarray:
    """Sample one random frame per temporal segment, allowing repeated frames in very short clips."""
    width: int = count // 16
    if width == 0:
        return ((np.arange(16) + rng.random(16)) * count / 16).astype(np.int64)
    return np.arange(16) * width + rng.integers(width, size=16)


class SSv2Clips(Dataset[tuple[Tensor, int]]):
    """Read official VP9 clips without horizontal flips, preserving directional labels."""

    def __init__(self, items: list[Item], view: Literal["augment", "centre"]) -> None:
        self.items = items
        self.view = view
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        path, label = self.items[index]
        with av.open(path) as video:
            stream: av.video.stream.VideoStream = video.streams.video[0]
            stream.cctx.thread_count = 1
            frames: list[av.VideoFrame] = list(video.decode(stream))
        if not frames or any(frame.is_corrupt for frame in frames):
            raise ValueError(f"Invalid video frames in {path}")
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % 2**63)
        h, w = frames[0].height, frames[0].width
        scale: float = 224 / min(h, w)
        height, width = round(h * scale), round(w * scale)
        if self.view == "augment":
            offsets: np.ndarray = sample_segments(len(frames), self._rng)
            top, left = int(self._rng.integers(height - 223)), int(self._rng.integers(width - 223))
        else:
            offsets = segment_centres(len(frames))
            top, left = (height - 224) // 2, (width - 224) // 2
        pixels: np.ndarray = np.stack([
            frames[i].reformat(width=width, height=height, format="rgb24").to_ndarray()[
                top:top + 224, left:left + 224] for i in offsets
        ])
        return torch.from_numpy(pixels), label


def centre_dataset(items: list[Item], protocol: Protocol) -> Dataset[tuple[Tensor, int]]:
    if protocol.corpus == "hmdb51":
        return hmdb_dataset(items, protocol, "centre")
    if protocol.corpus == "ssv2":
        return SSv2Clips(items, "centre")
    return UCF101Clips(items, False, stride=protocol.stride)


def subset(items: list[Item], limit: int | None) -> list[Item]:
    if limit is None or limit >= len(items):
        return items
    if limit < 1:
        raise ValueError(f"Invalid subset size {limit}")
    return [items[i] for i in np.sort(np.random.default_rng(1234).permutation(len(items))[:limit])]


def centre_loader(items: list[Item], protocol: Protocol, batch: int, workers: int) -> DataLoader:
    return DataLoader(centre_dataset(items, protocol), batch_size=batch, num_workers=workers,
                      worker_init_fn=_worker_init, generator=torch.Generator().manual_seed(0))


def timed_batches(loader: Iterable[tuple[Tensor, Tensor]], phase: str, epoch: int) -> Iterator[tuple[Tensor, Tensor]]:
    """Observe host time spent obtaining batches without extra synchronization or prefetch changes."""
    start: float = time.perf_counter()
    before: float = start
    waits: list[float] = []
    for batch in loader:
        ready: float = time.perf_counter()
        waits.append(ready - before)
        yield batch
        before = time.perf_counter()
    count: int = len(waits)
    if not count:
        return
    duration: float = time.perf_counter() - start - waits[0]
    print(json.dumps({"input_wait": {"phase": phase, "epoch": epoch, "batches": count,
                                     "startup_s": waits[0], "steady_s": duration,
                                     "wait_s": sum(waits[1:]),
                                     "wait_pct": 100 * sum(waits[1:]) / duration,
                                     "p95_ms": float(np.percentile(waits[1:], 95)) * 1000 if count > 1 else None}}),
          flush=True)


def fit_loaders(root: Path, protocol: Protocol, batch: int, workers: int, limit: int | None,
                seed: int, monitor_size: int) -> tuple[DataLoader, DataLoader]:
    train, dev = partitions(root, protocol)
    chosen: list[Item] = subset(train, limit)
    if len(chosen) < batch:
        raise ValueError(f"{len(chosen)} training clips cannot fill a batch of {batch}")
    dataset: Dataset[tuple[Tensor, int]]
    if protocol.corpus == "ssv2":
        dataset = SSv2Clips(chosen, "augment")
    elif protocol.corpus == "hmdb51":
        dataset = hmdb_dataset(chosen, protocol, "augment")
    else:
        dataset = UCF101Clips(chosen, True, stride=protocol.stride)
    loader: DataLoader = DataLoader(dataset, batch_size=batch, shuffle=True, num_workers=workers,
                                    persistent_workers=workers > 0, drop_last=True, worker_init_fn=_worker_init,
                                    prefetch_factor=4 if workers > 0 else None,
                                    generator=torch.Generator().manual_seed(seed))
    monitor: list[Item] = dev if protocol.holdout else chosen
    count: int = monitor_size if limit is None else min(monitor_size, limit // 2)
    return loader, centre_loader(subset(monitor, count), protocol, 16, 0)
