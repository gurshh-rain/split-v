"""Measure source duration and single-worker input preparation on fitting clips only."""

from __future__ import annotations

import json
import time
from pathlib import Path

import av
import numpy as np
import torch
from torch.utils.data import Dataset

from splitv.study_data import Protocol, SSv2Clips, hmdb_dataset, partitions, subset
from splitv.video_data import UCF101Clips


def source(path: str) -> tuple[int, float, float]:
    with av.open(path) as video:
        stream = video.streams.video[0]
        stream.cctx.thread_count = 1
        if not stream.average_rate or video.duration is None:
            raise ValueError(f"Missing video duration for {path}")
        seconds: float = video.duration / av.time_base
        frames: int = sum(1 for _ in video.decode(stream))
        return frames, seconds, float(stream.average_rate)


def distribution(values: list[float]) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "p90": float(np.quantile(values, 0.90))}


def measure(protocol: Protocol) -> dict:
    eligible, _ = partitions(Path("data"), protocol)
    selected = subset(eligible, 512)
    loader: Dataset
    if protocol.corpus == "ucf101":
        loader = UCF101Clips(selected, True, stride=4)
    elif protocol.corpus == "hmdb51":
        loader = hmdb_dataset(selected, protocol, "augment")
    else:
        loader = SSv2Clips(selected, "augment")
    for i in range(8):
        loader[i]
    durations: list[float] = []
    for i in range(len(selected)):
        start: float = time.perf_counter()
        x, _ = loader[i]
        durations.append((time.perf_counter() - start) * 1000)
        if x.shape != (16, 224, 224, 3):
            raise ValueError(f"Unexpected input shape at {selected[i][0]}: {x.shape}")
    observations = [source(p) for p, _ in selected]
    record: dict = {"corpus": protocol.corpus, "n": len(selected), "eligible": len(eligible),
                    "frames": distribution([float(r[0]) for r in observations]),
                    "seconds": distribution([r[1] for r in observations]),
                    "fps": distribution([r[2] for r in observations]),
                    "loader_ms": distribution(durations), "serial_clips_s": 1000 / float(np.mean(durations))}
    print(json.dumps(record), flush=True)
    return record


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(5070)
    data = [measure(Protocol(c, 1, 4, c != "hmdb51", 1.0)) for c in ("ucf101", "ssv2", "hmdb51")]
    with Path("records/clip-lengths.json").open("x", encoding="utf-8") as f:
        json.dump({"n_per_corpus": 512, "sampling_seed": 1234, "augmentation_seed": 5070,
                   "cpu_worker": 1, "warmup_items": 8, "observations": data}, f, indent=2)


if __name__ == "__main__":
    main()
