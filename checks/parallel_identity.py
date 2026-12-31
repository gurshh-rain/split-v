"""Verify the locked map-style loader's entire index-to-video mapping, independently of labels."""

from __future__ import annotations

import csv
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, SequentialSampler, default_collate
from torch.utils.data._utils.fetch import _MapDatasetFetcher

from splitv.study_data import Item, Protocol, centre_loader, checkpoint_protocol, subset
from splitv.video_data import AVIClips, UCF101Clips

from .benchmark_analysis import timed_subset
from .job import digest
from .parallel import OUT, final_items
from .series import completed
from .timing import ORIGINAL
from .ucf_details import CAMERA


def schedule(items: list[Item], protocol: Protocol, bs: int) -> list[str]:
    loader = centre_loader(items, protocol, bs, 6)
    dataset = loader.dataset
    if (type(loader) is not DataLoader or type(dataset) is not UCF101Clips
            or type(loader.sampler) is not SequentialSampler or type(loader.batch_sampler) is not BatchSampler
            or loader.batch_sampler.sampler is not loader.sampler or loader.drop_last or not loader.in_order
            or loader.num_workers != 6 or loader.collate_fn is not default_collate
            or dataset.train or dataset.stride != 4 or dataset.num_frames != 16 or dataset.crop != 224
            or type(dataset).__getitem__ is not AVIClips.__getitem__ or hasattr(dataset, "__getitems__")):
        raise ValueError("Check dataset, sampler, collation and worker ordering before pairing")
    batches = list(loader.batch_sampler)
    indices = [i for batch in batches for i in batch]
    if indices != list(range(len(items))) or dataset.items != items:
        raise ValueError("The emitted index stream or item table is reordered")
    return [Path(dataset.items[i][0]).name for i in indices]


def main() -> None:
    meta = completed("parallel/accuracy")
    for path in ("checks/parallel.py", "checks/parallel_accuracy.py", "splitv/study_data.py", "splitv/video_data.py"):
        if digest(Path(path)) != meta["source_sha256"][path]:
            raise ValueError(f"Loader source changed during or after evaluation: {path}")
    protocol = checkpoint_protocol(ORIGINAL)
    items = final_items(protocol)
    ordered = schedule(items, protocol, 32)
    sample = schedule(subset(items, 512), protocol, 16)
    with np.load(CAMERA) as mac, np.load(OUT / "accuracy.npz") as result:
        reference = [Path(p).name for p in mac["test_paths"]]
        if (ordered != reference or len(set(ordered)) != 3783 or sample != [ordered[i] for i in timed_subset()]
                or [Path(p).stem for p in ordered] != result["ids"].tolist()
                or not np.array_equal(result["labels"], mac["test_labels"])):
            raise ValueError("The original manifest, saved predictions or timing cohort is misaligned")
    sampled = {name: j for j, name in enumerate(sample)}
    with (OUT / "identity.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "batch", "offset", "id", "label", "sample_index", "timed"])
        for i, name in enumerate(ordered):
            writer.writerow([i, i // 32, i % 32, name, items[i][1], sampled.get(name), sampled.get(name, -1) >= 64])
    files = {obj.__name__: digest(Path(inspect.getfile(obj))) for obj in
             (DataLoader, SequentialSampler, _MapDatasetFetcher, default_collate, UCF101Clips)}
    result = {"version": str(torch.__version__), "sampler": "SequentialSampler", "in_order": True, "workers": 6,
              "drop_last": False, "collate": "default_collate", "full_ids": len(ordered), "subset": len(sample),
              "verified_against": str(CAMERA), "sources": files, "manifest": digest(OUT / "identity.csv"),
              "accuracy_sha256": digest(OUT / "accuracy.npz")}
    with (OUT / "identity.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
