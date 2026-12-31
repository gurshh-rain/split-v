"""Estimate SSv2 global affine motion on the same 16-frame centre views as the classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .camera_motion import MAX_PX, clip_motion, clip_stat
from .study_data import Item, Protocol, centre_loader, evaluation_items, subset


class Motion(NamedTuple):
    ids: NDArray[np.str_]
    labels: NDArray[np.int64]
    pairs: NDArray[np.float32]
    displacement: NDArray[np.float64]
    explained: NDArray[np.float32]


def motion(items: list[Item], protocol: Protocol, workers: int) -> Motion:
    """Discard failed frame pairs as in Phase 5. Retain all raw fits and explicitly flag invalid clips."""
    pairs: list[Tensor] = []
    explained: list[Tensor] = []
    loader = centre_loader(items, protocol, 8, workers)
    for i, (clips, _) in enumerate(loader):
        _, _, fraction, d = clip_motion(clips)
        pairs.append(d)
        explained.append(fraction)
        if (i + 1) % 100 == 0:
            print(json.dumps({"motion_batch": i + 1, "batches": len(loader)}), flush=True)
    values: NDArray[np.float32] = torch.cat(pairs).numpy()
    if values.shape != (len(items), 15):
        raise ValueError(f"Expected 15 frame pairs per video, got {values.shape}")
    result = Motion(np.array([Path(path).stem for path, _ in items]), np.array([label for _, label in items]),
                    values, clip_stat(values), torch.cat(explained).numpy())
    print(json.dumps({"clips": len(items), "failed_pairs": int((~np.isfinite(values) | (values > MAX_PX)).sum()),
                      "no_valid_pairs": int((~np.isfinite(result.displacement)).sum())}), flush=True)
    return result


def training_thresholds(folder: Path, protocol: Protocol, workers: int) -> None:
    """Use the same 1,000-example sample size and NumPy seed 1234 as the original UCF101 split."""
    train: list[Item] = evaluation_items(Path("data"), protocol, "fit")
    data = motion(subset(train, 1000), protocol, workers)
    cuts: NDArray[np.float64] = np.nanquantile(data.displacement, [1/3, 2/3])
    if len(data.ids) != 1000 or not np.isfinite(cuts).all() or cuts[0] >= cuts[1]:
        raise ValueError(f"Cannot define distinct camera-motion thirds on training clips: {cuts}")
    with (folder / "motion_train.npz").open("xb") as f:
        np.savez_compressed(f, **data._asdict(), cuts=cuts, sample_seed=1234, fraction=protocol.fraction)
    print(json.dumps({"training_terciles_px_per_sampled_step": cuts.tolist()}))


def measure_views(folder: Path, protocol: Protocol, workers: int) -> None:
    """Compute metadata once, after the joint predictions. No model or budget is refitted here."""
    meta = json.loads((folder / "joint.json").read_text("utf-8"))
    expected: str = "dev" if protocol.fraction == 0.2 else "final"
    if meta["phase"] != expected or meta["protocol"] != protocol._asdict():
        raise ValueError(f"Wrong prediction set for {folder}, expected {expected} with {protocol}")
    with np.load(folder / "motion_train.npz") as training, np.load(folder / "joint.npz") as joint:
        if float(training["fraction"]) != protocol.fraction or np.intersect1d(training["ids"], joint["ids"]).size:
            raise ValueError(f"Invalid camera calibration source in {folder}")
        items = evaluation_items(Path("data"), protocol, meta["phase"])
        ids: list[str] = [Path(path).stem for path, _ in items]
        labels: list[int] = [label for _, label in items]
        if not np.array_equal(ids, joint["ids"]) or not np.array_equal(labels, joint["labels"]):
            raise ValueError(f"Motion inputs and predictions differ in {folder}")
    data = motion(items, protocol, workers)
    with (folder / "motion_views.npz").open("xb") as f:
        np.savez_compressed(f, **data._asdict())


def main() -> None:
    tasks = {"thresholds": training_thresholds, "views": measure_views}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tasks)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--fraction", type=float, choices=(0.2, 1.0), required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    tasks[args.task](args.folder, Protocol("ssv2", 1, 4, True, args.fraction), args.workers)


if __name__ == "__main__":
    main()
