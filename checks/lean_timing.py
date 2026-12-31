"""Matched direct and separately synchronized CUDA trials for one locked case and seed."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from splitv.common import autocast
from splitv.cuda_benchmark import STEPS, stamp, utilization
from splitv.packed import forward_packed
from splitv.study_data import CLASSES, Item
from splitv.video_data import Normalizer
from splitv.video_vit import N_FULL, N_REGIONS, SLOTS, MixedVideoViT

from .benchmark_analysis import Row, write_table
from .job import digest
from .lean_data import CASES, Spec, batches, evaluation, spec, timing
from .lean_fit import folder as seed_folder
from .lean_infer import FAMILIES, Method, build, methods
from .parallel import BATCHES, DEVICE
from .parallel_timing import observe_load
from .series import SEEDS, read

N, PREFIX, REPEATS = 448, 64, 3
Mask = NDArray[np.uint8]
Record = dict[str, object]


class Point(NamedTuple):
    bs: int
    index: int
    name: str
    repeat: int


class Study(NamedTuple):
    s: Spec
    folder: Path
    items: list[Item]
    ids: list[str]
    labels: list[int]
    families: tuple[str, ...]
    accuracy_sha256: str
    source_sha256: str


class Batch(NamedTuple):
    durations: tuple[float, ...]
    pred: Tensor
    valid: Tensor


class Run(NamedTuple):
    start: int
    end: int
    seconds: NDArray[np.float64]
    pred: list[int]
    lengths: list[int]
    mask: Mask
    gpu: list[int]


def cohort(s: Spec) -> Study:
    folder = seed_folder(s)
    accuracy = folder / "accuracy.npz"
    if not accuracy.is_file():
        raise FileNotFoundError(f"Complete the locked full-set evaluation before timing: {accuracy}")
    items = timing(s)
    ids = [Path(p).stem for p, _ in items]
    labels = [y for _, y in items]
    official = evaluation(s)
    with np.load(accuracy) as data:
        families = tuple(data["families"].tolist())
        if (data["ids"].tolist() != [Path(p).stem for p, _ in official]
                or data["labels"].tolist() != [y for _, y in official] or len(items) != N + PREFIX
                or not np.allclose(data["taus"], s.taus)
                or not np.allclose(data["fractions"], s.fractions)
                or sorted(families) != sorted(FAMILIES)
                or data["predictions"].shape != data["lengths"].shape
                or data["predictions"].shape != (len(families), len(s.taus), len(official))):
            raise ValueError(f"Incomplete accuracy records or misaligned cohort at {accuracy}")
    files = [*Path("splitv").glob("*.py"), Path("checks/parallel_timing.py"), Path("checks/parallel_load.ps1"),
             Path("checks/lean_infer.py"), Path("checks/lean_data.py"), folder / "locked.json", Path(__file__)]
    signature = hashlib.sha256("".join(sorted(digest(p) for p in files)).encode()).hexdigest()
    return Study(s, folder, items, ids, labels, families, digest(accuracy), signature)


def schedule(study: Study) -> Iterator[Point]:
    """Keep each target's methods adjacent while rotating the batch, target and method order."""
    rng = random.Random(5070 + study.s.seed)
    for repeat in range(REPEATS):
        for bs in rng.sample(BATCHES, len(BATCHES)):
            for index in rng.sample(range(len(study.s.taus)), len(study.s.taus)):
                for name in rng.sample(study.families, len(study.families)):
                    yield Point(bs, index, name, repeat)


def trial_path(study: Study, p: Point) -> Path:
    return study.folder / "timing" / f"{p.bs}_{p.index}_{p.name}_{p.repeat}.json"


def mask_path(study: Study, p: Point) -> Path:
    return study.folder / "actions" / f"{p.bs}_{p.index}_{p.name}.npz"


def direct(model: MixedVideoViT, method: Method, x: Tensor) -> Batch:
    start = stamp()
    emb = method.embed(x)
    valid = method.select(x, emb)
    prediction = forward_packed(model, method.pack(emb, valid)).argmax(1)
    return Batch((stamp() - start,), prediction, valid)


def staged(model: MixedVideoViT, method: Method, x: Tensor) -> Batch:
    a = stamp()
    emb = method.embed(x)
    b = stamp()
    valid = method.select(x, emb)
    c = stamp()
    packed = method.pack(emb, valid)
    d = stamp()
    prediction = forward_packed(model, packed).argmax(1)
    return Batch((b - a, c - b, d - c, stamp() - d), prediction, valid)


def measure(model: MixedVideoViT, method: Method, frames: Tensor, bs: int, norm: Normalizer,
            step: Callable[[MixedVideoViT, Method, Tensor], Batch], gpu: Callable[[], int]) -> Run:
    """Time only the model. Take counters, save outputs and transfer results outside every interval."""
    start = time.time_ns()
    samples: list[Batch] = []
    readings: list[int] = []
    for i, pixels in enumerate(frames[PREFIX - 2 * bs:].split(bs)):
        x = norm(pixels)[0]
        with autocast(DEVICE, True):
            result = step(model, method, x)
        if i >= 2:
            samples.append(Batch(result.durations, result.pred, result.valid.clone()))
            readings.append(gpu())
    end = time.time_ns()
    valid = torch.cat([r.valid for r in samples]).cpu().numpy()
    if valid.shape != (N, SLOTS, N_REGIONS, 5) or valid.dtype != np.bool_:
        raise ValueError(f"Invalid mask shape or dtype at {method.name}, batch {bs}")
    return Run(start, end, np.asarray([r.durations for r in samples]),
               torch.cat([r.pred for r in samples]).tolist(), valid.sum((1, 2, 3)).tolist(),
               np.packbits(valid), readings)


def metadata(study: Study, p: Point) -> Record:
    s = study.s
    return {**p._asdict(), "case": s.case, "seed": s.seed, "tau": s.taus[p.index],
            "fraction": s.fractions[p.index], "n": N, "ids": study.ids[PREFIX:], "labels": study.labels[PREFIX:],
            "warmup_ids": study.ids[PREFIX - 2 * p.bs:PREFIX], "accuracy_sha256": study.accuracy_sha256,
            "source_sha256": study.source_sha256}


def read_mask(study: Study, p: Point) -> Mask:
    with np.load(mask_path(study, p)) as data:
        if data["ids"].tolist() != study.ids[PREFIX:]:
            raise ValueError(f"Wrong mask identities for {p}")
        return data["packed"]


def record(study: Study, p: Point, load: Path, a: Run, b: Run) -> Record:
    if a.pred != b.pred or a.lengths != b.lengths or not np.array_equal(a.mask, b.mask):
        raise ValueError(f"Direct and staged outputs differ at {p}")
    if p.repeat == 0:
        target = mask_path(study, p)
        if target.exists():
            if not np.array_equal(a.mask, read_mask(study, p)):
                raise ValueError(f"Unexpected existing action file at {target}")
        else:
            tmp = target.with_suffix(f".{os.getpid()}.tmp")
            with tmp.open("xb") as stream:
                np.savez_compressed(stream, ids=study.ids[PREFIX:], packed=a.mask)
            tmp.rename(target)
    row: Record = {**metadata(study, p), "load_file": load.name, "start_ns": min(a.start, b.start),
                   "end_ns": max(a.end, b.end), "direct_start_ns": a.start, "direct_end_ns": a.end,
                   "staged_start_ns": b.start, "staged_end_ns": b.end,
                   "predictions": a.pred, "lengths": a.lengths, "staged_predictions": b.pred,
                   "staged_lengths": b.lengths, "mask_sha256": hashlib.sha256(a.mask.tobytes()).hexdigest(),
                   "gpu_pct": float(np.mean(a.gpu + b.gpu)), "direct_gpu_pct": a.gpu, "staged_gpu_pct": b.gpu,
                   "ms_clip": float(a.seconds.sum() * 1000 / N), "batch_s": a.seconds[:, 0].tolist(),
                   "staged_ms": float(b.seconds.sum() * 1000 / N), "staged_batch_s": b.seconds.sum(1).tolist()}
    for key, values in zip(STEPS, b.seconds.T, strict=True):
        row[key + "_ms"] = float(values.sum() * 1000 / N)
        row[key + "_batch_s"] = values.tolist()
    return row


def check(study: Study, p: Point, row: Record) -> None:
    """Validate the saved provenance and actual output and duration arrays before skipping a trial."""
    if (any(row[k] != v for k, v in metadata(study, p).items())
            or not (study.folder / str(row["load_file"])).is_file()):
        raise ValueError(f"Timing identity, code, accuracy or telemetry differs at {p}")
    ranges = sorted((int(row[k + "_start_ns"]), int(row[k + "_end_ns"])) for k in ("direct", "staged"))
    if not (row["start_ns"] == ranges[0][0] < ranges[0][1] <= ranges[1][0] < ranges[1][1] == row["end_ns"]):
        raise ValueError(f"Malformed measurement windows at {p}")
    for key, limit in (("predictions", CLASSES[study.s.protocol.corpus]), ("lengths", N_FULL + 1)):
        data = np.asarray(row[key])
        if (data.shape != (N,) or data.dtype.kind not in "iu" or data.min() < 0 or data.max() >= limit
                or row["staged_" + key] != row[key]):
            raise ValueError(f"Invalid {key} at {p}")
    if p.repeat:
        first = read(trial_path(study, p._replace(repeat=0)))
        if any(row[k] != first[k] for k in ("predictions", "lengths", "mask_sha256")):
            raise ValueError(f"Output drift since first repeat at {p}")
    else:
        packed = read_mask(study, p)
        cells = np.unpackbits(packed).reshape(N, SLOTS, N_REGIONS, 5)
        if (hashlib.sha256(packed.tobytes()).hexdigest() != row["mask_sha256"]
                or cells.sum((1, 2, 3)).tolist() != row["lengths"] or not cells[:, 0].any(-1).all()
                or np.any(cells[..., 0] & cells[..., 1:].any(-1))):
            raise ValueError(f"Invalid masks or lengths at {p}")
    for key in ("direct_gpu_pct", "staged_gpu_pct"):
        readings = np.asarray(row[key])
        if readings.shape != (N // p.bs,) or not np.all((readings >= 0) & (readings <= 100)):
            raise ValueError(f"Invalid NVML samples at {p}")
    duration_keys = [("batch_s", "ms_clip")] + [(k + "_batch_s", k + "_ms") for k in ("staged", *STEPS)]
    for key, total in duration_keys:
        times = np.asarray(row[key])
        if (times.shape != (N // p.bs,) or not np.isfinite(times).all() or times.min() <= 0
                or not np.isclose(times.sum() * 1000 / N, row[total], rtol=1.e-10)):
            raise ValueError(f"Invalid {key} measurements at {p}")
    if not np.allclose(np.sum([row[k + "_batch_s"] for k in STEPS], 0), row["staged_batch_s"], rtol=1.e-10):
        raise ValueError(f"Staged intervals do not add up at {p}")


def pending(study: Study) -> list[Point]:
    points = list(schedule(study))
    unexpected = set((study.folder / "timing").glob("*.json")) - {trial_path(study, p) for p in points}
    if unexpected:
        raise ValueError(f"Unrecognized timing records: {unexpected}")
    todo: list[Point] = []
    for p in points:
        path = trial_path(study, p)
        if path.is_file():
            check(study, p, read(path))
        else:
            todo.append(p)
    return todo


def compare(study: Study) -> list[Row]:
    """Count cell differences on matching clips. Other repeats already matched the first by digest."""
    rows: list[Row] = []
    pairs = (("rlt", "fine_rlt"), ("parallel", "lean"))
    for left, right in pairs:
        if not {left, right}.issubset(study.families):
            continue
        for bs in BATCHES:
            for index in range(len(study.s.taus)):
                keys = (Point(bs, index, left, 0), Point(bs, index, right, 0))
                a, b = [read(trial_path(study, p)) for p in keys]
                before, after = [read_mask(study, p) for p in keys]
                changed = np.unpackbits(before ^ after).reshape(N, SLOTS, N_REGIONS, 5).any(-1)
                rows.append({"case": study.s.case, "seed": study.s.seed, "bs": bs, "index": index,
                             "tau": study.s.taus[index], "left": left, "right": right,
                             "cells": changed.size, "changed_cells": int(changed.sum()),
                             "changed_clips": int(changed.any((1, 2)).sum()),
                             **{"changed_" + k: int(np.count_nonzero(np.asarray(a[k]) != b[k]))
                                for k in ("predictions", "lengths")}})
    return rows


def validate(s: Spec) -> None:
    study = cohort(s)
    remaining = pending(study)
    if remaining:
        raise ValueError(f"{len(remaining)} timing repetitions missing for {s.case} seed {s.seed}")
    pairs = compare(study)
    if pairs:
        write_table(study.folder / "timing_pairs.csv", pairs)
    print(json.dumps({"case": s.case, "seed": s.seed, "validated": len(list(schedule(study))),
                      "changed_cells_between_variants": sum(int(r["changed_cells"]) for r in pairs)}))


@torch.no_grad()
def run(s: Spec) -> None:
    study = cohort(s)
    for subdir in ("actions", "timing"):
        (study.folder / subdir).mkdir(exist_ok=True)
    todo = pending(study)
    if todo:
        pixels = torch.empty((PREFIX + N, 16, 224, 224, 3), dtype=torch.uint8)
        offset = 0
        for frames, _, _ in batches(s, study.items, 16, 4):
            pixels[offset:offset + len(frames)].copy_(frames)
            offset += len(frames)
        engine = build(s)
        grids = {bs: {(m.index, m.name): m for m in methods(engine, bs)} for bs in BATCHES}
        wanted = {(i, family) for i in range(len(s.taus)) for family in study.families}
        if any(set(grid) != wanted for grid in grids.values()):
            raise ValueError("Available methods differ from those in the locked full evaluation")
        norm = Normalizer(DEVICE)
        load = study.folder / f"engine_{time.time_ns()}_{os.getpid()}.csv"
        with observe_load(load), utilization() as gpu:
            for p in todo:
                m = grids[p.bs][p.index, p.name]
                order = (direct, staged) if (p.index + p.repeat + s.seed) % 2 else (staged, direct)
                runs = {step: measure(engine.model, m, pixels, p.bs, norm, step, gpu) for step in order}
                row = record(study, p, load, runs[direct], runs[staged])
                check(study, p, row)
                path = trial_path(study, p)
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                with tmp.open("x", encoding="utf-8") as stream:
                    json.dump(row, stream, allow_nan=False)
                tmp.rename(path)
                print(json.dumps({**p._asdict(), "ms_clip": row["ms_clip"], "selection_ms": row["selection_ms"]}),
                      flush=True)
    validate(s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("seed", choices=SEEDS, type=int)
    args = parser.parse_args()
    run(spec(args.case, args.seed))
