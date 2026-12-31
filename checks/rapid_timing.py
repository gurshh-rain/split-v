"""Measure locked SPLIT-V and RLT implementations on the same 448 clips at every batch size.

The shared timing primitives place synchronization around the whole forward pass and separately
around each stage. Embedding deferred to pack is charged to assembly in the diagnostic pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from splitv.cuda_benchmark import stamp, utilization
from splitv.study_data import CLASSES
from splitv.video_data import Normalizer
from splitv.video_vit import N_FULL, N_REGIONS, SLOTS, MixedVideoViT

from .benchmark_analysis import Row, write_table
from .job import ROOT, digest
from .lean_data import CASES, Spec, batches, evaluation, spec, timing
from .lean_timing import (N, PREFIX, REPEATS, Batch, Mask as Mask, Point, Record, Run as Run, Study,
                          check as check_trial, mask_path, measure, metadata as metadata, pending as unmeasured,
                          read_mask, record, trial_path)
from .parallel import BATCHES, DEVICE
from .parallel_timing import observe_load
from .rapid_infer import FAMILIES, Method, build, methods
from .series import SEEDS, read

OUT = ROOT / "rapid"
REFERENCES = ("fine_rlt", "lean", "rapid_rlt")
QUOTAS = ("quota", "quota_full")
SHUFFLE_SEED = 507005


def seed_folder(s: Spec) -> Path:
    return OUT / s.case / f"seed{s.seed}"


def cohort(s: Spec) -> Study:
    """Bind all trial metadata to the full evaluation, its exact lock and the timed source files."""
    folder = seed_folder(s)
    accuracy = folder / "accuracy.npz"
    lock = folder / "locked.json"
    evaluator = Path("checks/rapid_eval.py")
    items = timing(s)
    ids = [Path(path).stem for path, _ in items]
    labels = [label for _, label in items]
    official = evaluation(s)
    if len(items) != N + PREFIX or len(set(ids)) != len(items) or not set(items).issubset(official):
        raise ValueError(f"Missing, duplicate or non-evaluation timing clips in {folder}")
    with np.load(accuracy) as data:
        if str(data["lock"]) != digest(lock) or str(data["code"]) != digest(evaluator):
            raise ValueError(f"Evaluation code or lock differs from {accuracy}")
        families = tuple(data["families"].tolist())
        if (families != tuple(FAMILIES) or len(set(families)) != len(families)
                or not set(REFERENCES).issubset(families)):
            raise ValueError(f"Unexpected family grid in {accuracy}: {families}")
        if (data["ids"].tolist() != [Path(p).stem for p, _ in official]
                or data["labels"].tolist() != [label for _, label in official]
                or not np.array_equal(data["taus"], s.taus) or not np.array_equal(data["fractions"], s.fractions)):
            raise ValueError(f"Different IDs, labels or budgets in {accuracy}")
        for field, lower, upper in (("predictions", 0, CLASSES[s.protocol.corpus]), ("lengths", 1, N_FULL + 1)):
            values = data[field]
            if (values.shape != (len(families), len(s.taus), len(official)) or values.dtype.kind not in "iu"
                    or values.min() < lower or values.max() >= upper):
                raise ValueError(f"Invalid full evaluation {field} in {accuracy}")
    inputs = [*Path("splitv").glob("*.py"), lock, evaluator, Path("checks/rapid_timing.py"),
              Path("checks/rapid_infer.py"), Path("checks/lean_timing.py"), Path("checks/lean_infer.py"),
              Path("checks/lean_data.py"), Path("checks/parallel_timing.py"), Path("checks/parallel_load.ps1")]
    manifest = {p.as_posix(): digest(p) for p in inputs}
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return Study(s, folder, items, ids, labels, families, digest(accuracy), signature)


def schedule(study: Study) -> Iterator[Point]:
    """Interleave variants inside each matched block with a new deterministic permutation."""
    rng = random.Random(SHUFFLE_SEED + study.s.seed)
    targets = range(len(study.s.taus))
    for repeat in range(REPEATS):
        for bs in rng.sample(BATCHES, len(BATCHES)):
            for index in rng.sample(targets, len(targets)):
                for name in rng.sample(study.families, len(study.families)):
                    yield Point(bs, index, name, repeat)


def direct(model: MixedVideoViT, method: Method, x: Tensor) -> Batch:
    """Synchronize only at the model boundaries, including classification and argmax."""
    start = stamp()
    emb = method.embed(x)
    valid = method.select(x, emb)
    prediction = method.classify(method.pack(emb, valid)).argmax(1)
    return Batch((stamp() - start,), prediction, valid)


def staged(model: MixedVideoViT, method: Method, x: Tensor) -> Batch:
    """Synchronize each operation, including the method's own eager or graph classifier."""
    a = stamp()
    emb = method.embed(x)
    b = stamp()
    valid = method.select(x, emb)
    c = stamp()
    packed = method.pack(emb, valid)
    d = stamp()
    prediction = method.classify(packed).argmax(1)
    return Batch((b - a, c - b, d - c, stamp() - d), prediction, valid)


def check_budget(study: Study, p: Point, row: Record) -> None:
    """The two quota variants promise a fixed integer token count for every individual clip."""
    if p.name in QUOTAS:
        target = round(N_FULL * study.s.fractions[p.index])
        if row["lengths"] != [target] * N:
            raise ValueError(f"Expected exactly {target} tokens per clip at {study.folder}, {p}")


def check(study: Study, p: Point, row: Record) -> None:
    check_trial(study, p, row)
    check_budget(study, p, row)


def pending(study: Study) -> list[Point]:
    """Reuse the original identity, timing, action and cross-repeat checks before resuming."""
    missing = set(unmeasured(study))
    points = list(schedule(study))
    unexpected = set((study.folder / "actions").glob("*.npz")) - {mask_path(study, p) for p in points}
    if unexpected:
        raise ValueError(f"Unexpected action records in {study.folder}: {unexpected}")
    return [p for p in points if p in missing]


def compare(study: Study) -> list[Row]:
    """Report differences between methods after identical-condition repeats have passed validation."""
    rows: list[Row] = []
    for bs in BATCHES:
        for index, tau in enumerate(study.s.taus):
            points = [Point(bs, index, name, 0) for name in study.families]
            trials = {p.name: read(trial_path(study, p)) for p in points}
            masks = {p.name: np.unpackbits(read_mask(study, p)).reshape(N, SLOTS, N_REGIONS, 5) for p in points}
            if not np.array_equal(masks["fine_rlt"], masks["rapid_rlt"]):
                raise ValueError(f"RLT mask drift at {study.folder}, batch {bs}, index {index}")
            for p in points:
                check_budget(study, p, trials[p.name])
            for name, mask in masks.items():
                first = mask[:, 0]
                if not (first[..., :1] | first[..., 1:]).all():
                    raise ValueError(f"Initial cells uncovered at {study.folder}, {name}, batch {bs}, index {index}")
            parents = {name: int(mask[..., 0].sum()) for name, mask in masks.items()}
            for left in REFERENCES:
                for right in study.families:
                    if right == left:
                        continue
                    changed = (masks[left] != masks[right]).any(-1)
                    rows.append({"case": study.s.case, "seed": study.s.seed, "bs": bs, "index": index,
                                 "tau": tau, "left": left, "right": right, "cells": changed.size,
                                 "changed_cells": int(changed.sum()), "changed_clips": int(changed.any((1, 2)).sum()),
                                 "left_parents": parents[left], "right_parents": parents[right],
                                 **{"changed_" + k: int(np.count_nonzero(
                                     np.asarray(trials[left][k]) != trials[right][k]))
                                    for k in ("predictions", "lengths")}})
    return rows


def validate(s: Spec) -> None:
    study = cohort(s)
    remaining = pending(study)
    if remaining:
        raise ValueError(f"{len(remaining)} timing repetitions missing for {s.case} seed {s.seed}")
    pairs = compare(study)
    target = study.folder / "timing_pairs.csv"
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    write_table(tmp, pairs)
    tmp.replace(target)
    print(json.dumps({"case": s.case, "seed": s.seed, "validated": len(list(schedule(study))),
                      "comparisons": len(pairs), "source_sha256": study.source_sha256}))


def decode(study: Study) -> Tensor:
    """Keep the exact worker-verified pixels resident on the host across all methods and repeats."""
    pixels = torch.empty((PREFIX + N, 16, 224, 224, 3), dtype=torch.uint8)
    offset = 0
    for frames, _, _ in batches(study.s, study.items, 16, 4):
        pixels[offset:offset + len(frames)].copy_(frames)
        offset += len(frames)
    if offset != len(pixels):
        raise ValueError(f"Decoded {offset} of {len(pixels)} clips at {study.folder}")
    return pixels


def save(study: Study, p: Point, row: Record) -> None:
    check(study, p, row)
    path = trial_path(study, p)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(row, stream, allow_nan=False)
    tmp.rename(path)
    print(json.dumps({**p._asdict(), "ms_clip": row["ms_clip"], "selection_ms": row["selection_ms"]}), flush=True)


@torch.no_grad()
def run(s: Spec) -> None:
    study = cohort(s)
    for subdir in ("actions", "timing"):
        (study.folder / subdir).mkdir(exist_ok=True)
    todo = pending(study)
    if todo:
        pixels = decode(study)
        engine = build(s)
        grids = {bs: {(m.index, m.name): m for m in methods(engine, bs)} for bs in BATCHES}
        expected = {(i, family) for i in range(len(s.taus)) for family in study.families}
        if any(set(grid) != expected for grid in grids.values()):
            raise ValueError(f"Timing grid differs from the full evaluation at {study.folder}")
        norm = Normalizer(DEVICE)
        load = study.folder / f"engine_{time.time_ns()}_{os.getpid()}.csv"
        with observe_load(load), utilization() as gpu:
            for p in todo:
                m = grids[p.bs][p.index, p.name]
                order = (direct, staged) if (p.index + p.repeat + s.seed) % 2 else (staged, direct)
                runs = {step: measure(engine.model, m, pixels, p.bs, norm, step, gpu) for step in order}
                save(study, p, record(study, p, load, runs[direct], runs[staged]))
    validate(s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("seed", choices=SEEDS, type=int)
    args = parser.parse_args()
    run(spec(args.case, args.seed))
