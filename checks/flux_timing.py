"""Run one locked batch size, dataset and seed, optionally replaying complete flagged blocks.

Use python -m checks.flux_timing CASE SEED BS for primary measurements.
--extra FILE takes a nonempty JSON array of distinct [index, repeat] pairs
for this cell. Replays are stored separately and must match the primary outputs.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import time
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from splitv.common import seed_all
from splitv.cuda_benchmark import STEPS, utilization
from splitv.study_data import CLASSES, Item
from splitv.video_data import Normalizer

from . import batch64_timing, flux_infer
from .flux_stats import BASE, BATCHES, FAMILIES
from .job import ROOT, digest
from .lean_data import CASES, Spec, batches, evaluation, spec
from .lean_timing import (N, PREFIX, REPEATS, Point, Record, Study, mask_path, measure, read_mask,
                          record, trial_path)
from .parallel import DEVICE
from .parallel_timing import observe_load
from .rapid_summary import validate_times
from .rapid_timing import direct, staged
from .series import SEEDS, read

SHUFFLE = 507065
Verifier = Callable[[Point, Record, list[str], int], None]


class Trials(NamedTuple):
    study: Study
    points: tuple[Point, ...]
    clips: list[Item]
    verify: Verifier


def schedule(s: Spec, bs: int) -> Iterator[Point]:
    """Hold one target's graphs at a time and reshuffle all methods on each repeat."""
    if bs not in BATCHES:
        raise ValueError(f"Invalid batch size {bs}")
    rng = random.Random(SHUFFLE + 100 * s.seed + bs)
    for index in rng.sample(range(len(s.taus)), len(s.taus)):
        for repeat in range(REPEATS):
            for name in rng.sample(FAMILIES, len(FAMILIES)):
                yield Point(bs, index, name, repeat)


def historical(s: Spec, bs: int) -> Path:
    return ROOT / ("batch64" if bs == 64 else "rapid") / s.case / f"seed{s.seed}"


def plan(s: Spec, bs: int) -> tuple[Study, list[Item]]:
    """Return the canonical study and exactly two warmup batches plus 448 measured items."""
    if bs not in BATCHES:
        raise ValueError(f"Invalid batch size {bs}")
    original, available = batch64_timing.plan(s)
    folder = BASE / s.case / f"seed{s.seed}"
    archive = folder / f"accuracy_{bs}.npz"
    signature = flux_infer.signature(s)
    items = evaluation(s)
    with np.load(archive, allow_pickle=False) as data:
        if (int(data["batch"]) != bs or str(data["signature"]) != signature
                or tuple(data["families"].tolist()) != FAMILIES
                or data["ids"].tolist() != [Path(path).stem for path, _ in items]
                or data["labels"].tolist() != [label for _, label in items]
                or not np.array_equal(data["taus"], s.taus)
                or not np.array_equal(data["fractions"], s.fractions)):
            raise ValueError(f"Different model, grid or evaluation identities in {archive}")
    fingerprint = hashlib.sha256((signature + original.source_sha256 + digest(Path(__file__))).encode()).hexdigest()
    study = original._replace(folder=folder, families=FAMILIES, accuracy_sha256=digest(archive),
                              source_sha256=fingerprint)
    clips = available[-(N + 2 * bs):]
    prior = read(historical(s, bs) / "timing" / f"{bs}_0_rapid_rlt_0.json")
    if (len(clips) != N + 2 * bs or clips[2 * bs:] != study.items[PREFIX:]
            or prior["ids"] != study.ids[PREFIX:] or prior["labels"] != study.labels[PREFIX:]
            or prior["warmup_ids"] != [Path(path).stem for path, _ in clips[:2 * bs]]):
        raise ValueError(f"Unmatched warmup or measured clips in {folder}, batch {bs}")
    return study, clips


def supplement(study: Study) -> Study:
    folder = BASE / "sensitivity" / study.s.case / f"seed{study.s.seed}"
    return study._replace(folder=folder)


def counters(study: Study, p: Point, row: Record) -> None:
    path = trial_path(study, p)
    file = Path(str(row["load_file"]))
    if file.name != str(file) or file.suffix != ".csv" or not (study.folder / file).is_file():
        raise ValueError(f"Missing or invalid load log {file} at {path}")
    readings = np.asarray([row["direct_gpu_pct"], row["staged_gpu_pct"]])
    if (readings.shape != (2, N // p.bs) or not np.all((readings >= 0) & (readings <= 100))
            or not np.isclose(float(row["gpu_pct"]), readings.mean(), rtol=1.e-10)):
        raise ValueError(f"Invalid GPU readings at {path}")
    if not np.allclose(np.sum([row[f"{k}_batch_s"] for k in STEPS], 0), row["staged_batch_s"], rtol=1.e-10):
        raise ValueError(f"Staged time components disagree at {path}")


def verify(study: Study, p: Point, row: Record, warm: list[str], previous: int) -> None:
    """Check chronology, direct/staged and repeat agreement, historical RLT and routing quotas."""
    batch64_timing.verify(study, p, row, warm, previous)
    counters(study, p, row)
    path = trial_path(study, p)
    labels = np.asarray(row["predictions"])
    if (row["n"] != N or len(warm) != 2 * p.bs or p.name not in FAMILIES or labels.shape != (N,)
            or labels.dtype.kind not in "iu" or labels.min() < 0 or labels.max() >= CLASSES[study.s.protocol.corpus]):
        raise ValueError(f"Invalid timing cohort or predictions at {path}")
    if p.repeat:
        return
    if p.name in ("rapid_rlt","fused_rlt"):
        old = study._replace(folder=historical(study.s, p.bs))
        if not np.array_equal(read_mask(study, p), read_mask(old, p._replace(name="rapid_rlt"))):
            raise ValueError(f"RLT actions differ from previous measurements at {path}")
    else:
        cells = np.unpackbits(read_mask(study, p)).reshape(N, 392, 5)
        if not np.all(cells[..., 1:] == cells[..., 1:2]):
            raise ValueError(f"Partial SPLIT action at {path}")
        if p.name in ("adaptive", "flux"):
            menu = read(study.folder / "locked.json")["buckets"][p.index]
            allowed = {(q["active"] + 3 * q["split"], q["active"] - q["split"]) for q in menu}
            actual = set(zip(row["lengths"], cells[..., 0].sum(1).tolist(), strict=True))
            if not actual.issubset(allowed):
                raise ValueError(f"Invalid token and parent counts {actual - allowed} at {path}")
            paired = p._replace(name="adaptive" if p.name == "flux" else "flux")
            other = trial_path(study, paired)
            if other.is_file():
                paired_cells = np.unpackbits(read_mask(study, paired)).reshape(N, 392, 5)
                if (read(other)["lengths"] != row["lengths"]
                        or not np.array_equal(cells[..., 0].sum(1), paired_cells[..., 0].sum(1))):
                    raise ValueError(f"Bucket choice changed between adaptive and flux at {path}")


def verify_extra(study: Study, p: Point, row: Record, warm: list[str], previous: int) -> None:
    """Take the primary study as input, even if the requested repeat excludes repeat zero."""
    extra = supplement(study)
    path = trial_path(extra, p)
    original = read(trial_path(study, p))
    verify(study, p, original, warm, 0)
    for key in (*Point._fields, "case", "seed", "n", "tau", "fraction", "warmup_ids", "ids", "labels",
                "source_sha256", "accuracy_sha256", "predictions", "lengths", "mask_sha256",
                "staged_predictions", "staged_lengths"):
        if row[key] != original[key]:
            raise ValueError(f"Supplemental {key} disagrees with primary at {path}")
    validate_times(row, path, max(previous, int(original["end_ns"])))
    counters(extra, p, row)
    if not p.repeat and not np.array_equal(read_mask(study, p), read_mask(extra, p)):
        raise ValueError(f"Changed supplemental mask at {path}")


def replay(study: Study, bs: int, clips: list[Item], file: Path) -> Trials:
    pairs = json.loads(file.read_bytes())
    if not isinstance(pairs, list) or not pairs:
        raise ValueError(f"Expected a nonempty list of [target, repeat] pairs at {file}")
    selected: set[tuple[int, int]] = set()
    for pair in pairs:
        if (not isinstance(pair, list) or len(pair) != 2 or any(type(x) is not int for x in pair)
                or pair[0] not in range(len(study.s.taus)) or pair[1] not in range(REPEATS)
                or (pair[0], pair[1]) in selected):
            raise ValueError(f"Invalid or duplicate supplemental block {pair} at {file}")
        selected.add((pair[0], pair[1]))
    points = tuple(p for p in schedule(study.s, bs) if (p.index, p.repeat) in selected)
    return Trials(supplement(study), points, clips, partial(verify_extra, study))


def completed_prefix(trials: Trials, warm: list[str]) -> tuple[int, int]:
    """Do not resume through a gap in the deterministic schedule or mix different replay plans."""
    study = trials.study
    bs = trials.points[0].bs
    paths = {trial_path(study, p) for p in trials.points}
    masks = {mask_path(study, p) for p in trials.points if not p.repeat}
    unexpected = ((set((study.folder / "timing").glob(f"{bs}_*.json")) - paths)
                  | (set((study.folder / "actions").glob(f"{bs}_*.npz")) - masks))
    if unexpected:
        raise ValueError(f"Unexpected timing records for batch {bs}: {unexpected}")
    count = end = 0
    for i, point in enumerate(trials.points):
        path = trial_path(study, point)
        if path.exists():
            if count != i:
                raise ValueError(f"Missing earlier timing records before {path}")
            row = read(path)
            trials.verify(point, row, warm, end)
            end = int(row["end_ns"])
            count += 1
    return count, end


def decode(study: Study, clips: list[Item]) -> Tensor:
    """The original smaller-batch timer indexes warmups from its fixed 64-item prefix."""
    items = study.items if len(clips) <= N + PREFIX else clips
    if items[-len(clips):] != clips:
        raise ValueError(f"Decoded plan differs from the supplied cohort at {study.folder}")
    frames = torch.empty((len(items), 16, 224, 224, 3), dtype=torch.uint8)
    offset = 0
    for pixels, _, _ in batches(study.s, items, 16, 4):
        frames[offset:offset + len(pixels)].copy_(pixels)
        offset += len(pixels)
    if offset != len(items):
        raise ValueError(f"Decoded only {offset} of {len(items)} items at {study.folder}")
    return frames


def target(trials: Trials, points: Sequence[Point], runner: flux_infer.Runner, frames: Tensor,
           norm: Normalizer, gpu: Callable[[], int], log: Path, warm: list[str], previous: int) -> int:
    """Keep all references to the current target's captured graphs local to this invocation."""
    study = trials.study
    bs, index = points[0].bs, points[0].index
    methods = flux_infer.methods(runner, bs, index)
    if [(m.index, m.name) for m in methods] != [(index, name) for name in FAMILIES]:
        raise ValueError(f"Unexpected method grid at {study.folder} target {index}")
    grid = {m.name: m for m in methods}
    for p in points:
        method = grid[p.name]
        order = (direct, staged) if (index + p.repeat + study.s.seed) % 2 else (staged, direct)
        if bs == 64:
            runs = {step: batch64_timing.measure(runner.model, method, frames, norm, step, gpu) for step in order}
        else:
            runs = {step: measure(runner.model, method, frames, bs, norm, step, gpu) for step in order}
        row = {**record(study, p, log, runs[direct], runs[staged]), "warmup_ids": warm}
        trials.verify(p, row, warm, previous)
        path = trial_path(study, p)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("x", encoding="utf-8") as stream:
            json.dump(row, stream, allow_nan=False)
        tmp.rename(path)
        previous = int(row["end_ns"])
        print(json.dumps({**p._asdict(), "ms_clip": row["ms_clip"], "selection_ms": row["selection_ms"]}),
              flush=True)
    return previous


@torch.no_grad()
def run(trials: Trials) -> None:
    study = trials.study
    s = study.s
    bs = trials.points[0].bs
    warm = [Path(path).stem for path, _ in trials.clips[:2 * bs]]
    for name in ("actions", "timing"):
        (study.folder / name).mkdir(parents=True, exist_ok=True)
    count, previous = completed_prefix(trials, warm)
    if count < len(trials.points):
        seed_all(s.seed)
        frames = decode(study, trials.clips)
        runner = flux_infer.build(s)
        norm = Normalizer(DEVICE)
        log = study.folder / f"engine_{time.time_ns()}_{os.getpid()}.csv"
        with observe_load(log), utilization() as gpu:
            for _, group in groupby(trials.points[count:], key=lambda p: p.index):
                previous = target(trials, tuple(group), runner, frames, norm, gpu, log, warm, previous)
                torch.cuda.synchronize()
                gc.collect()
    validated, _ = completed_prefix(trials, warm)
    if validated != len(trials.points):
        raise ValueError(f"Expected {len(trials.points)} trials at {study.folder}, got {validated}")
    print(json.dumps({"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "validated": validated,
                      "case": s.case, "seed": s.seed, "bs": bs, "source_sha256": study.source_sha256}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("bs", type=int, choices=BATCHES)
    parser.add_argument("--extra", type=Path)
    args = parser.parse_args()
    config = spec(args.case, args.seed)
    primary, cohort = plan(config, args.bs)
    if args.extra is None:
        run(Trials(primary, tuple(schedule(config, args.bs)), cohort, partial(verify, primary)))
    else:
        run(replay(primary, args.bs, cohort, args.extra))
