"""Supplemental load sensitivity. Keep original trials and repeat entire affected comparison blocks."""

from __future__ import annotations

import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from splitv.cuda_benchmark import utilization
from splitv.video_data import Normalizer

from .lean_data import batches, spec
from .lean_infer import build, methods
from .lean_stats import OUT, SOURCE
from .lean_timing import (N, PREFIX, check, cohort, direct, measure, record, schedule, staged, trial_path)
from .parallel import DEVICE
from .parallel_timing import observe_load
from .series import read


def affected() -> dict[tuple[str, int], set[tuple[int, int, int]]]:
    selected: dict[tuple[str, int], set[tuple[int, int, int]]] = defaultdict(set)
    with (OUT / "trial_load.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 6048:
        raise ValueError("Requires the complete timing audit")
    for r in rows:
        if float(r["cpu_median_pct"]) > 40 or float(r["other_engine_median_pct"]) > 5:
            selected[r["case"], int(r["seed"])].add((int(r["bs"]), int(r["index"]), int(r["repeat"])))
    return selected


@torch.no_grad()
def main() -> None:
    for (case, seed), blocks in sorted(affected().items()):
        s = spec(case, seed)
        study = cohort(s)
        target = SOURCE / "sensitivity" / case / f"seed{seed}"
        (target / "timing").mkdir(parents=True, exist_ok=True)
        (target / "actions").mkdir(exist_ok=True)
        extra = study._replace(folder=target)
        todo = [p for p in schedule(study) if (p.bs, p.index, p.repeat) in blocks]
        pixels = torch.empty((N + PREFIX, 16, 224, 224, 3), dtype=torch.uint8)
        offset = 0
        for frames, _, _ in batches(s, study.items, 16, 4):
            pixels[offset:offset + len(frames)].copy_(frames)
            offset += len(frames)
        if offset != len(pixels):
            raise ValueError(f"Wrong cohort size {offset}")
        engine = build(s)
        grids = {bs: {(m.index, m.name): m for m in methods(engine, bs)} for bs in {p.bs for p in todo}}
        norm = Normalizer(DEVICE)
        load = target / f"engine_{time.time_ns()}_{os.getpid()}.csv"
        with observe_load(load), utilization() as gpu:
            for p in todo:
                path = trial_path(extra, p)
                original = read(trial_path(study, p))
                check(study, p, original)
                if path.exists():
                    row = read(path)
                else:
                    m = grids[p.bs][p.index, p.name]
                    order = (direct, staged) if (p.index + p.repeat + s.seed) % 2 else (staged, direct)
                    pair = {step: measure(engine.model, m, pixels, p.bs, norm, step, gpu) for step in order}
                    row = record(extra, p, load, pair[direct], pair[staged])
                    with path.open("x", encoding="utf-8") as f:
                        json.dump(row, f, allow_nan=False)
                for key in ("predictions", "lengths", "mask_sha256", "ids", "labels", "warmup_ids",
                            "accuracy_sha256", "tau", "fraction", "source_sha256"):
                    if row[key] != original[key]:
                        raise ValueError(f"Load replay disagrees on {key} for {path}")
                if not np.isclose(np.sum(row["batch_s"]) * 1000 / N, row["ms_clip"]):
                    raise ValueError(f"Incorrect duration at {path}")
                print(json.dumps({"case": case, "seed": seed, **p._asdict(), "ms_clip": row["ms_clip"]}))


if __name__ == "__main__":
    main()
