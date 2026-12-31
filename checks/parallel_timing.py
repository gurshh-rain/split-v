"""Time all four selectors with independent feature computation and identical measured clip IDs."""

from __future__ import annotations

import csv
import json
import os
import random
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import Tensor

from splitv.budgets import UCF_TAUS
from splitv.common import autocast
from splitv.cuda_benchmark import Method, stamp, trial, utilization
from splitv.packed import forward_packed, pack
from splitv.study_data import subset
from splitv.video_data import Normalizer
from splitv.video_tokens import n_tokens
from splitv.video_vit import MixedVideoViT

from .job import digest
from .parallel import BATCHES, DEVICE, OUT, checked_study, decoded, final_items, methods
from .parallel_stats import DirectResult
from .series import completed
from .timing import OUT as STAGE5


@contextmanager
def observe_load(target: Path) -> Iterator[None]:
    """Sample other WDDM users of the 3D engine. NVML separately records device-wide activity."""
    script = Path("checks/parallel_load.ps1")
    stop = Path(str(target) + ".stop")
    if target.exists() or stop.exists():
        raise FileExistsError(f"Existing load log or stop marker for {target}")
    print(json.dumps({"meter_sha256": digest(script), "pid": os.getpid()}))
    cmd = ["pwsh", "-NoProfile", "-NonInteractive", "-File", str(script),
           "-BenchmarkProcess", str(os.getpid()), "-OutputPath", str(target.resolve())]
    with subprocess.Popen(cmd, creationflags=subprocess.CREATE_NO_WINDOW) as meter:
        try:
            for _ in range(20):
                if meter.poll() is not None:
                    raise RuntimeError(f"GPU performance counter exited with {meter.returncode}")
                if target.exists() and len(target.read_text().splitlines()) >= 6:
                    break
                time.sleep(1)
            else:
                raise TimeoutError("No initial WDDM GPU samples in 20 seconds")
            yield
        finally:
            stop.touch(exist_ok=False)
            if meter.wait(timeout=30):
                raise subprocess.CalledProcessError(meter.returncode, cmd)


def direct(model: MixedVideoViT, frames: Tensor, method: Method, bs: int) -> DirectResult:
    """Whole forward with explicit synchronization only at its two outer boundaries."""
    norm = Normalizer(DEVICE)
    elapsed: list[float] = []
    predictions: list[Tensor] = []
    lengths: list[Tensor] = []
    for i, chunk in enumerate(frames.split(bs)):
        x = norm(chunk)[0]
        with autocast(DEVICE, True):
            t0 = stamp()
            emb = model.embed(x)
            valid = method.selector(x, emb)
            pred = forward_packed(model, pack(*emb, valid)).argmax(1)
            dt = stamp() - t0
        if i >= 2:
            elapsed.append(dt)
            predictions.append(pred.cpu())
            lengths.append(n_tokens(valid).cpu())
        del emb, valid, pred, x
    labels = torch.cat(predictions)
    return DirectResult(batch_s=elapsed, ms_clip=1000 * sum(elapsed) / len(labels), predictions=labels.tolist(),
                        lengths=torch.cat(lengths).tolist())


def interleave(grid: list[Method], repeat: int) -> list[Method]:
    """Keep comparisons at the same target close in time, and vary order deterministically."""
    rng = random.Random(5070 + repeat)
    blocks = [[m for m in grid if m.key.endswith(f"_{tau}")] for tau in UCF_TAUS]
    rng.shuffle(blocks)
    for block in blocks:
        rng.shuffle(block)
    return [m for block in blocks for m in block]


@torch.no_grad()
def main() -> None:
    completed("parallel/audit")
    data = checked_study()
    grid = methods(data)
    items = subset(final_items(data.protocol), 512)
    ids = [Path(p).stem for p, _ in items]
    with (STAGE5 / "timing_ids.csv").open(encoding="utf-8-sig", newline="") as f:
        if ids != [row["id"] for row in csv.DictReader(f)]:
            raise ValueError("Timing clips changed from the original RTX 5070 study")
    pixels, labels = decoded(items, data.protocol)
    if labels.tolist() != [y for _, y in items]:
        raise ValueError("Inconsistent clip order during decoding")
    directory = OUT / "timing"
    directory.mkdir()
    with observe_load(OUT / "engine.csv"), utilization() as read:
        for bs in BATCHES:
            # Exactly two warm-up batches from the excluded prefix, then the same 448 measured IDs.
            start = 64 - 2 * bs
            for repeat in range(3):
                schedule = interleave(grid, repeat)
                for method in schedule:
                    begin = time.time_ns()
                    result = trial(data.model, pixels[start:], labels[start:], method, "packed", bs, repeat, read)
                    end = time.time_ns()
                    if result["n"] != 448:
                        raise ValueError(f"Unexpected trial size for {method.key} at batch {bs}")
                    record = {**result, "warmup_ids": ids[start:64], "ids": ids[64:],
                              "start_ns": begin, "end_ns": end}
                    if method.key.endswith("_0.4"):
                        record["direct"] = direct(data.model, pixels[start:], method, bs)
                        record["direct_end_ns"] = time.time_ns()
                    path = directory / f"{bs}_{repeat}_{method.key}.json"
                    with path.open("x", encoding="utf-8") as f:
                        json.dump(record, f, allow_nan=False)
                    print(json.dumps({k: result[k] for k in ("bs", "trial", "method", "ms_clip", "gpu_pct")}))


if __name__ == "__main__":
    main()
