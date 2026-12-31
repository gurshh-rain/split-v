"""Whole-model confirmation for every non-primary target, without intermediate timing barriers."""

from __future__ import annotations

import json
import random
import time

import torch

from .features_accuracy import grid
from .features_gate import locked
from .features_profile import OUT
from .features_timing import cohort, order
from .parallel import BATCHES
from .parallel_timing import direct, observe_load
from .series import completed


@torch.no_grad()
def main() -> None:
    completed("features/timing")
    frozen = locked(BATCHES)
    pixels, _, ids = cohort(frozen)
    directory = OUT / "direct"
    directory.mkdir()
    with observe_load(OUT / "direct_engine.csv"):
        for repeat in range(3):
            sizes = list(BATCHES)
            random.Random(6070 + repeat).shuffle(sizes)
            for bs in sizes:
                methods = order(grid(frozen, bs), repeat, bs)
                offset = 64 - 2 * bs
                for method in reversed(methods):
                    if method.key.endswith("_0.4"):
                        # The main benchmark already measures this target directly five times.
                        continue
                    start = time.time_ns()
                    result = direct(frozen.study.model, pixels[offset:], method, bs)
                    end = time.time_ns()
                    row = {"method": method.key, "setting": method.setting, "bs": bs, "trial": repeat,
                           "ids": ids[64:], "warmup_ids": ids[offset:64], "start_ns": start, "end_ns": end,
                           **result}
                    with (directory / f"{bs}_{repeat}_{method.key}.json").open("x", encoding="utf-8") as f:
                        json.dump(row, f, allow_nan=False)
                    print(json.dumps({k: row[k] for k in ("bs", "trial", "method", "ms_clip")}))


if __name__ == "__main__":
    main()
