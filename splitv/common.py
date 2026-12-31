from __future__ import annotations

import contextlib
import json
import random

import numpy as np
import torch


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def autocast(device: torch.device, enabled: bool):
    if not enabled or device.type == "cpu":
        return contextlib.nullcontext()
    # bf16 needs no grad scaler and is as fast as fp16 on Apple M-series and recent NVIDIA GPUs
    return torch.autocast(device.type, dtype=torch.bfloat16)


def sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def log_memory(device: torch.device) -> None:
    if device.type == "cuda":
        print(json.dumps({"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                          "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}), flush=True)
