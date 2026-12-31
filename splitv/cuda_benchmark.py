"""Model-only CUDA timings. Use the Mac schedule, then repeat with segmented attention."""

from __future__ import annotations

import argparse
import ctypes
import json
import random
import statistics
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from .budgets import UCF_TAUS, frame_gflops, policy_gflops
from .common import autocast, seed_all
from .packed import forward_packed, pack
from .policy import SplitPolicy, video_policy_logits
from .splitv_policy import SplitVPolicy, actions_to_valid, load_splitv, policy_inputs
from .study_data import centre_loader, checkpoint_protocol, evaluation_items, subset
from .train_video import load_video_backbone
from .train_video_policy import load_video_policy
from .video_data import Normalizer
from .video_tokens import _per_slot_topk, from_actions, n_tokens, rlt, uniform
from .video_vit import MixedVideoViT, gflops

Emb = tuple[Tensor, Tensor]
Selector = Callable[[Tensor, Emb], Tensor]
STEPS = ("embed", "selection", "assembly", "transformer")
POLICY = "splitv_rho0.4_kl"


class Rate(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def checked(status: int) -> None:
    if status != 0:
        raise OSError(f"NVML returned status {status} on device 0")


@contextmanager
def utilization() -> Iterator[Callable[[], int]]:
    """Read the driver-wide rolling GPU activity counter outside the timed section."""
    nvml = ctypes.CDLL("nvml.dll")
    checked(nvml.nvmlInit_v2())
    handle = ctypes.c_void_p()
    try:
        checked(nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)))

        def read() -> int:
            sample = Rate()
            checked(nvml.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(sample)))
            return sample.gpu

        yield read
    finally:
        checked(nvml.nvmlShutdown())


class Method(NamedTuple):
    key: str
    setting: str
    selector: Selector
    overhead: float


class Result(NamedTuple):
    durations: tuple[float, float, float, float]
    lengths: Tensor
    slots: int
    prediction: Tensor


def split_selector(model: MixedVideoViT, pol: SplitVPolicy, depth: int, mu: float) -> Selector:
    def select(x: Tensor, emb: Emb) -> Tensor:
        return actions_to_valid(pol(policy_inputs(model, emb, x, depth), mode="mode", mu=mu)[1])
    return select


def frame_selector(model: MixedVideoViT, pol: SplitPolicy, depth: int, k: int) -> Selector:
    def select(x: Tensor, emb: Emb) -> Tensor:
        return from_actions(_per_slot_topk(video_policy_logits(pol, model, emb, depth).float(), k))
    return select


def threshold(t: float) -> Selector:
    def select(x: Tensor, emb: Emb) -> Tensor:
        return rlt(x, t)
    return select


def methods(model: MixedVideoViT, args: argparse.Namespace, device: torch.device) -> list[Method]:
    sv, depth, _ = load_splitv(args.original / f"{POLICY}.pt", model.dim, device)
    frame, blocks, _ = load_video_policy(args.original / "vpolicy_rho0.4_f1.pt", model.dim, device)
    mus: dict[str, float] = json.loads(args.calibration.read_text())["splitv_mu"][POLICY]
    mac: dict[str, float] = json.loads((args.original / "eval_phase4_seeds.json").read_text())["splitv_mu"][POLICY]
    output: list[Method] = [Method("full", "uniform_fine", lambda x, emb: uniform(len(x), True, device), 0.)]
    if len(mus) != len(UCF_TAUS):
        raise ValueError("The CUDA calibration must include all seven RLT thresholds")
    for t, f in zip(UCF_TAUS, sorted(mus, key=float)):
        output.append(Method(f"rlt_{t}", f"rlt@tau{t}", threshold(t), 0.))
        output.append(Method(f"splitv_{t}", f"{POLICY}@r{f}",
                             split_selector(model, sv, depth, mus[f]), policy_gflops(sv.d, depth)))
    for seed in (1, 2):
        name: str = f"{POLICY}_s{seed}"
        policy, n, _ = load_splitv(args.original / f"{name}.pt", model.dim, device)
        knobs: dict[str, float] = json.loads(args.calibration.read_text())["splitv_mu"][name]
        for t, f in zip(UCF_TAUS, sorted(knobs, key=float), strict=True):
            output.append(Method(f"splitv_s{seed}_{t}", f"{name}@r{f}",
                                 split_selector(model, policy, n, knobs[f]), policy_gflops(policy.d, n)))
    for t, f in ((0.4, "0.3698"), (0.8, "0.2285")):
        output.append(Method(f"mac_knob_{t}", f"{POLICY}@r{f}",
                             split_selector(model, sv, depth, mac[f]), policy_gflops(sv.d, depth)))
    for k in (6, 12, 18, 24, 30, 36, 42):
        output.append(Method(f"frame_{k}", f"vpolicy_rho0.4_f1@k{k}",
                             frame_selector(model, frame, blocks, k), frame_gflops(frame, blocks)))
    return output


def stamp() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def measure(model: MixedVideoViT, x: Tensor, selector: Selector, layout: str) -> Result:
    t0: float = stamp()
    emb: Emb = model.embed(x)
    t1: float = stamp()
    valid: Tensor = selector(x, emb)
    t2: float = stamp()
    if layout == "padded":
        padded = model.assemble(*emb, valid)
        t3: float = stamp()
        pred: Tensor = model.forward_tokens(*padded).argmax(1)
        t4: float = stamp()
        slots: int = padded[0].shape[1] * len(x)
    elif layout == "packed":
        compact = pack(*emb, valid)
        t3 = stamp()
        pred = forward_packed(model, compact).argmax(1)
        t4 = stamp()
        slots = compact.tokens.shape[0]
    else:
        raise ValueError(f"Unsupported layout {layout}")
    return Result((t1 - t0, t2 - t1, t3 - t2, t4 - t3), n_tokens(valid), slots, pred)


def trial(model: MixedVideoViT, pixels: Tensor, labels: Tensor, m: Method, layout: str, bs: int,
          index: int, read_util: Callable[[], int]) -> dict:
    device: torch.device = model.head.weight.device
    if device.type != "cuda":
        raise ValueError(f"Timing requires the CUDA model, got {device}")
    norm = Normalizer(device)
    torch.cuda.empty_cache()
    durations: list[tuple[float, float, float, float]] = []
    lengths: list[Tensor] = []
    pred: list[Tensor] = []
    util: list[int] = []
    processed: int = 0
    for i, frames in enumerate(pixels.split(bs)):
        if i == 2:
            torch.cuda.reset_peak_memory_stats(device)
        x: Tensor = norm(frames)[0]
        with autocast(x.device, True):
            sample: Result = measure(model, x, m.selector, layout)
        if i >= 2:
            durations.append(sample.durations)
            lengths.append(sample.lengths.cpu())
            pred.append(sample.prediction.cpu())
            processed += sample.slots
            util.append(read_util())
        del x, sample
    predictions: Tensor = torch.cat(pred)
    n: int = len(predictions)
    tok: Tensor = torch.cat(lengths)
    ms: dict[str, float] = {k: 1000 * sum(d[j] for d in durations) / n for j, k in enumerate(STEPS)}
    total: float = sum(ms.values())
    return {"method": m.key, "setting": m.setting, "layout": layout, "bs": bs, "trial": index, "n": n,
            "ms": ms, "ms_clip": total, "clips_s": 1000 / total, "tokens": float(tok.double().mean()),
            "processed": processed / n, "selection_gflops": m.overhead,
            "gflops": float(gflops(tok).mean()) + m.overhead, "gpu_pct": statistics.mean(util),
            "peak_allocated": torch.cuda.max_memory_allocated(), "peak_reserved": torch.cuda.max_memory_reserved(),
            "accuracy": float((predictions == labels[2 * bs:]).double().mean()), "predictions": predictions.tolist(),
            "lengths": tok.tolist(), "batch_s": durations, "gpu_samples": util}


def successful_check(file: Path) -> None:
    checks: dict = json.loads(file.read_text("utf-8"))
    if set(checks) != {f"{p}/{m}" for p in ("fp32", "bf16") for m in ("full", "mixed", "splitv", "rlt04", "rlt08")}:
        raise ValueError("Incomplete correctness record")
    if any(c["cross_clip_max"] or c["changed_top1"] for c in checks.values()):
        raise ValueError("Resolve packed parity before benchmarking")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--parity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batches", type=int, nargs="+", default=[8, 1, 32])
    parser.add_argument("--methods", nargs="+")
    args = parser.parse_args()
    successful_check(args.parity)
    seed_all(0)
    device = torch.device("cuda")
    backbone: Path = args.original / "backbone.pt"
    protocol = checkpoint_protocol(backbone)
    model = load_video_backbone(backbone, device)
    grid = methods(model, args, device)
    if args.methods:
        grid = [m for m in grid if m.key in args.methods]
        if set(args.methods) != {m.key for m in grid}:
            raise ValueError(f"Unknown benchmark method in {args.methods}")
    items = subset(evaluation_items(Path("data"), protocol, "final"), 512)
    dataset = list(centre_loader(items, protocol, 16, args.workers))
    pixels: Tensor = torch.cat([x for x, _ in dataset])
    labels: Tensor = torch.cat([y for _, y in dataset])
    del dataset
    print(json.dumps({"torch": str(torch.__version__), "cuda": torch.version.cuda, "dtype": "bf16",
                      "device": torch.cuda.get_device_name(), "warmup_batches": 2,
                      "ids": [Path(p).stem for p, _ in items]}))
    with args.output.open("x", encoding="utf-8") as stream, utilization() as read:
        for bs in args.batches:
            for index in range(3):
                schedule = [(m, layout) for m in grid for layout in ("padded", "packed")
                            if bs == 8 or not m.key.startswith("splitv_s")]
                random.Random(5070 + index).shuffle(schedule)
                for method, layout in schedule:
                    row: dict = trial(model, pixels, labels, method, layout, bs, index, read)
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    print(json.dumps({k: row[k] for k in ("method", "bs", "layout", "trial", "ms_clip", "gpu_pct")}),
                          flush=True)


if __name__ == "__main__":
    main()
