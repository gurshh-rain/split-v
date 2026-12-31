"""Separate CUPTI runs for the attention portion of batch-8 transformer time."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor
from torch.profiler import ProfilerActivity, profile

from .common import autocast, seed_all
from .cuda_benchmark import Method, methods, successful_check
from .packed import forward_packed, pack
from .study_data import centre_loader, checkpoint_protocol, evaluation_items, subset
from .train_video import load_video_backbone
from .video_data import Normalizer
from .video_vit import MixedVideoViT

KEYS = ("full", "rlt_0.4", "rlt_0.8", "mac_knob_0.4", "mac_knob_0.8", "splitv_0.4", "splitv_0.8")


def core(model: MixedVideoViT, method: Method, layout: str, x: Tensor, trial: int) -> dict:
    """Remove policy attention from the trace and charge only the encoder's twelve attention kernels."""
    batches: list[tuple] = []
    with autocast(x.device, True):
        for clips in x.split(8):
            emb = model.embed(clips)
            mask: Tensor = method.selector(clips, emb)
            if layout == "padded":
                batches.append(model.assemble(*emb, mask))
            elif layout == "packed":
                batches.append(pack(*emb, mask))
            else:
                raise ValueError(f"Unsupported layout {layout}")

    def forward(tokens: tuple) -> Tensor:
        with autocast(x.device, True):
            if layout == "padded":
                return model.forward_tokens(*tokens)
            return forward_packed(model, tokens)

    for tokens in batches[:2]:
        forward(tokens)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        for tokens in batches[2:]:
            forward(tokens)
        torch.cuda.synchronize()
    entries = [v for v in trace.key_averages() if v.key == "aten::_efficient_attention_forward"]
    expected: int = (len(batches) - 2) * len(model.blocks)
    if len(entries) != 1 or entries[0].count != expected or entries[0].self_device_time_total <= 0:
        raise RuntimeError(f"Expected {expected} efficient attention calls, got {entries} for {method.key}/{layout}")
    n: int = len(x) - 16
    return {"method": method.key, "layout": layout, "trial": trial, "bs": 8, "n": n,
            "attention_ms": entries[0].self_device_time_total / (1000 * n), "calls": expected,
            "operator": entries[0].key}


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--parity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    successful_check(args.parity)
    seed_all(0)
    device = torch.device("cuda")
    path = args.original / "backbone.pt"
    proto = checkpoint_protocol(path)
    model = load_video_backbone(path, device)
    selected: list[Method] = [m for m in methods(model, args, device) if m.key in KEYS]
    if len(selected) != len(KEYS):
        raise ValueError("Missing core profiling methods")
    items = subset(evaluation_items(Path("data"), proto, "final"), 512)
    pixels: Tensor = torch.cat([x for x, _ in centre_loader(items, proto, 16, args.workers)])
    with args.output.open("x", encoding="utf-8") as stream:
        for trial in range(3):
            for method in selected:
                for layout in ("padded", "packed"):
                    # Trace the entire timed population in groups of eight batches to bound host trace size.
                    groups: list[dict] = []
                    for frames in pixels[16:].split(64):
                        x, _ = Normalizer(device)(torch.cat((pixels[:16], frames)))
                        groups.append(core(model, method, layout, x, trial))
                        del x
                    n: int = sum(r["n"] for r in groups)
                    ms: float = sum(r["n"] * r["attention_ms"] for r in groups) / n
                    record: dict = {**groups[0], "n": n, "attention_ms": ms, "calls": sum(r["calls"] for r in groups)}
                    print(json.dumps(record, allow_nan=False), file=stream, flush=True)
                    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
