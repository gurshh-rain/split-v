"""Measure BF16 inference memory on training inputs with the public 400-class head."""

import json
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from torch import Tensor

from splitv.video_data import Normalizer, UCF101Clips, ucf101_items
from splitv.video_tokens import entropy_split, n_tokens, random_split, rlt, rlt_entropy, uniform
from splitv.video_vit import MixedVideoViT


class Peak(TypedDict):
    batch: int
    allocated_bytes: int
    reserved_bytes: int


def training_inputs() -> tuple[Tensor, list[str]]:
    data: Path = Path("data")
    root: Path = data / "raw/ucf101"
    if not all((root / name).is_dir() for name in ("UCF-101", "ucfTrainTestlist")):
        raise FileNotFoundError("Prepare UCF101 and run python -m checks.ucf101 first")
    items, _ = ucf101_items(data, 1, True)
    subset: list[tuple[str, int]] = [items[i] for i in np.random.default_rng(0).permutation(len(items))[:16]]
    clips: UCF101Clips = UCF101Clips(subset, train=False, num_frames=16, stride=4, crop=224)
    return torch.stack([clips[i][0] for i in range(16)]), [Path(p).name for p, _ in subset]


def peak(model: MixedVideoViT, x: Tensor) -> Peak:
    torch.cuda.reset_peak_memory_stats(x.device)
    output: Tensor = model(x, uniform(len(x), True, x.device))
    torch.cuda.synchronize(x.device)
    if output.shape != (len(x), 400) or not torch.isfinite(output).all():
        raise ValueError(f"Invalid K400 output at batch {len(x)}")
    return {"batch": len(x), "allocated_bytes": torch.cuda.max_memory_allocated(x.device),
            "reserved_bytes": torch.cuda.max_memory_reserved(x.device)}


@torch.inference_mode()
def main() -> None:
    clips, paths = training_inputs()
    device: torch.device = torch.device("cuda:0")
    model: MixedVideoViT = MixedVideoViT(num_classes=400, pretrained=True).to(device).eval()
    norm: Normalizer = Normalizer(device)
    measurements: list[Peak] = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for size in (1, 2, 4, 8, 16):
            measurement: Peak = peak(model, norm(clips[:size])[0])
            measurements.append(measurement)
            if measurement["allocated_bytes"] > 0.7 * torch.cuda.get_device_properties(device).total_memory:
                break
        x, raw = norm(clips[:2])
        generator: torch.Generator = torch.Generator(device=device).manual_seed(0)
        masks: dict[str, Tensor] = {
            "coarse": uniform(2, False, device), "random_k12": random_split(2, 12, device, generator),
            "entropy_k12": entropy_split(raw, 12), "rlt_0.4": rlt(x, 0.4),
            "rlt_entropy_0.4_k12": rlt_entropy(x, raw, 0.4, 12),
        }
        for name, mask in masks.items():
            if not torch.isfinite(model(x, mask)).all():
                raise ValueError(f"Non-finite output for {name}")
    print(json.dumps({"train_videos": paths, "split": 1, "seed": 0, "head": "Kinetics-400",
                      "full_token_bf16": measurements,
                      "heuristic_tokens": {k: n_tokens(v).tolist() for k, v in masks.items()}}, indent=2))


if __name__ == "__main__":
    main()
