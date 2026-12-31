"""Run the six-head VideoMAE comparison and padded isolation checks on the RTX 5070."""

import json
from importlib.metadata import version
from typing import TypedDict

import av
import matplotlib
import numpy
import PIL
import timm
import torch
import torchvision
import transformers
from torch import Tensor
from transformers import VideoMAEConfig, VideoMAEForVideoClassification

from splitv.video_data import Normalizer, UCF101Clips
from splitv.video_tokens import n_tokens, random_mixed, uniform
from splitv.video_vit import DEFAULT_HF, N_FULL, MixedVideoViT, run_lengths


class MixedErrors(TypedDict):
    batch_vs_single: float
    changed_neighbor: float


def error(actual: Tensor, expected: Tensor) -> float:
    return float((actual.float() - expected.float()).abs().max())


def check_mixed(model: MixedVideoViT, clips: Tensor, mask: Tensor, tolerance: float) -> MixedErrors:
    """Change only clip 1 and verify that clip 0's output stays fixed."""
    batched: Tensor = model(clips, mask)
    separate: Tensor = torch.cat([model(x[None], v[None]) for x, v in zip(clips, mask, strict=True)])
    perturbed: Tensor = model(torch.cat((clips[:1], -clips[1:])), mask)
    torch.testing.assert_close(batched, separate, atol=tolerance, rtol=0)
    torch.testing.assert_close(batched[:1], perturbed[:1], atol=0, rtol=0)
    return {"batch_vs_single": error(batched, separate),
            "changed_neighbor": error(batched[:1], perturbed[:1])}


@torch.inference_mode()
def main() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError("Expected a visible CUDA device with compute capability 12.0")
    if "sm_120" not in torch.cuda.get_arch_list() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Expected native sm_120 and BF16 support in this PyTorch build")
    device: torch.device = torch.device("cuda:0")
    generator: torch.Generator = torch.Generator(device=device).manual_seed(0)
    config: VideoMAEConfig = VideoMAEConfig.from_pretrained(DEFAULT_HF, num_attention_heads=6)
    ref: VideoMAEForVideoClassification = VideoMAEForVideoClassification.from_pretrained(
        DEFAULT_HF, config=config
    ).eval()
    model: MixedVideoViT = MixedVideoViT(num_classes=400, pretrained=False).eval()
    model.load_hf(DEFAULT_HF, ref)
    ref.to(device)
    model.to(device)
    video: str = "splitv/test.mp4"
    clip: Tensor = UCF101Clips([(video, 0)], train=False, num_frames=16, stride=4, crop=224)[0][0]
    x: Tensor = Normalizer(device)(clip[None])[0]
    torch.cuda.reset_peak_memory_stats(device)
    expected: Tensor = ref(pixel_values=x).logits
    actual: Tensor = model(x, uniform(1, True, device))
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)
    single_peak: int = torch.cuda.max_memory_allocated(device)
    clips: Tensor = torch.cat((x, x.flip(1)))
    masks: Tensor = torch.cat((random_mixed(1, 10, 20, device, generator),
                               random_mixed(1, 40, 5, device, generator)))
    coverage: Tensor = (run_lengths(masks)[1] * masks).sum((1, 2, 3))
    torch.testing.assert_close(coverage, torch.full_like(coverage, N_FULL))
    fp32: MixedErrors = check_mixed(model, clips, masks, 1e-3)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        bf16: MixedErrors = check_mixed(model, clips, masks, 0.125)
        amp: Tensor = model(x, uniform(1, True, device))
        if amp.dtype != torch.bfloat16 or not torch.isfinite(amp).all():
            raise ValueError("Expected finite BF16 logits under CUDA autocast")
    torch.cuda.synchronize(device)
    modules: tuple[str, ...] = (torch.__name__, torchvision.__name__, timm.__name__, numpy.__name__,
                                PIL.__name__, matplotlib.__name__, transformers.__name__, av.__name__)
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(device), "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "architectures": torch.cuda.get_arch_list(),
        "imports": modules, "torch": version("torch"), "mask_seed": 0, "source": video,
        "all_fine_fp32_vs_hf": error(actual, expected), "bf16_vs_fp32": error(amp, actual),
        "top1_class_indices": [int(t.argmax()) for t in (expected, actual, amp)],
        "tokens": n_tokens(masks).tolist(), "coverage": coverage.tolist(),
        "fp32": fp32, "bf16": bf16, "single_peak_allocated_bytes": single_peak,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }, indent=2))


if __name__ == "__main__":
    main()
