"""Audit the CPU counter at the two upstream endpoints, separate from performance runs."""

import json
from typing import TypedDict

import torch
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from splitv.video_tokens import uniform
from splitv.video_vit import FRAMES, MixedVideoViT, gflops


class Count(TypedDict):
    tokens: int
    default_count: int
    math_count: int
    analytical: int
    attention_products: int


def audit(model: MixedVideoViT, clip: Tensor, mask: Tensor) -> Count:
    tokens: int = int(mask.sum())
    analytical: int = round(float(gflops(tokens)) * 1e9)
    products: int = 4 * len(model.blocks) * tokens**2 * model.dim
    with FlopCounterMode(display=False) as default_counter:
        original: Tensor = model(clip, mask)
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as math_counter:
        explicit: Tensor = model(clip, mask)
    torch.testing.assert_close(original, explicit, atol=1e-4, rtol=0)
    math_count: int = math_counter.get_total_flops()
    if math_count != analytical:
        raise ValueError(f"At {tokens} tokens math SDPA counted {math_count}, expected {analytical}")
    return {"tokens": tokens, "default_count": default_counter.get_total_flops(), "math_count": math_count,
            "analytical": analytical, "attention_products": products}


@torch.no_grad()
def main() -> None:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model: MixedVideoViT = MixedVideoViT(pretrained=False).eval()
        clip: Tensor = torch.randn(1, FRAMES, 3, 224, 224)
        counts: list[Count] = [audit(model, clip, uniform(1, fine, "cpu")) for fine in (False, True)]
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
