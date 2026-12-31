"""CUDA inference features for the one-block, 384-channel memoryless policy."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.cuda._utils import _CudaKernel

from .budgets import Inputs
from .cuda_benchmark import Emb, Selector
from .splitv_policy import SplitVPolicy, actions_to_valid
from .video_tokens import rlt_diff
from .video_vit import MixedVideoViT, N_REGIONS, SLOTS

# One warp owns a region. Its parent is loaded only once, and the four normalized
# dots stay in registers. Use FP32 throughout, including the 1e-8 clamp on each norm.
SOURCE = r"""
__device__ __forceinline__ float sum32(float value) {
    #pragma unroll
    for (int step = 16; step; step /= 2)
        value += __shfl_xor_sync(0xffffffffu, value, step);
    return value;
}

extern "C" __global__ void cosine384(const float *parent, const float *child, float *out) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    float p[12], pp = 0.f;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        p[j] = parent[row * 384 + j * 32 + lane];
        pp += p[j] * p[j];
    }
    const float pn = fmaxf(sqrtf(sum32(pp)), 1.e-8f);
    float mean = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float cc = 0.f, dot = 0.f;
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            const float c = child[(row * 4 + k) * 384 + j * 32 + lane];
            cc += c * c;
            dot += p[j] * c;
        }
        mean += sum32(dot) / (pn * fmaxf(sqrtf(sum32(cc)), 1.e-8f));
    }
    if (lane == 0) out[row] = 1.f - 0.25f * mean;
}
"""


def compile_cosine() -> _CudaKernel:
    return torch.cuda._compile_kernel(SOURCE, "cosine384")


def cosine(kernel: _CudaKernel, coarse: Tensor, fine: Tensor) -> Tensor:
    b = len(coarse)
    if (coarse.shape != (b, SLOTS, N_REGIONS, 384) or fine.shape != (b, SLOTS, N_REGIONS, 4, 384)
            or not b or not coarse.is_cuda or coarse.device != fine.device
            or coarse.device.index != torch.cuda.current_device() or not coarse.is_contiguous()
            or not fine.is_contiguous() or coarse.dtype != torch.float32 or fine.dtype != torch.float32):
        raise ValueError("Expected contiguous CUDA FP32 [B,8,49,384] parents and four children on current device")
    output = coarse.new_empty(b, SLOTS, N_REGIONS)
    # 392 regions per clip is an exact multiple of four warps per block.
    kernel(grid=(output.numel() // 4, 1, 1), block=(128, 1, 1), args=[coarse, fine, output])
    return output


class Projection(NamedTuple):
    weight: Tensor
    bias: Tensor


class Coarse(NamedTuple):
    qkv: Projection
    proj: Projection
    fc1: Projection
    fc2: Projection


def freeze(model: MixedVideoViT) -> Coarse:
    """Cache only the casts that the original BF16 autocast performs on each inference."""
    block = model.blocks[0]
    if (model.training or model.dim != 384 or block.heads != 6
            or any(p.requires_grad for p in block.parameters())):
        raise ValueError("Expected a frozen VideoMAE-S in eval mode")
    return Coarse(*(Projection(layer.weight.bfloat16(), layer.bias.bfloat16())
                    for layer in (block.qkv, block.proj, block.fc1, block.fc2)))


def context(model: MixedVideoViT, weights: Coarse, coarse: Tensor) -> Tensor:
    if not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16:
        raise ValueError("Coarse inference requires CUDA BF16 autocast")
    block = model.blocks[0]
    x = coarse.view(-1, N_REGIONS, 384)
    qkv = F.linear(block.norm1(x), *weights.qkv)
    q, k, v = qkv.view(len(x), N_REGIONS, 3, 6, 64).permute(2, 0, 3, 1, 4).unbind(0)
    z = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
    h = x + F.linear(z, *weights.proj)
    result = h + F.linear(F.gelu(F.linear(block.norm2(h), *weights.fc1)), *weights.fc2)
    return result.view_as(coarse)


def log_changes(scores: Tensor) -> Tensor:
    return torch.log(scores.clamp(max=1e3) + 1e-3).masked_fill(torch.isinf(scores), 0.)


def features(model: MixedVideoViT, weights: Coarse, kernel: _CudaKernel, x: Tensor, emb: Emb) -> Inputs:
    coarse = emb[0].contiguous()
    return {"parent": context(model, weights, coarse), "cos": cosine(kernel, coarse, emb[1]),
            "diff": log_changes(rlt_diff(x))}


def eager(model: MixedVideoViT, weights: Coarse, kernel: _CudaKernel, policy: SplitVPolicy, mu: float) -> Selector:
    def select(x: Tensor, emb: Emb) -> Tensor:
        return actions_to_valid(policy.parallel_mode(features(model, weights, kernel, x, emb), mu)[1])
    return select


class Replay(NamedTuple):
    """One immutable model/seed and batch shape, bound to a single execution stream."""
    graph: torch.cuda.CUDAGraph
    coarse: Tensor
    cos: Tensor
    scores: Tensor
    price: Tensor
    output: Tensor
    kernel: _CudaKernel
    model: MixedVideoViT
    policy: SplitVPolicy
    weights: Coarse
    stream: torch.cuda.Stream


@torch.no_grad()
def prepare(model: MixedVideoViT, weights: Coarse, kernel: _CudaKernel, policy: SplitVPolicy, bs: int) -> Replay:
    """Capture the coarse block and policy with persistent inputs, once per shape and trained seed."""
    if bs < 1 or policy.memory or model.training or policy.training:
        raise ValueError("Replay requires a positive batch size and an eval-mode memoryless policy")
    device = model.head.weight.device
    coarse = torch.zeros(bs, SLOTS, N_REGIONS, 384, device=device)
    cos = torch.zeros(bs, SLOTS, N_REGIONS, device=device)
    scores = torch.zeros(bs, SLOTS, N_REGIONS, 4, device=device)
    price = torch.zeros(bs, device=device)

    def block() -> Tensor:
        inp = {"parent": context(model, weights, coarse), "cos": cos, "diff": log_changes(scores)}
        return actions_to_valid(policy.parallel_mode(inp, price)[1])

    stream = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for _ in range(3):
            block()
        with torch.cuda.graph(graph, stream=side):
            output = block()
    stream.wait_stream(side)
    return Replay(graph, coarse, cos, scores, price, output, kernel, model, policy, weights, stream)


def replay(state: Replay, mu: float) -> Selector:
    """Refresh all features on every call. Return an independent mask safe across subsequent replays."""
    @torch.no_grad()
    def select(x: Tensor, emb: Emb) -> Tensor:
        coarse, fine = emb
        if (x.shape != (len(state.coarse), 16, 3, 224, 224) or coarse.shape != state.coarse.shape
                or coarse.device != state.coarse.device or x.device != coarse.device
                or coarse.dtype != torch.float32 or x.dtype != torch.float32
                or torch.cuda.current_stream() != state.stream):
            raise ValueError("Replay inputs must match the prepared batch, device and CUDA stream")
        state.coarse.copy_(coarse)
        state.cos.copy_(cosine(state.kernel, state.coarse, fine))
        state.scores.copy_(rlt_diff(x))
        state.price.fill_(mu)
        state.graph.replay()
        return state.output.clone()
    return select
