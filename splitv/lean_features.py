"""Frozen memoryless policy ablations, fused pixel motion and fine-only RLT embeddings."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.cuda._utils import _CudaKernel

from .budgets import Inputs
from .cuda_benchmark import Emb, Selector
from .fast_features import Coarse, context, log_changes
from .splitv_policy import SplitVPolicy, actions_to_valid
from .video_tokens import rlt_diff
from .video_vit import GRID_FINE, N_REGIONS, SLOTS, MixedVideoViT, to_regions

Decision = Callable[[SplitVPolicy, Inputs, Tensor, Tensor], Tensor]

# One block loads the RGB differences of a single 32x32 region. The channel mean
# follows ATen's CUDA Reduce.cuh for three channels. For interleaved RGB, lanes 0
# and 1 reduce (R+B) and G. For planar RGB a single lane reduces R, G, B in order.
# Keep the native pooling loop's row-major FP32 addition order in each child.
MOTION = r"""
extern "C" __global__ void patch_motion(const float *x, float *out, int interleaved) {
    const int region = blockIdx.x % 49;
    const int slot = (blockIdx.x / 49) % 8;
    const int clip = blockIdx.x / 392;
    const int tid = threadIdx.x;
    if (slot == 0) {
        if (tid < 4) out[4 * blockIdx.x + tid] = __int_as_float(0x7f800000);
        return;
    }
    const int frame = (16 * clip + 2 * slot - 2) * 3 * 224 * 224;
    const int delta = 3 * 3 * 224 * 224;
    const int stride = interleaved ? 1 : 224 * 224;
    const int base = (region / 7) * 32 * 224 + (region % 7) * 32;
    __shared__ float patches[4][257];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = i * 4 + (tid >> 5);
        const int col = tid & 31;
        const int p = base + row * 224 + col;
        const int ptr = frame + (interleaved ? p * 3 : p);
        const float r = fabsf(x[ptr + delta] - x[ptr]);
        const float g = fabsf(x[ptr + stride + delta] - x[ptr + stride]);
        const float b = fabsf(x[ptr + 2 * stride + delta] - x[ptr + 2 * stride]);
        const float sum = interleaved ? ((r + b) + g) : ((r + g) + b);
        const int child = 2 * (row >> 4) + (col >> 4);
        patches[child][16 * (row & 15) + (col & 15)] = __fmul_rn(sum, 1.f / 3.f);
    }
    __syncthreads();
    if (tid < 4) {
        float sum = 0.f;
        #pragma unroll 16
        for (int p = 0; p < 256; ++p)
            sum = __fadd_rn(sum, patches[tid][p]);
        out[4 * blockIdx.x + tid] = sum * (1.f / 256.f);
    }
}
"""


def compile_motion() -> _CudaKernel:
    return torch.cuda._compile_kernel(MOTION, "patch_motion")


def _write_motion(kernel: _CudaKernel, x: Tensor, output: Tensor) -> None:
    b = len(x)
    if (not 1 <= b <= 891 or x.shape != (b, 16, 3, 224, 224) or not x.is_cuda
            or x.device.index != torch.cuda.current_device() or x.dtype != torch.float32):
        raise ValueError("Motion requires CUDA FP32 [B,16,3,224,224] on the current device, 1 <= B <= 891")
    interleaved = x.stride(2) == 1
    if not (x.permute(0, 1, 3, 4, 2) if interleaved else x).is_contiguous():
        raise ValueError(f"Expected contiguous planar or interleaved RGB, got strides {x.stride()}")
    kernel(grid=(b * SLOTS * N_REGIONS, 1, 1), block=(128, 1, 1), args=[x, output, int(interleaved)])


def motion(kernel: _CudaKernel, x: Tensor) -> Tensor:
    """Return raw RLT motion, including positive infinity in the first slot."""
    output = x.new_empty(len(x), SLOTS, N_REGIONS, 4)
    _write_motion(kernel, x, output)
    return output


def fine_embed(model: MixedVideoViT, x: Tensor) -> Tensor:
    """Reproduce model.embed(x)[1] and skip every branch unused by RLT."""
    fine = model.patch(x.transpose(1, 2))
    pos = model.pos.view(1, SLOTS, GRID_FINE, GRID_FINE, model.dim).permute(0, 4, 1, 2, 3)
    return to_regions(fine + pos)


def _logits(policy: SplitVPolicy, inp: Inputs, zero_gates: Tensor) -> Tensor:
    """Use the same CUDA GRU cell with W_hh @ 0 supplied directly, preserving both bias vectors."""
    if policy.memory or policy.training:
        raise ValueError("Zero-state inference needs an eval-mode memoryless policy")
    with torch.autocast("cuda", enabled=False):
        static = policy._static_features(inp)
        b, s, r, d = static.shape
        spatial = policy.spatial(static.reshape(b * s, r, d))
        cell = policy.gru
        gates = F.linear(spatial.reshape(-1, d), cell.weight_ih)
        hx = zero_gates.view(-1)[:b * s * r * d].view(-1, d)
        hidden = torch.ops.aten._thnn_fused_gru_cell.default(
            gates, zero_gates, hx, cell.bias_ih, cell.bias_hh)[0]
        return policy.head(hidden).view(b, s, r, 3).masked_fill(policy._reuse_mask, float("-inf"))


def simplified_logits(policy: SplitVPolicy, inp: Inputs) -> Tensor:
    """Return logits for comparison with parallel_mode before price adjustment."""
    return _logits(policy, inp, inp["parent"].new_zeros(len(inp["parent"]) * SLOTS * N_REGIONS, 3 * policy.d))


def raw(logits: Tensor, price: Tensor, policy: SplitVPolicy) -> Tensor:
    """Removing the shared log-normalizer can change rounding at near ties."""
    return (logits - price.reshape(len(logits), 1, 1, 1) * policy._action_cost).argmax(-1)


def scored(logits: Tensor, price: Tensor, policy: SplitVPolicy) -> Tensor:
    return raw(F.log_softmax(logits, -1), price, policy)


def original(policy: SplitVPolicy, inp: Inputs, price: Tensor, zero_gates: Tensor) -> Tensor:
    return policy.parallel_mode(inp, price)[1]


def simplified(policy: SplitVPolicy, inp: Inputs, price: Tensor, zero_gates: Tensor) -> Tensor:
    return scored(_logits(policy, inp, zero_gates), price, policy)


def unnormalized(policy: SplitVPolicy, inp: Inputs, price: Tensor, zero_gates: Tensor) -> Tensor:
    return raw(_logits(policy, inp, zero_gates), price, policy)


class Replay(NamedTuple):
    """Keep every graph input and the associated frozen model alive on the capture stream."""
    graph: torch.cuda.CUDAGraph
    coarse: Tensor
    cos: Tensor
    scores: Tensor
    price: Tensor
    zero_gates: Tensor
    output: Tensor
    cos_kernel: _CudaKernel
    motion_kernel: _CudaKernel | None
    model: MixedVideoViT
    policy: SplitVPolicy
    weights: Coarse
    stream: torch.cuda.Stream


@torch.no_grad()
def prepare(model: MixedVideoViT, weights: Coarse, cos_kernel: _CudaKernel, motion_kernel: _CudaKernel | None,
            policy: SplitVPolicy, bs: int, decision: Decision) -> Replay:
    """Capture a fixed decision function. Explicit None selects the reference rlt_diff implementation."""
    if bs < 1 or policy.memory or model.training or policy.training:
        raise ValueError("Expected positive batch size, eval-mode backbone and eval-mode memoryless policy")
    device = model.head.weight.device
    coarse = torch.zeros(bs, SLOTS, N_REGIONS, 384, device=device)
    cos = torch.zeros(bs, SLOTS, N_REGIONS, device=device)
    scores = torch.zeros(bs, SLOTS, N_REGIONS, 4, device=device)
    price = torch.zeros(bs, device=device)
    zero_gates = torch.zeros(bs * SLOTS * N_REGIONS, 3 * policy.d, device=device)

    def block() -> Tensor:
        inp = {"parent": context(model, weights, coarse), "cos": cos, "diff": log_changes(scores)}
        return actions_to_valid(decision(policy, inp, price, zero_gates))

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
    return Replay(graph, coarse, cos, scores, price, zero_gates, output, cos_kernel, motion_kernel,
                  model, policy, weights, stream)


def replay(state: Replay, mu: float) -> Selector:
    """Write fused operations straight into replay buffers, preserving independent mask ownership."""
    @torch.no_grad()
    def select(x: Tensor, emb: Emb) -> Tensor:
        coarse, fine = emb
        b = len(state.coarse)
        if (x.shape != (b, 16, 3, 224, 224) or coarse.shape != state.coarse.shape
                or fine.shape != (b, SLOTS, N_REGIONS, 4, 384) or not fine.is_contiguous()
                or any(t.device != state.coarse.device or t.dtype != torch.float32 for t in (x, coarse, fine))
                or torch.cuda.current_stream() != state.stream):
            raise ValueError("Replay requires the prepared batch, FP32 inputs, contiguous fine tokens and same stream")
        state.coarse.copy_(coarse)
        state.cos_kernel(grid=(state.cos.numel() // 4, 1, 1), block=(128, 1, 1),
                         args=[state.coarse, fine, state.cos])
        if state.motion_kernel is None:
            state.scores.copy_(rlt_diff(x))
        else:
            _write_motion(state.motion_kernel, x, state.scores)
        state.price.fill_(mu)
        state.graph.replay()
        return state.output.clone()
    return select
