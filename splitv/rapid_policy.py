"""Predict mixed-resolution masks using children first, before any coarse patch projection."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor
from torch.cuda._utils import _CudaKernel

from .video_vit import N_COARSE, N_FULL, N_REGIONS, SLOTS


class Quota(NamedTuple):
    active: int
    split: int

    @property
    def tokens(self) -> int:
        return self.active + 3 * self.split

    @property
    def parents(self) -> int:
        return self.active - self.split


def allocation(target: float, expected_splits: float) -> Quota:
    """Round only the per-clip total, then match the training split count subject to coverage."""
    tokens = round(N_FULL * target)
    low = max(0, (tokens - N_COARSE + 2) // 3)
    high = min(tokens // 4, (tokens - N_REGIONS) // 3)
    if low > high:
        raise ValueError(f"No feasible mixed mask with {tokens} tokens")
    split = min(high, max(low, round(expected_splits)))
    return Quota(tokens - 3 * split, split)


POOL = r"""
extern "C" __global__ void proxy384(const unsigned short *raw, const float *pos,
                                     float *avg, float *disp) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    float total = 0.f, variation = 0.f;
    #pragma unroll
    for (int j = lane; j < 384; j += 32) {
        int i = row * 1536 + j;
        float a = __uint_as_float((unsigned)raw[i] << 16);
        float b = __uint_as_float((unsigned)raw[i+384] << 16);
        float c = __uint_as_float((unsigned)raw[i+768] << 16);
        float d = __uint_as_float((unsigned)raw[i+1152] << 16);
        float m = 0.25f * ((a+b)+(c+d));
        avg[row*384+j] = m + pos[(row%392)*384+j];
        float v = (a*a+b*b) + (c*c+d*d);
        total += v;
        variation += v - 4.f*m*m;
    }
    #pragma unroll
    for (int step=16; step; step/=2) {
        total += __shfl_xor_sync(0xffffffffu, total, step);
        variation += __shfl_xor_sync(0xffffffffu, variation, step);
    }
    if (!lane) disp[row] = fmaxf(variation, 0.f) / fmaxf(total, 1.e-8f);
}
"""


def compile_pool() -> _CudaKernel:
    return torch.cuda._compile_kernel(POOL, "proxy384")


def features(op: _CudaKernel, raw: Tensor, position: Tensor) -> tuple[Tensor, Tensor]:
    """Pool four BF16 patches and measure the fraction of energy lost by spatial averaging."""
    b = len(raw) // N_FULL
    if (raw.shape != (b * N_FULL, 384) or not b or not raw.is_contiguous() or raw.dtype != torch.bfloat16
            or not raw.is_cuda or raw.device.index != torch.cuda.current_device() or position.device != raw.device
            or position.shape != (1, SLOTS, N_REGIONS, 384) or not position.is_contiguous()
            or position.dtype != torch.float32):
        raise ValueError(f"Bad raw fine projection {raw.shape}, {raw.dtype} or position {position.shape}")
    pooled = raw.new_empty((b, SLOTS, N_REGIONS, 384), dtype=torch.float32)
    spread = pooled.new_empty((b, SLOTS, N_REGIONS))
    op(grid=(b * N_COARSE // 4, 1, 1), block=(128, 1, 1), args=[raw, position, pooled, spread])
    return pooled, spread


DECIDE = r"""
__device__ __forceinline__ void write_mask(unsigned char *m, bool use, bool split) {
    m[0] = use && !split;
    #pragma unroll
    for (int j=1; j<5; ++j) m[j] = use && split;
}

extern "C" __global__ void price_mask(const float *scores, double price, int count, unsigned char *out) {
    float mu = (float)price;
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= count) return;
    const float *v = scores + 3*i;
    float a = (i%392 < 49) ? -1.e20f : v[0];
    float b = v[1] - mu;
    float c = v[2] - 4.f*mu;
    write_mask(out + i*5, a < fmaxf(b,c), c > b);
}

__device__ __forceinline__ int rank392(const float *values, int i, float mine) {
    int better = 0;
    #pragma unroll 8
    for (int j=0; j<392; ++j) {
        float v = values[j];
        better += (v > mine) || (v == mine && j < i);
    }
    return better;
}

extern "C" __global__ void quota_mask(const float *scores, double price, int active, int split, unsigned char *out) {
    float mu = (float)price;
    __shared__ float values[392];
    int i = threadIdx.x;
    int row = blockIdx.x * 392 + i;
    const float *v = scores + row*3;
    float priority = i < 49 ? 1.e20f : fmaxf(v[1]-mu, v[2]-4.f*mu) - v[0];
    values[i] = priority;
    __syncthreads();
    bool use = rank392(values, i, priority) < active;
    float benefit = use ? v[2]-v[1] : -1.e20f;
    __syncthreads();
    values[i] = benefit;
    __syncthreads();
    bool fine = rank392(values, i, benefit) < split;
    write_mask(out + row*5, use, fine);
}
"""


class Decisions(NamedTuple):
    price: _CudaKernel
    quota: _CudaKernel


def compile_decisions() -> Decisions:
    return Decisions(*(torch.cuda._compile_kernel(DECIDE, key) for key in ("price_mask", "quota_mask")))


def decide(ops: Decisions, logits: Tensor, price: float, q: Quota | None) -> Tensor:
    b = len(logits)
    if (not logits.is_cuda or logits.device.index != torch.cuda.current_device() or logits.dtype != torch.float32
            or not logits.is_contiguous() or logits.shape != (b, SLOTS, N_REGIONS, 3) or not b):
        raise ValueError(f"Expected contiguous CUDA FP32 policy scores, got {logits.shape} {logits.dtype}")
    out = logits.new_empty((b, SLOTS, N_REGIONS, 5), dtype=torch.bool)
    if q is None:
        ops.price(grid=((b * N_COARSE + 127) // 128, 1, 1), block=(128, 1, 1),
                  args=[logits, price, b * N_COARSE, out])
    else:
        if not (N_REGIONS <= q.active <= N_COARSE and 0 <= q.split <= q.active):
            raise ValueError(f"Bad quota {q}")
        ops.quota(grid=(b, 1, 1), block=(N_COARSE, 1, 1), args=[logits, price, q.active, q.split, out])
    return out
