"""Stable CUDA packing of mixed-resolution VideoMAE-S tokens for inference."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor
from torch.cuda._utils import _CudaKernel

from .packed import Packed
from .video_vit import N_COARSE, N_REGIONS, SLOTS


class PackKernels(NamedTuple):
    describe: _CudaKernel
    gather: _CudaKernel


# Each of 392 rows contains one parent followed by its four children. A descriptor
# holds the candidate index, four bits of run length and six bits of coverage.
DESCRIBE = r"""
__device__ __forceinline__ int prefix(int n) {
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        int add = __shfl_up_sync(0xffffffffu, n, step);
        if ((threadIdx.x & 31) >= step) n += add;
    }
    return n;
}

extern "C" __global__ void describe(const unsigned char *mask, int *desc, int *sizes,
                                    int has_parent) {
    __shared__ int fresh[392], partial[16];
    const int row = threadIdx.x, clip = blockIdx.x, warp = row / 32;
    const int index = row * 5;
    const unsigned char *m = mask + clip * 1960;
    int keep = 0;
    if (row < 392) {
        #pragma unroll
        for (int j = 0; j < 5; ++j) keep |= (m[index + j] != 0) << j;
        fresh[row] = (keep & 1) ? 15 : (keep >> 1);
    }
    const int bad = __syncthreads_or(!has_parent && (keep & 1));

    // A block-wide exclusive scan gives the first retained token for each row.
    const int count = __popc(keep);
    const int inclusive = prefix(count);
    if ((row & 31) == 31) partial[warp] = inclusive;
    __syncthreads();
    if (warp == 0) {
        int sum = prefix(row < 16 ? partial[row] : 0);
        if (row < 16) partial[row] = sum;
    }
    __syncthreads();
    if (row == 0) sizes[clip] = bad ? -1 : partial[15];
    if (!keep) return;
    int pos = clip * 1960 + (warp ? partial[warp - 1] : 0) + inclusive - count;

    // Each fine cell persists independently until a coarse or fine replacement.
    int run[4] = {1, 1, 1, 1};
    int active = fresh[row];
    for (int next = row + 49; next < 392 && active; next += 49) {
        active &= ~fresh[next];
        #pragma unroll
        for (int k = 0; k < 4; ++k) run[k] += (active >> k) & 1;
    }
    if (keep & 1) {
        int longest = max(max(run[0], run[1]), max(run[2], run[3]));
        int cover = run[0] + run[1] + run[2] + run[3];
        desc[pos++] = (index << 10) | (longest << 6) | cover;
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (keep & (2 << k))
            desc[pos++] = ((index + 1 + k) << 10) | (run[k] << 6) | run[k];
    }
}
"""


GATHER = r"""
extern "C" __global__ void gather384(const int *desc, const int *sizes,
                                     const float *coarse, const float *fine,
                                     int sb, int ss, int sr, int sd,
                                     float *out, int *offsets, long long *ell, float *cover) {
    const int clip = blockIdx.y, lane = threadIdx.x & 31;
    const int token = blockIdx.x * 4 + threadIdx.x / 32;
    if (token >= sizes[clip]) return;

    // One warp per retained token. The batch prefix takes one warp reduction for B <= 32.
    int start = 0;
    for (int i = lane; i < clip; i += 32) start += sizes[i];
    #pragma unroll
    for (int step = 16; step; step /= 2)
        start += __shfl_xor_sync(0xffffffffu, start, step);
    const int dst = start + token;
    const int info = desc[clip * 1960 + token];
    if (lane == 0) {
        if (!token) {
            offsets[clip] = start;
            if (clip + 1 == gridDim.y) offsets[clip + 1] = start + sizes[clip];
        }
        ell[dst] = (info >> 6) & 15;
        cover[dst] = float(info & 63);
    }
    const int idx = info >> 10, row = idx / 5, kind = idx % 5;
    const float *src = kind ? fine + ((clip * 392LL + row) * 4 + kind - 1) * 384
                            : coarse + (long long)clip * sb + (long long)(row / 49) * ss
                                     + (long long)(row % 49) * sr;
    const int stride = kind ? 1 : sd;
    #pragma unroll
    for (int j = lane; j < 384; j += 32)
        out[dst * 384LL + j] = src[(long long)j * stride];
}
"""


def compile_pack() -> PackKernels:
    """Compile once on the current CUDA device, outside any measured interval."""
    return PackKernels(torch.cuda._compile_kernel(DESCRIBE, "describe"),
                       torch.cuda._compile_kernel(GATHER, "gather384"))


def fast_pack(kernels: PackKernels, coarse: Tensor | None, fine: Tensor, valid: Tensor) -> Packed:
    """Pack inference embeddings in canonical candidate order with one host read of clip lengths.

    RLT can omit the parent embeddings. Any selected parent then raises before the gather.
    Exact allocation and the packed attention interface require the total and longest sizes.
    """
    if torch.is_grad_enabled():
        raise RuntimeError("fast_pack is inference only and requires torch.no_grad()")
    b: int = len(fine)
    if (not 0 < b <= 65535 or not fine.is_cuda or fine.device.index != torch.cuda.current_device()
            or fine.shape != (b, SLOTS, N_REGIONS, 4, 384) or fine.dtype != torch.float32
            or valid.shape != (b, SLOTS, N_REGIONS, 5) or valid.dtype != torch.bool or valid.device != fine.device):
        raise ValueError("Expected CUDA FP32 children [B,8,49,4,384] and bool mask [B,8,49,5] on current device")
    if coarse is not None and (coarse.device != fine.device or coarse.dtype != torch.float32
                               or coarse.shape != (b, SLOTS, N_REGIONS, 384) or max(coarse.stride()) >= 2**31):
        raise ValueError("Expected colocated FP32 parents [B,8,49,384] with signed int32 strides")
    desc: Tensor = fine.new_empty((b, N_COARSE * 5), dtype=torch.int32)
    sizes: Tensor = desc.new_empty(b)
    kernels.describe(grid=(b, 1, 1), block=(512, 1, 1),
                     args=[valid.contiguous(), desc, sizes, int(coarse is not None)])
    lengths: list[int] = sizes.tolist()
    if min(lengths) <= 0:
        raise ValueError(f"Empty clip or coarse token selected without parent embeddings, lengths={lengths}")
    total: int = sum(lengths)
    longest: int = max(lengths)
    batch: Packed = Packed(fine.new_empty((total, 384)), desc.new_empty(b + 1), longest,
                           desc.new_empty(total, dtype=torch.long), fine.new_empty(total))
    parent: Tensor = coarse if coarse is not None else fine[..., 0, :]
    kernels.gather(grid=((longest + 3) // 4, b, 1), block=(128, 1, 1),
                   args=[desc, sizes, parent, fine.contiguous(), *parent.stride(),
                         batch.tokens, batch.offsets, batch.ell, batch.cover])
    return batch
