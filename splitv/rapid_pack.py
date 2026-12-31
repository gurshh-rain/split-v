"""Inference-only packing, including lazy parent projection and fixed-budget scheduling."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor
from torch.cuda._utils import _CudaKernel

from . import rapid_embed as emb
from .fast_pack import DESCRIBE
from .packed import Packed
from .rapid_policy import Quota
from .video_vit import N_COARSE, N_FULL, N_REGIONS, SLOTS

# Build a compact parent list from the mask, never from floating-point embeddings.
# Only 49*8 parent candidates exist per clip. One warp handles each group of 32.
COMPACT = r"""
extern "C" __global__ void indices392(const unsigned char *mask, const int *counts,
                                       int *indices, int *rank, int capacity) {
    const int i = threadIdx.x, clip = blockIdx.x, row = clip*392 + i;
    const int lane = i%32, warp = i/32;
    __shared__ int base[16];
    bool active = (i < 392) && mask[5*row];
    unsigned int group = __ballot_sync(0xffffffffu, active);
    if (!lane) base[warp] = __popc(group);
    __syncthreads();
    if (!active) return;
    int offset = __popc(group & ((1u<<lane)-1));
    for (int j=0; j<warp; ++j) offset += base[j];
    for (int j=0; j<clip; ++j) offset += counts[j];
    if (offset >= capacity) {
        __assertfail("parent capacity exceeded", "rapid_pack.py", 1, "indices392", sizeof(char));
        return;
    }
    indices[offset] = row;
    rank[row] = offset;
}
"""

# MODE 0 takes positioned parents and children. MODE 1 positions the selected
# fine tokens on demand. MODE 2 additionally addresses the compact parent list.
GATHER = r"""
extern "C" __global__ void gather_rows(const int *desc, const int *sizes, const int *rank,
                                       const float4 *parents, const float4 *fine, const ushort4 *bf,
                                       const float4 *pos, float4 *dst, int *offsets,
                                       long long *ell, float *cover, int capacity) {
    const int tid = threadIdx.x, lane = tid & 31, clip = blockIdx.y;
    const int token = blockIdx.x*4 + tid/32;
    if (token >= sizes[clip]) return;
    // Include all preceding clips even past the first warp of sequence lengths.
    int start = 0;
    for (int i=lane; i<clip; i+=32) start += sizes[i];
    #pragma unroll
    for (int step=16; step; step>>=1) start += __shfl_xor_sync(0xffffffffu, start, step);
    int dest = start+token;
    if (dest >= capacity) {
        __assertfail("token capacity exceeded", "rapid_pack.py", 1, "gather_rows", sizeof(char));
        return;
    }
    const int meta = desc[clip*1960 + token];
    const int index = meta>>10, kind = index%5, row = clip*392 + index/5;
    if (!lane) {
        if (!token) {
            offsets[clip] = start;
            if (clip+1 == gridDim.y) offsets[clip+1] = start+sizes[clip];
        }
        ell[dest] = (meta>>6)&15;
        cover[dest] = float(meta & 63);
    }
    #pragma unroll
    for (int j=lane; j<96; j+=32) {
        float4 value;
        if (!kind) {
            const int idx = MODE == 2 ? rank[row] : row;
            value = parents[96*idx+j];
        } else {
            const int idx = 96*(4*row+kind-1)+j;
            if (MODE==0) {
                value = fine[idx];
            } else {
                ushort4 data = bf[idx];
                float4 add = pos[idx%(1568*96)];
                value = make_float4(__uint_as_float((unsigned)data.x<<16)+add.x,
                                    __uint_as_float((unsigned)data.y<<16)+add.y,
                                    __uint_as_float((unsigned)data.z<<16)+add.z,
                                    __uint_as_float((unsigned)data.w<<16)+add.w);
            }
        }
        dst[dest*96+j] = value;
    }
}
"""


class Ops(NamedTuple):
    describe: _CudaKernel
    indices: _CudaKernel
    dense: _CudaKernel
    fine: _CudaKernel
    sparse: _CudaKernel


def compile_ops() -> Ops:
    return Ops(torch.cuda._compile_kernel(DESCRIBE, "describe"),
               torch.cuda._compile_kernel(COMPACT, "indices392"),
               *(torch.cuda._compile_kernel(f"#define MODE {mode}\n" + GATHER, "gather_rows")
                 for mode in range(3)))


class Layout(NamedTuple):
    desc: Tensor
    lengths: Tensor
    total: int
    longest: int
    parent_counts: Tensor
    parents: int


def _describe(ops: Ops, valid: Tensor, q: Quota | None, mode: str) -> Layout:
    b = len(valid)
    if (not 1 <= b <= 64 or not valid.is_contiguous() or not valid.is_cuda or valid.dtype != torch.bool
            or valid.shape != (b, SLOTS, N_REGIONS, 5) or valid.device.index != torch.cuda.current_device()
            or torch.is_grad_enabled()):
        raise ValueError(f"Expected contiguous inference masks for 1 to 64 clips, got {valid.shape}")
    desc = valid.new_empty((b, N_COARSE*5), dtype=torch.int32)
    sizes = desc.new_empty(b)
    ops.describe(grid=(b,1,1), block=(512,1,1), args=[valid,desc,sizes,int(mode != "fine")])
    if q is not None:
        # Both counts are guaranteed by stable ranking, checked offline for every recorded mask.
        return Layout(desc, sizes, b*q.tokens, q.tokens, sizes.new_full((b,), q.parents), b*q.parents)
    if mode == "sparse":
        counts = valid[...,0].sum((1,2),dtype=torch.int32)
        lengths, parents = torch.stack([sizes, counts]).tolist()
        count = sum(parents)
    else:
        lengths = sizes.tolist()
        counts, count = sizes, 0
    if min(lengths) <= 0 or max(lengths) > N_FULL:
        raise ValueError(f"Invalid clip lengths {lengths} for {mode}")
    return Layout(desc, sizes, sum(lengths), max(lengths), counts, count)


def _emit(kernel: _CudaKernel, plan: Layout, rank: Tensor, parents: Tensor, fine: Tensor, pos: Tensor) -> Packed:
    n, longest, b = plan.total, plan.longest, len(plan.lengths)
    batch = Packed(pos.new_empty((n,384)), rank.new_empty(b+1), longest,
                   rank.new_empty(n,dtype=torch.long), pos.new_empty(n))
    kernel(grid=((longest+3)//4,b,1), block=(128,1,1),
           args=[plan.desc,plan.lengths,rank,parents,fine,fine,pos,batch.tokens,
                 batch.offsets,batch.ell,batch.cover,n])
    return batch


def dense(ops: Ops, q: Quota | None, inputs: tuple[Tensor, Tensor], valid: Tensor) -> Packed:
    parent, fine = inputs
    if (parent.shape != (len(valid),8,49,384) or fine.shape != (len(valid),8,49,4,384)
            or any(x.dtype != torch.float32 or not x.is_contiguous() or x.device != valid.device
                   or x.data_ptr()%16 for x in inputs)):
        raise ValueError("Expected positioned contiguous mixed embeddings")
    plan = _describe(ops, valid, q, "dense")
    return _emit(ops.dense,plan,plan.lengths,parent,fine,fine)


def _check_raw(w: emb.Weights, raw: Tensor, valid: Tensor) -> None:
    if (raw.shape != (len(valid)*N_FULL,384) or raw.dtype != torch.bfloat16 or not raw.is_contiguous()
            or raw.device != valid.device or raw.data_ptr()%8 or w.fine_pos.device != valid.device):
        raise ValueError("Expected contiguous BF16 child embeddings without position")


def fine_only(ops: Ops, w: emb.Weights, inputs: tuple[Tensor, Tensor], valid: Tensor) -> Packed:
    _, raw = inputs
    _check_raw(w, raw, valid)
    plan = _describe(ops, valid, None, "fine")
    return _emit(ops.fine,plan,plan.lengths,w.coarse_pos,raw,w.fine_pos)


def sparse(ops: Ops, w: emb.Weights, q: Quota | None, inputs: tuple[Tensor, Tensor], valid: Tensor) -> Packed:
    x, raw = inputs
    _check_raw(w, raw, valid)
    plan = _describe(ops, valid, q, "sparse")
    indices = plan.lengths.new_empty(plan.parents)
    rank = plan.lengths.new_empty(len(x)*N_COARSE)
    ops.indices(grid=(len(x),1,1),block=(512,1,1),args=[valid,plan.parent_counts,indices,rank,plan.parents])
    parent = emb.selected(w,x,raw,indices)
    return _emit(ops.sparse,plan,rank,parent,raw,w.fine_pos)
