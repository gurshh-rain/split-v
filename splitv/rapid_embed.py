"""BF16 non-overlapping VideoMAE-S projections for dense or selected parent inference.

Each CUDA tile gathers 16 rows of one interleaved RGB frame. The child projection sees
time, row, column and channel in that order. The APT convolution consumes those four
unpositioned projections in TL, TR, BL, BR order. Different GEMM reduction trees can
change BF16 rounding relative to cuDNN, so compare predictions on matched batches.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.cuda._utils import _CudaKernel

from .fast_features import Projection
from .video_vit import GRID_FINE, N_COARSE, N_FULL, N_REGIONS, SLOTS, MixedVideoViT, to_regions

CUDA = r"""
__device__ __forceinline__ unsigned int bf2(float a, float b) {
    unsigned int packed;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(b), "f"(a));
    return packed;
}

__device__ __forceinline__ uint2 bf4(float4 x) {
    return make_uint2(bf2(x.x, x.y), bf2(x.z, x.w));
}

// Four blocks per parent, one for each (frame, vertical half). Thread i
// reads a float4 in two consecutive scan lines. Each line holds 24 float4s.
__device__ __forceinline__ int source4(int parent) {
    const int frame = (parent / 49) * 2 + ((blockIdx.x >> 1) & 1);
    const int y = ((parent % 49) / 7) * 32 + (blockIdx.x & 1) * 16 + (threadIdx.x / 24) * 2;
    return (frame * 224 + y) * 168 + (parent % 7) * 24 + threadIdx.x % 24;
}

__device__ __forceinline__ void write_fine(uint2 *patches, float4 top, float4 bottom) {
    const int child = 2 * (blockIdx.x & 1) + (threadIdx.x % 24) / 12;
    const int frame = (blockIdx.x >> 1) & 1;
    const int offset = (((blockIdx.x >> 2) * 4 + child) * 2 + frame) * 192
                     + (threadIdx.x / 24) * 24 + threadIdx.x % 12;
    patches[offset] = bf4(top);
    patches[offset + 12] = bf4(bottom);
}

__device__ __forceinline__ float pooled(const float *tile, int col) {
    const int p = (threadIdx.x / 24) * 192 + (col / 3) * 6 + col % 3;
    const float upper = __fadd_rn(tile[p], tile[p + 3]);
    return __fadd_rn(__fadd_rn(upper, tile[p + 96]), tile[p + 99]) * 0.25f;
}

__device__ __forceinline__ void write_coarse(unsigned int *patches, float4 top, float4 bottom) {
    __shared__ float4 tile[384];
    const int i = (threadIdx.x / 24) * 48 + threadIdx.x % 24;
    tile[i] = top;
    tile[i + 24] = bottom;
    __syncthreads();
    const float *src = reinterpret_cast<const float *>(tile);
    const int col = 2 * (threadIdx.x % 24);
    patches[blockIdx.x * 192 + threadIdx.x] = bf2(pooled(src, col), pooled(src, col + 1));
}

extern "C" __global__ void children(const float4 *rgb, uint2 *fine) {
    const int src = source4(blockIdx.x >> 2);
    write_fine(fine, rgb[src], rgb[src + 168]);
}

extern "C" __global__ void dense(const float4 *rgb, uint2 *fine, unsigned int *coarse) {
    const int src = source4(blockIdx.x >> 2);
    const float4 a = rgb[src], b = rgb[src + 168];
    write_fine(fine, a, b);
    write_coarse(coarse, a, b);
}

// A sparse block also copies the four unpositioned child features and the
// parent's cached positional offset. No dense downsampling or host index read.
extern "C" __global__ void parents(const float4 *rgb, const int *indices, int count,
                                    const unsigned int *features, const float *positions,
                                    unsigned int *coarse, unsigned int *children, float *pos) {
    const int parent = indices[blockIdx.x >> 2];
    if (parent < 0 || parent >= count) {
        __assertfail("invalid selected parent index", "rapid_embed.py", 1, "parents", sizeof(char));
        return;
    }
    const int src = source4(parent);
    const int part = blockIdx.x & 3;
    const int i = part * 192 + threadIdx.x;
    children[blockIdx.x * 192 + threadIdx.x] = features[parent * 768 + i];
    if (threadIdx.x < 96)
        pos[blockIdx.x * 96 + threadIdx.x] = positions[(parent % 392) * 384 + part * 96 + threadIdx.x];
    write_coarse(coarse, rgb[src], rgb[src + 168]);
}
"""


class Weights(NamedTuple):
    patch: Projection
    agg: Projection
    zero: Projection
    fine_pos: Tensor
    coarse_pos: Tensor
    children: _CudaKernel
    dense: _CudaKernel
    parents: _CudaKernel


def _flatten(conv: torch.nn.Conv3d) -> Projection:
    if conv.bias is None or conv.kernel_size != conv.stride or conv.padding != (0, 0, 0):
        raise ValueError("Expected a non-overlapping, biased VideoMAE convolution")
    weight = conv.weight.permute(0, 2, 3, 4, 1).contiguous().view(384, 1536)
    return Projection(weight.bfloat16(), conv.bias.bfloat16())


@torch.no_grad()
def prepare(model: MixedVideoViT) -> Weights:
    """Compile CUDA kernels and prepack immutable inference weights on the model device."""
    if (model.training or model.dim != 384 or not model.pos.is_cuda
            or model.pos.device.index != torch.cuda.current_device()
            or model.pos.dtype != torch.float32 or model.patch.weight.shape != (384, 3, 2, 16, 16)
            or model.agg.weight.shape != (384, 384, 1, 2, 2)
            or any(p.requires_grad for p in model.parameters())):
        raise ValueError("Expected a frozen VideoMAE-S in eval mode on the current CUDA device")
    pos = model.pos.view(1, SLOTS, GRID_FINE, GRID_FINE, 384).permute(0, 4, 1, 2, 3)
    parent_pos = F.avg_pool3d(pos, (1, 2, 2)).permute(0, 2, 3, 4, 1).reshape(1, SLOTS, N_REGIONS, 384)
    zero = Projection(model.zero_mlp.weight.bfloat16(), model.zero_mlp.bias.bfloat16())
    return Weights(_flatten(model.patch), _flatten(model.agg), zero, to_regions(pos).contiguous(),
                   parent_pos.contiguous(), torch.cuda._compile_kernel(CUDA, "children"),
                   torch.cuda._compile_kernel(CUDA, "dense"), torch.cuda._compile_kernel(CUDA, "parents"))


def _batch(w: Weights, x: Tensor) -> int:
    if torch.is_grad_enabled():
        raise RuntimeError("Patch projection requires torch.no_grad()")
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != torch.bfloat16:
        raise ValueError("Patch projection requires BF16 CUDA autocast or explicit BF16 inference")
    b = len(x)
    if (not 1 <= b <= 891 or x.shape != (b, 16, 3, 224, 224) or x.dtype != torch.float32
            or x.device != w.fine_pos.device or x.device.index != torch.cuda.current_device()
            or not x.permute(0, 1, 3, 4, 2).is_contiguous() or x.data_ptr() % 16):
        raise ValueError("Expected aligned CUDA FP32 interleaved RGB [B,16,3,224,224], 1 <= B <= 891")
    return b


def _conv(rows: Tensor, layer: Projection) -> Tensor:
    # The convolution path adds its bias after rounding the projection to BF16.
    return F.linear(rows, layer.weight) + layer.bias


def _parents(w: Weights, patches: Tensor, children: Tensor) -> Tensor:
    apt = F.linear(_conv(children, w.agg), *w.zero)
    return _conv(patches, w.patch) + apt


def raw_fine(w: Weights, x: Tensor) -> Tensor:
    """Project only the child patches, yielding BF16 [B*1568,384] without positions."""
    b = _batch(w, x)
    patches = x.new_empty((b * N_FULL, 1536), dtype=torch.bfloat16)
    w.children(grid=(b * N_FULL, 1, 1), block=(192, 1, 1), args=[x, patches])
    return _conv(patches, w.patch)


def add_fine(w: Weights, raw: Tensor) -> Tensor:
    """Apply FP32 fine positions in canonical region and child order."""
    if (raw.dtype != torch.bfloat16 or raw.device != w.fine_pos.device or raw.ndim != 2
            or raw.shape[1] != 384 or len(raw) % N_FULL or not raw.is_contiguous()):
        raise ValueError("Expected unpositioned contiguous BF16 child embeddings [B*1568,384]")
    return raw.view(-1, SLOTS, N_REGIONS, 4, 384) + w.fine_pos


def fine(w: Weights, x: Tensor) -> Tensor:
    """Return FP32 positioned children for a fine-only inference path."""
    return add_fine(w, raw_fine(w, x))


def both(w: Weights, x: Tensor) -> tuple[Tensor, Tensor]:
    """Compute all parents and children from one pass over the RGB input."""
    b = _batch(w, x)
    kids = x.new_empty((b * N_FULL, 1536), dtype=torch.bfloat16)
    parents = kids.new_empty((b * N_COARSE, 1536))
    w.dense(grid=(b * N_FULL, 1, 1), block=(192, 1, 1), args=[x, kids, parents])
    raw = _conv(kids, w.patch)
    coarse = _parents(w, parents, raw.view(-1, 1536)).view(b, SLOTS, N_REGIONS, 384)
    return coarse + w.coarse_pos, add_fine(w, raw)


def selected(w: Weights, x: Tensor, raw: Tensor, indices: Tensor) -> Tensor:
    """Return only requested FP32 parent rows in the input index order, including duplicates.

    Flattened int32 indices refer to [B,8,49]. Use raw_fine from this batch, before
    adding the fine positions. Each index must be in range, checked on the device.
    """
    b = _batch(w, x)
    if (raw.dtype != torch.bfloat16 or raw.device != x.device or not raw.is_contiguous()
            or raw.shape != (b * N_FULL, 384)):
        raise ValueError("Expected the unpositioned BF16 child projections for this batch")
    if (indices.ndim != 1 or indices.device != x.device or indices.dtype != torch.int32
            or not indices.is_contiguous() or len(indices) > 891 * N_COARSE):
        raise ValueError("Expected contiguous CUDA int32 parent indices [N], N <= 349272")
    n = len(indices)
    pos = x.new_empty((n, 384))
    if not n:
        return pos
    patches = raw.new_empty((n, 1536))
    children = raw.new_empty((n, 1536))
    w.parents(grid=(n * 4, 1, 1), block=(192, 1, 1),
              args=[x, indices, b * N_COARSE, raw, w.coarse_pos, patches, children, pos])
    return _parents(w, patches, children) + pos
