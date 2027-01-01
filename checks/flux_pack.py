"""Mixed per-clip token quotas with one CUDA launch for ranking and packing metadata."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor
from torch.cuda._utils import _CudaKernel

from splitv import rapid_embed as emb
from splitv import rapid_pack as packing
from splitv import rapid_policy as policy
from splitv.packed import Packed, pack
from splitv.video_vit import N_COARSE, N_FULL, N_REGIONS, SLOTS

from .rapid_gate import same_batch
from .rapid_probe import quota_reference


class Ops(NamedTuple):
    route: _CudaKernel
    gather: _CudaKernel
    decisions: policy.Decisions
    packing: packing.Ops


class Plan(NamedTuple):
    valid: Tensor
    desc: Tensor
    sizes: Tensor
    indices: Tensor
    rank: Tensor
    offsets: Tensor


# Reuse the exact score ordering and stable tie rule of the fixed-quota selector.
# One block has 13 full warps. Its final 24 lanes only participate in scans.
ROUTE = policy.DECIDE + r"""
__device__ __forceinline__ int inclusive(int n) {
    #pragma unroll
    for (int step=1; step<32; step*=2) {
        int prev = __shfl_up_sync(0xffffffffu, n, step);
        if ((threadIdx.x & 31) >= step) n += prev;
    }
    return n;
}

extern "C" __global__ void route392(const float *logits, const int *choices, double price,
                                    unsigned char *valid, int *desc, int *sizes,
                                    int *indices, int *rank, int *offsets) {
    __shared__ float values[392];
    __shared__ int fresh[392], partial[13], start, base;
    const int i = threadIdx.x, clip = blockIdx.x, row = 392*clip+i;
    const int warp = i/32, lane = i%32;
    const int active = choices[2*clip], split = choices[2*clip+1];
    if (active < 49 || active > 392 || split < 0 || split > active) {
        __assertfail("invalid active/split quota", "flux_pack.py", 1, "route392", sizeof(char));
        return;
    }

    // The quotas give both prefixes before any decision has been materialized.
    if (!warp) {
        int tokens = 0, parents = 0;
        for (int j=lane; j<clip; j+=32) {
            int a = choices[2*j], s = choices[2*j+1];
            tokens += a+3*s;
            parents += a-s;
        }
        #pragma unroll
        for (int step=16; step; step/=2) {
            tokens += __shfl_xor_sync(0xffffffffu,tokens,step);
            parents += __shfl_xor_sync(0xffffffffu,parents,step);
        }
        if (!lane) {
            start = tokens;
            base = parents;
            sizes[clip] = active+3*split;
            offsets[clip] = tokens;
            if (clip+1 == gridDim.x) offsets[clip+1] = tokens+active+3*split;
        }
    }

    float priority = 0.f, gain = 0.f;
    if (i < 392) {
        const float *v = logits+3*row;
        const float mu = (float)price;
        priority = i < 49 ? 1.e20f : fmaxf(v[1]-mu, v[2]-4.f*mu) - v[0];
        gain = v[2]-v[1];
        values[i] = priority;
    }
    __syncthreads();
    bool use = i < 392 && rank392(values,i,priority) < active;
    float benefit = use ? gain : -1.e20f;
    __syncthreads();
    if (i < 392) values[i] = benefit;
    __syncthreads();
    bool fine = use && rank392(values,i,benefit) < split;
    if (i < 392) {
        write_mask(valid+5*row,use,fine);
        fresh[i] = use;
    }

    // Per clip at most 392 parents and 1568 tokens. Scan both without carries.
    const int delta = !use ? 0 : fine ? 4 : (1<<16)+1;
    const int scan = inclusive(delta);
    if (lane == 31) partial[warp] = scan;
    __syncthreads();
    if (!warp) {
        int sum = inclusive(i < 13 ? partial[i] : 0);
        if (i < 13) partial[i] = sum;
    }
    __syncthreads();
    if (partial[12] != ((active-split)<<16) + active+3*split ||
        start < 0 || start+active+3*split > gridDim.x*1568 ||
        base < 0 || base+active-split > gridDim.x*392) {
        __assertfail("inconsistent quota layout", "flux_pack.py", 1, "route392", sizeof(char));
        return;
    }
    if (!use) return;
    int before = (warp ? partial[warp-1] : 0) + scan - delta;
    int pos = start + (before & 65535);

    // The quota policy always updates all four cells together. Their run ends
    // at the next active region regardless of its selected resolution.
    int run = 1;
    for (int next=i+49; next<392 && !fresh[next]; next+=49) ++run;
    if (fine) {
        #pragma unroll
        for (int k=0; k<4; ++k) desc[pos+k] = ((row*4+k)<<10) | (run<<6) | run;
    } else {
        int index = base + (before>>16);
        indices[index] = row;
        rank[row] = index;
        desc[pos] = (1<<30) | (index<<10) | (run<<6) | (run*4);
    }
}
"""

# The source row in each descriptor already includes its batch prefix. Use
# exactly one warp per emitted token, with no extra work for short clips.
GATHER = r"""
extern "C" __global__ void gather384(const int *desc, const int *offsets, const float4 *parent,
                                     const ushort4 *raw, const float4 *pos, float4 *out,
                                     long long *ell, float *cover, int b, int n, int p, int longest) {
    const int t = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x%32;
    if (t >= n) return;
    if (offsets[b] != n || (t < b && offsets[t+1]-offsets[t] > longest)) {
        __assertfail("wrong token capacity", "flux_pack.py", 1, "gather384", sizeof(char));
        return;
    }
    const int meta = desc[t], source = (meta & ((1<<30)-1)) >> 10;
    const bool coarse = (meta & (1<<30)) != 0;
    if (coarse && source >= p) {
        __assertfail("wrong parent capacity", "flux_pack.py", 1, "gather384", sizeof(char));
        return;
    }
    if (!lane) {
        ell[t] = (meta>>6)&15;
        cover[t] = float(meta & 63);
    }
    #pragma unroll
    for (int j=lane; j<96; j+=32) {
        float4 v;
        if (coarse) {
            v = parent[96*source+j];
        } else {
            ushort4 d = raw[96*source+j];
            float4 a = pos[96*(source%1568)+j];
            v = make_float4(__uint_as_float((unsigned)d.x<<16)+a.x,
                            __uint_as_float((unsigned)d.y<<16)+a.y,
                            __uint_as_float((unsigned)d.z<<16)+a.z,
                            __uint_as_float((unsigned)d.w<<16)+a.w);
        }
        out[96*t+j] = v;
    }
}
"""


def compile_ops() -> Ops:
    """Compile kernels and preflight references once, outside measurement and graph capture."""
    return Ops(torch.cuda._compile_kernel(ROUTE, "route392"), torch.cuda._compile_kernel(GATHER, "gather384"),
               policy.compile_decisions(), packing.compile_ops())


def route(ops: Ops, logits: Tensor, choices: Tensor, price: float) -> Plan:
    """Select each clip independently. Only the occupied descriptor and parent prefixes are live."""
    b = len(logits)
    if torch.is_grad_enabled():
        raise RuntimeError("Quota packing is inference-only and requires torch.no_grad()")
    if (not 1 <= b <= 64 or not logits.is_cuda or logits.device.index != torch.cuda.current_device()
            or logits.shape != (b, SLOTS, N_REGIONS, 3) or logits.dtype != torch.float32
            or not logits.is_contiguous() or not math.isfinite(price)):
        raise ValueError(f"Expected CUDA FP32 scores [1..64,8,49,3] and finite price, got {logits.shape}, {price}")
    if (choices.device != logits.device or choices.shape != (b, 2) or choices.dtype != torch.int32
            or not choices.is_contiguous()):
        raise ValueError(f"Expected contiguous CUDA int32 quota pairs [{b},2], got {choices.shape}, {choices.dtype}")
    valid = logits.new_empty((b, SLOTS, N_REGIONS, 5), dtype=torch.bool)
    lengths = (b*N_FULL, b, b*N_COARSE, b*N_COARSE, b+1)
    desc, sizes, indices, rank, offsets = choices.new_empty(sum(lengths)).split(lengths)
    ops.route(grid=(b, 1, 1), block=(416, 1, 1),
              args=[logits, choices, float(price), valid, desc, sizes, indices, rank, offsets])
    return Plan(valid, desc, sizes, indices, rank, offsets)


def emit(ops: Ops, w: emb.Weights, x: Tensor, raw: Tensor, plan: Plan,
         total: int, parents: int, longest: int) -> Packed:
    """Use exact host-known allocation sizes without reading device scalars or padding."""
    b = len(plan.valid)
    if (len(x) != b or x.device != plan.valid.device or not N_REGIONS <= longest <= N_FULL
            or not max(longest, b*N_REGIONS) <= total <= b*longest
            or not 0 <= parents <= min(total, b*N_COARSE) or (total-parents)%4):
        raise ValueError(f"Inconsistent dimensions for {b} clips, {total} tokens, {parents} parents, max {longest}")
    packing._check_raw(w, raw, plan.valid)
    parent = emb.selected(w, x, raw, plan.indices[:parents])
    result = Packed(x.new_empty((total, 384)), plan.offsets, longest,
                    plan.sizes.new_empty(total, dtype=torch.long), x.new_empty(total))
    ops.gather(grid=((total+3)//4, 1, 1), block=(128, 1, 1),
               args=[plan.desc, plan.offsets, parent, raw, w.fine_pos, result.tokens, result.ell,
                     result.cover, b, total, parents, longest])
    return result


def check(ops: Ops, w: emb.Weights, x: Tensor, raw: Tensor, logits: Tensor, choices: Tensor, price: float) -> Packed:
    """Synchronizing preflight against stable sorts, per-clip CUDA selection and two packing implementations."""
    quotas = [policy.Quota(*pair) for pair in choices.tolist()]
    masks = torch.cat([policy.decide(ops.decisions, logits[i:i+1], price, q) for i,q in enumerate(quotas)])
    reference = torch.cat([quota_reference(logits[i:i+1], price, q) for i,q in enumerate(quotas)])
    plan = route(ops, logits, choices, price)
    if not torch.equal(masks, reference) or not torch.equal(plan.valid, reference):
        raise ValueError("Mixed quota decisions differ from stable ranking or prior CUDA selection")
    sizes = [q.tokens for q in quotas]
    where = torch.where(reference[..., 0].flatten())[0]
    n = len(where)
    if (plan.sizes.tolist() != sizes or not torch.equal(plan.indices[:n], where.int())
            or not torch.equal(plan.rank[where], torch.arange(n, device=x.device, dtype=torch.int32))):
        raise ValueError("Mixed quota counts, compact parent ordering or ranks changed")
    actual = emit(ops, w, x, raw, plan, sum(sizes), n, max(sizes))
    same_batch(actual, packing.sparse(ops.packing, w, None, (x,raw), reference), "mixed CUDA packing")
    selected = emb.selected(w, x, raw, where.int())
    parents = x.new_zeros(len(x)*N_COARSE, 384).index_copy(0, where, selected)
    basic = pack(parents.view(len(x), SLOTS, N_REGIONS, 384), emb.add_fine(w, raw), reference)
    same_batch(actual, basic, "mixed PyTorch packing")
    return actual
