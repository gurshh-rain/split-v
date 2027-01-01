"""Training-only transformer microbenchmark for a fused residual add, normalization and BF16 cast."""

from __future__ import annotations

import json
import random
from statistics import median

import torch
from torch import Tensor
from torch.cuda._utils import _CudaKernel
from torch.nn import functional as F

from splitv.common import autocast, seed_all
from splitv.cuda_benchmark import stamp
from splitv.packed import Packed, attend, forward_packed
from splitv.rapid_embed import CUDA
from splitv.video_data import Normalizer
from splitv.video_vit import MixedVideoViT

from .flux_profile import BASE
from .lean_data import batches, spec, training
from .parallel import DEVICE
from .rapid_fit import RESERVE, count
from .rapid_infer import build, methods

NORM = CUDA[:CUDA.index("__device__ __forceinline__ uint2 bf4")] + r"""
__device__ float sumwarp(float v) {
    #pragma unroll
    for (int k=16; k; k/=2) v += __shfl_xor_sync(0xffffffffu,v,k);
    return v;
}

extern "C" __global__ void residual384(const float4 *prev, const ushort4 *update, const float4 *scale,
                                      const float4 *bias, float4 *out, uint2 *encoded, double epsilon, int rows) {
    int lane = threadIdx.x%32, row = blockIdx.x*4 + threadIdx.x/32;
    if (row >= rows) return;
    float v[12], a=0.f, var=0.f;
    #pragma unroll
    for (int j=0;j<3;++j) {
        int key = 96*row+32*j+lane;
        ushort4 u = update[key];
        float4 p = prev[key];
        float4 z = make_float4(p.x+__uint_as_float((unsigned)u.x<<16),
                               p.y+__uint_as_float((unsigned)u.y<<16),
                               p.z+__uint_as_float((unsigned)u.z<<16),
                               p.w+__uint_as_float((unsigned)u.w<<16));
        out[key] = z;
        v[4*j] = z.x; v[4*j+1] = z.y; v[4*j+2] = z.z; v[4*j+3] = z.w;
        a += (z.x+z.y)+(z.z+z.w);
    }
    a = sumwarp(a)/384.f;
    #pragma unroll
    for (int j=0;j<12;++j) {
        v[j]-=a;
        var += v[j]*v[j];
    }
    float inv = rsqrtf(sumwarp(var)/384.f+(float)epsilon);
    #pragma unroll
    for (int j=0;j<3;++j) {
        int col = 32*j+lane;
        float4 w=scale[col], b=bias[col];
        float x=v[4*j]*inv*w.x+b.x, y=v[4*j+1]*inv*w.y+b.y;
        float z=v[4*j+2]*inv*w.z+b.z, t=v[4*j+3]*inv*w.w+b.w;
        encoded[96*row+col] = make_uint2(bf2(x,y),bf2(z,t));
    }
}
"""


def residual(kernel: _CudaKernel, x: Tensor, y: Tensor, norm: torch.nn.LayerNorm) -> tuple[Tensor,Tensor]:
    if (x.dtype!=torch.float32 or y.dtype!=torch.bfloat16 or norm.weight.dtype!=torch.float32
            or x.shape!=y.shape or x.shape!=(len(x),384) or not x.is_contiguous() or not y.is_contiguous()):
        raise ValueError(f"Expected matching contiguous FP32 + BF16 residuals at width 384, got {x.shape} {y.dtype}")
    out,z = torch.empty_like(x),torch.empty_like(y)
    kernel(grid=((len(x)+3)//4,1,1),block=(128,1,1),
           args=[x,y,norm.weight,norm.bias,out,z,norm.eps,len(x)])
    return out,z


def fused(kernel: _CudaKernel, model: MixedVideoViT, batch: Packed) -> Tensor:
    x = batch.tokens+model.len_embed(batch.ell)
    n,d = x.shape
    z = model.blocks[0].norm1(x)
    for i,block in enumerate(model.blocks):
        q,k,v = block.qkv(z).view(n,3,block.heads,d//block.heads).unbind(1)
        a = attend(q,k,v,batch.offsets,batch.longest)
        x,z = residual(kernel,x,block.proj(a.reshape(n,d)),block.norm2)
        y = block.fc2(F.gelu(block.fc1(z)))
        if i+1<len(model.blocks):
            x,z = residual(kernel,x,y,model.blocks[i+1].norm1)
        else:
            x = x+y
    w = batch.cover if model.pool=="coverage" else torch.ones_like(batch.cover)
    out = torch.segment_reduce(x.float()*w[:,None],"sum",offsets=batch.offsets,unsafe=True)
    scale = torch.segment_reduce(w,"sum",offsets=batch.offsets,unsafe=True)
    return model.head(model.fc_norm(out/scale[:,None]))


@torch.no_grad()
def main() -> None:
    seed_all(0)
    s = spec("ssv2",0)
    e = build(s)
    kernel = torch.cuda._compile_kernel(NORM,"residual384")
    frames,_,ids = next(batches(s,training(s,count(s)+RESERVE)[-64:],64,0))
    norm = Normalizer(DEVICE)
    rows = []
    rng = random.Random(504)
    with autocast(DEVICE,True):
        for b in (64,32,8,1):
            x = norm(frames[:b])[0]
            for m in methods(e,b):
                if m.name not in ("quota","rapid_rlt"):
                    continue
                emb = m.embed(x)
                batch = m.pack(emb,m.select(x,emb))
                results: dict[str,Tensor] = {}
                samples: dict[str,list[float]] = {"eager":[],"fused":[]}
                for rep in range(6):
                    for name in rng.sample(list(samples),2):
                        t = stamp()
                        y = forward_packed(e.cached,batch) if name=="eager" else fused(kernel,e.cached,batch)
                        seconds = stamp()-t
                        if not torch.isfinite(y).all():
                            raise ValueError(f"Nonfinite logits in {name}, {b}, {m.index}")
                        results[name] = y
                        if rep>=2:
                            samples[name].append(1000*seconds/b)
                a,c = results["eager"],results["fused"]
                row = {"b":b,"index":m.index,"method":m.name,"ms":samples,
                       "saved":100*(1-median(samples["fused"])/median(samples["eager"])),
                       "changed":int((a.argmax(1)!=c.argmax(1)).sum()),"max_error":float((a.float()-c).abs().max())}
                rows.append(row)
                print(json.dumps(row),flush=True)
    with (BASE/"transform.json").open("x",encoding="utf8") as f:
        json.dump({"training_ids":ids,"rows":rows},f,allow_nan=False)
    print(json.dumps({"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"settings":len(rows)}))


if __name__=="__main__":
    main()
