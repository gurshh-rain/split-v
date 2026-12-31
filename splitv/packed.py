"""Inference-only, segmented attention for the pinned CUDA build. Padded inference stays in video_vit."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .video_vit import MixedVideoViT, run_lengths


class Packed(NamedTuple):
    tokens: Tensor
    offsets: Tensor
    longest: int
    ell: Tensor
    cover: Tensor


def pack(coarse: Tensor, fine: Tensor, valid: Tensor) -> Packed:
    """Preserve candidate order inside each clip, including partially dropped fine regions."""
    ell, cover = run_lengths(valid)
    lengths: Tensor = valid.flatten(1).sum(1, dtype=torch.int32)
    offsets: Tensor = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    candidates: Tensor = torch.cat((coarse.unsqueeze(3), fine), dim=3).flatten(0, 3)
    keep: Tensor = valid.flatten().nonzero().flatten()
    return Packed(candidates.index_select(0, keep), offsets, int(lengths.max()),
                  ell.flatten().index_select(0, keep), cover.flatten().index_select(0, keep))


def attend(q: Tensor, k: Tensor, v: Tensor, offsets: Tensor, longest: int) -> Tensor:
    """Same cumulative-length kernel used by PyTorch 2.14 nested SDPA's efficient backend."""
    if not q.is_cuda or offsets.dtype != torch.int32 or offsets.device != q.device:
        raise ValueError("Packed SDPA requires CUDA and colocated int32 offsets")
    if torch.is_grad_enabled():
        raise RuntimeError("Packed attention requires inference under torch.no_grad()")
    out: Tensor = torch.ops.aten._efficient_attention_forward(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), None, offsets, offsets, longest, longest,
        0.0, 0, False)[0]
    return out.squeeze(0)


def forward_packed(model: MixedVideoViT, batch: Packed) -> Tensor:
    """Every projection and MLP operates only on retained tokens. Pool segments independently."""
    if model.training:
        raise ValueError("Packed inference requires model.eval()")
    x: Tensor = batch.tokens + model.len_embed(batch.ell)
    n, d = x.shape
    for block in model.blocks:
        q, k, v = block.qkv(block.norm1(x)).view(n, 3, block.heads, d // block.heads).unbind(1)
        context: Tensor = attend(q, k, v, batch.offsets, batch.longest)
        x = x + block.proj(context.reshape(n, d))
        x = x + block.fc2(F.gelu(block.fc1(block.norm2(x))))
    weights: Tensor = batch.cover if model.pool == "coverage" else torch.ones_like(batch.cover)
    pooled: Tensor = torch.segment_reduce(x.float() * weights[:, None], "sum", offsets=batch.offsets, unsafe=True)
    scale: Tensor = torch.segment_reduce(weights, "sum", offsets=batch.offsets, unsafe=True)
    return model.head(model.fc_norm(pooled / scale[:, None]))
