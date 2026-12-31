"""Split policy in the form used by SPLIT (NeurIPS 2026), optionally on coarse-pass features:

    p_i = sigmoid( h( [ z_parent ; CrossAttn(z_parent, {z_child_j}) ] ) )

with h a 2-layer MLP. `context_layers > 0` adds a light transformer over the 49 regions so each
decision can see the rest of the image (SPLIT's form is context_layers = 0).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .video_vit import MixedVideoViT


class SplitPolicy(nn.Module):
    def __init__(self, dim=384, hidden=192, heads=4, context_layers=0, separate_inputs=False):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden))
        # parent features from the coarse pass live in a different space from raw child embeddings
        self.inp_child = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden)) if separate_inputs else None
        self.cross = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.context = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(2 * hidden, heads, 4 * hidden, dropout=0.0, batch_first=True, norm_first=True),
            num_layers=context_layers,
            enable_nested_tensor=False,
        ) if context_layers > 0 else nn.Identity()
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, coarse: torch.Tensor, fine: torch.Tensor) -> torch.Tensor:
        """coarse (B, 49, D), fine (B, 49, 4, D) -> split logits (B, 49)."""
        b, r, _ = coarse.shape
        zp = self.inp(coarse)  # (B, 49, h)
        zc = (self.inp if self.inp_child is None else self.inp_child)(fine)  # (B, 49, 4, h)
        q = zp.reshape(b * r, 1, -1)
        kv = zc.reshape(b * r, 4, -1)
        ctx, _ = self.cross(q, kv, kv, need_weights=False)
        feat = torch.cat([zp, ctx.view(b, r, -1)], dim=-1)
        return self.head(self.context(feat)).squeeze(-1)


def video_policy_logits(policy: SplitPolicy, model: MixedVideoViT, emb: tuple[torch.Tensor, torch.Tensor],
                        feat_blocks: int) -> torch.Tensor:
    """Split logits (B, S, 49), each slot scored on its own (coarse pass + SplitPolicy per slot)."""
    coarse, fine = emb
    b, s, r, d = coarse.shape
    parent = model.coarse_context(coarse, feat_blocks)
    z = policy(parent.reshape(b * s, r, d).float(), fine.reshape(b * s, r, 4, d).float())
    return z.view(b, s, r)
