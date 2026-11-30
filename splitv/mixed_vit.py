"""Mixed-resolution ViT for a 2-level quadtree (32 px coarse regions -> 4 x 16 px fine patches).

Geometry at 224 px: 7 x 7 = 49 coarse regions, 14 x 14 = 196 fine patches.
A split mask m (B x 49, bool) gives N = 49 + 3 * m.sum() tokens per image.

Coarse embedding follows APT (Choudhury et al., ICLR 2026):
    E(P) = E(resize_16(P)) + ZeroMLP(Conv2x2({E(child_j)}))
so at initialisation a coarse token is exactly the pretrained patch embedding of the downsampled
region, and the zero-initialised branch learns to inject detail from the children.
Coarse positional embeddings are the 2 x 2 average of the children's (centre interpolation).
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID_FINE, GRID_COARSE = 14, 7
N_REGIONS, N_FINE = GRID_COARSE**2, GRID_FINE**2


def tokens_for_splits(k):
    return N_REGIONS + 3 * k


def _to_regions(fine_map: torch.Tensor) -> torch.Tensor:
    """(B, D, 14, 14) -> (B, 49, 4, D), children of region (i, j) are fine (2i+a, 2j+b)."""
    b, d = fine_map.shape[:2]
    x = fine_map.view(b, d, GRID_COARSE, 2, GRID_COARSE, 2)
    return x.permute(0, 2, 4, 3, 5, 1).reshape(b, N_REGIONS, 4, d)


class MixedViT(nn.Module):
    def __init__(self, model_name="deit_small_patch16_224", num_classes=10, pretrained=True):
        super().__init__()
        self.vit = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
        assert self.vit.patch_embed.patch_size == (16, 16), "expects 16 px patches"
        assert getattr(self.vit, "num_prefix_tokens", 1) == 1, "expects a single CLS prefix token"
        d = self.vit.embed_dim
        self.dim = d
        self.agg = nn.Conv2d(d, d, kernel_size=2, stride=2)
        self.zero_mlp = nn.Linear(d, d)
        nn.init.zeros_(self.zero_mlp.weight)
        nn.init.zeros_(self.zero_mlp.bias)

    # ---- embeddings -------------------------------------------------------------------------
    def embed(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns coarse (B, 49, D) and fine (B, 49, 4, D) token embeddings, positions included."""
        proj = self.vit.patch_embed.proj
        fine_map = proj(x)  # (B, D, 14, 14)
        coarse_map = proj(F.avg_pool2d(x, 2)) + self._zero_branch(fine_map)  # (B, D, 7, 7)

        pos = self.vit.pos_embed[:, 1:].reshape(1, GRID_FINE, GRID_FINE, self.dim).permute(0, 3, 1, 2)
        fine = _to_regions(fine_map + pos)
        coarse = (coarse_map + F.avg_pool2d(pos, 2)).flatten(2).transpose(1, 2)
        return coarse, fine

    def _zero_branch(self, fine_map):
        agg = self.agg(fine_map)  # (B, D, 7, 7)
        return self.zero_mlp(agg.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    # ---- sequence assembly ------------------------------------------------------------------
    @staticmethod
    def assemble(coarse, fine, split):
        """Pack the kept tokens of each image to the front; returns tokens (B, L, D) and a validity mask (B, L).

        L is the longest sequence in the batch, so a batch with a constant number of splits has no padding.
        """
        b, r, d = coarse.shape
        cand = torch.cat([coarse.unsqueeze(2), fine], dim=2).reshape(b, r * 5, d)
        valid = torch.cat([~split.unsqueeze(2), split.unsqueeze(2).expand(b, r, 4)], dim=2).reshape(b, r * 5)
        lengths = valid.sum(1)
        L = int(lengths.max())
        # stable sort puts valid tokens first while keeping their spatial order
        order = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)[:, :L]
        tokens = torch.gather(cand, 1, order.unsqueeze(-1).expand(b, L, d))
        mask = torch.arange(L, device=coarse.device).unsqueeze(0) < lengths.unsqueeze(1)
        return tokens, mask

    # ---- transformer ------------------------------------------------------------------------
    @staticmethod
    def _attn(attn, x, mask):
        b, n, c = x.shape
        h = attn.num_heads
        qkv = attn.qkv(x).reshape(b, n, 3, h, c // h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = attn.q_norm(q), attn.k_norm(k)
        am = None if mask is None else mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=am)
        out = out.transpose(1, 2).reshape(b, n, c)
        out = getattr(attn, "norm", nn.Identity())(out)
        return attn.proj_drop(attn.proj(out))

    def forward_tokens(self, tokens, mask):
        b = tokens.shape[0]
        cls = (self.vit.cls_token + self.vit.pos_embed[:, :1]).expand(b, -1, -1)
        x = torch.cat([cls, tokens], dim=1)
        m = None
        if mask is not None and not bool(mask.all()):
            m = torch.cat([torch.ones(b, 1, dtype=torch.bool, device=mask.device), mask], dim=1)
        x = self.vit.pos_drop(x)
        for blk in self.vit.blocks:
            x = x + blk.drop_path1(blk.ls1(self._attn(blk.attn, blk.norm1(x), m)))
            x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))
        x = self.vit.norm(x)
        return self.vit.forward_head(x)  # DeiT pools the CLS token, so padding never reaches the head

    def coarse_context(self, coarse, n_blocks: int):
        """The 'cheap coarse pass': run the first n_blocks ViT blocks over the 49 coarse tokens (+ CLS) only.

        Costs about n_blocks/12 * 50/197 of a full forward, and gives the policy features that know what is
        in each region (a dog's face vs. a fence), not just how busy its pixels are.
        """
        if n_blocks == 0:
            return coarse
        cls = (self.vit.cls_token + self.vit.pos_embed[:, :1]).expand(coarse.shape[0], -1, -1)
        x = torch.cat([cls, coarse], dim=1)
        for blk in self.vit.blocks[:n_blocks]:
            x = blk(x)
        return x[:, 1:]

    def frozen_prefix(self, n_blocks: int):
        """Parameters the policy's inputs depend on: embeddings + the first n_blocks blocks."""
        mods = [self.vit.patch_embed, self.agg, self.zero_mlp, *self.vit.blocks[:n_blocks]]
        return [p for m in mods for p in m.parameters()] + [self.vit.pos_embed, self.vit.cls_token]

    def forward(self, x, split, embeddings=None):
        coarse, fine = self.embed(x) if embeddings is None else embeddings
        tokens, mask = self.assemble(coarse, fine, split)
        return self.forward_tokens(tokens, mask)

    def new_parameters(self):
        return list(self.agg.parameters()) + list(self.zero_mlp.parameters()) + list(self.vit.get_classifier().parameters())
