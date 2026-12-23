"""Mixed-resolution, run-length video ViT on VideoMAE ViT-S (Phase 2+).

Clip: 16 frames x 224 x 224. VideoMAE tubelets are 2 x 16 x 16, so a clip has S = 8 slots x 196 fine
tokens = 1568 tokens. Each slot is also covered by 7 x 7 coarse regions of 2 x 32 x 32, and each region is
  COARSE  one token, with APT's embedding E(resize(P)) + ZeroMLP(Conv(children)) as in Phase 1
  SPLIT   its four 2 x 16 x 16 tubelets (the standard VideoMAE tokens), any of which may be dropped (RLT)
  DROP    no new token: the region's most recent token stands in for it (run-length, as in RLT)
A tokenization is a bool tensor `valid` (B, S, 49, 5) over every region's candidates [coarse, fine0..3]
(see video_tokens.py). Slot 0 must give every cell a token, because there is nothing earlier to stand in.

Every kept token carries
  run length l   the number of slots it stands for: its own, plus the following slots in which its cells
                 get no new token. Added as a learnable length embedding, RLT's phi_L, zero-initialised here.
  coverage w     the number of (slot, fine cell) pairs it stands for: l for a fine token, sum of its 4 cells'
                 runs for a coarse one. Every clip's coverages sum to 1568.
Pooling is the w-weighted mean (pool="coverage"), so any tokenization's pooled feature estimates the mean
over all 1568 cells. pool="mean" is RLT's plain mean over kept tokens.

With every region split and nothing dropped the model is exactly VideoMAE: `python -m splitv.video_vit`
checks it against Hugging Face's implementation, and checks padded mixed batches against single clips.

Note: the Hugging Face configs for the ViT-S checkpoints say 16 attention heads, but the weights were
trained with 6 (with 16 the K400 model calls HF's own "eating spaghetti" demo "making pizza" at 17%; with
6 it says "eating spaghetti" at 88%). This module uses 6 heads for any 384-dim model.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

FRAMES, TUBELET = 16, 2
SLOTS = FRAMES // TUBELET  # 8
GRID_FINE, GRID_COARSE = 14, 7
N_REGIONS, N_FINE_SLOT = GRID_COARSE**2, GRID_FINE**2  # 49, 196
N_FULL = SLOTS * N_FINE_SLOT  # 1568
N_COARSE = SLOTS * N_REGIONS  # 392
DEFAULT_HF = "MCG-NJU/videomae-small-finetuned-kinetics"


def sinusoid_table(n: int, d: int) -> torch.Tensor:
    """VideoMAE's fixed 1-D sinusoidal table over the flattened (slot, row, col) index. Returns (1, n, d)."""
    pos = torch.arange(n, dtype=torch.float64)[:, None]
    j = torch.arange(d)
    angle = pos / torch.pow(10000.0, 2 * torch.div(j, 2, rounding_mode="floor").double() / d)
    return torch.where(j % 2 == 0, torch.sin(angle), torch.cos(angle)).float().unsqueeze(0)


def to_regions(fine_map: torch.Tensor) -> torch.Tensor:
    """(B, D, S, 14, 14) -> (B, S, 49, 4, D); children of region (i, j) are fine (2i+a, 2j+b), ordered TL TR BL BR."""
    b, d, s = fine_map.shape[:3]
    x = fine_map.view(b, d, s, GRID_COARSE, 2, GRID_COARSE, 2)
    return x.permute(0, 2, 3, 5, 4, 6, 1).reshape(b, s, N_REGIONS, 4, d)


def run_lengths(valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run length l (long) and coverage w (float) for every candidate of `valid` (B, S, 49, 5).

    Only meaningful where valid is True. A cell gets a new token at slot s if the region's coarse token or
    that cell's fine token is kept; run[s] counts slots from s up to the next slot where the cell is new.
    """
    fresh = valid[..., :1] | valid[..., 1:]  # (B, S, 49, 4)
    run = torch.ones(fresh.shape, dtype=torch.long, device=valid.device)
    for s in range(fresh.shape[1] - 2, -1, -1):
        run[:, s] = 1 + torch.where(fresh[:, s + 1], 0, run[:, s + 1])
    ell = torch.cat([run.amax(-1, keepdim=True), run], -1)
    cover = torch.cat([run.sum(-1, keepdim=True), run], -1).float()
    return ell, cover


class Block(nn.Module):
    """A VideoMAE encoder layer with a key-padding mask. The key bias is fixed at zero, as in VideoMAE."""

    def __init__(self, dim: int, heads: int, hidden: int, eps: float):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x, mask=None):
        b, n, c = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        am = None if mask is None else mask[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=am)
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, c))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class MixedVideoViT(nn.Module):
    def __init__(self, num_classes=101, hf_name=DEFAULT_HF, pretrained=True, pool="coverage", heads=None):
        super().__init__()
        from transformers import VideoMAEConfig

        cfg = VideoMAEConfig.from_pretrained(hf_name)
        assert (cfg.num_frames, cfg.tubelet_size, cfg.patch_size, cfg.image_size) == (FRAMES, TUBELET, 16, 224)
        assert cfg.use_mean_pooling, "expects a mean-pooling VideoMAE classifier"
        assert pool in ("coverage", "mean")
        d = cfg.hidden_size
        self.dim, self.pool, self.hf_name = d, pool, hf_name
        self.heads = heads or (6 if d == 384 else cfg.num_attention_heads)  # the HF ViT-S configs wrongly say 16
        self.patch = nn.Conv3d(3, d, (TUBELET, 16, 16), stride=(TUBELET, 16, 16))
        self.register_buffer("pos", sinusoid_table(N_FULL, d), persistent=False)
        self.blocks = nn.ModuleList(
            Block(d, self.heads, cfg.intermediate_size, cfg.layer_norm_eps) for _ in range(cfg.num_hidden_layers))
        self.fc_norm = nn.LayerNorm(d, eps=1e-5)
        self.head = nn.Linear(d, num_classes)
        # new for mixed tokens: APT's aggregation branch and RLT's length embedding, both start at zero
        self.agg = nn.Conv3d(d, d, (1, 2, 2), stride=(1, 2, 2))
        self.zero_mlp = nn.Linear(d, d)
        self.len_embed = nn.Embedding(SLOTS + 1, d)  # index = run length 1..8
        for p in (self.zero_mlp.weight, self.zero_mlp.bias, self.len_embed.weight):
            nn.init.zeros_(p)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        self.grad_ckpt = False  # activation checkpointing per block in training (less memory, ~25% slower)
        if pretrained:
            self.load_hf(hf_name)

    @torch.no_grad()
    def load_hf(self, hf_name, ref=None):
        """Copy VideoMAE weights from a Hugging Face checkpoint (the classifier only if its size matches)."""
        if ref is None:
            from transformers import VideoMAEForVideoClassification
            from transformers.utils import logging

            logging.set_verbosity_error()
            logging.disable_progress_bar()
            ref = VideoMAEForVideoClassification.from_pretrained(hf_name)
        sd = ref.state_dict()
        p = "videomae."
        self.patch.weight.copy_(sd[p + "embeddings.patch_embeddings.projection.weight"])
        self.patch.bias.copy_(sd[p + "embeddings.patch_embeddings.projection.bias"])
        for i, blk in enumerate(self.blocks):
            L = f"{p}encoder.layer.{i}."
            a = L + "attention.attention."
            blk.qkv.weight.copy_(torch.cat([sd[a + "query.weight"], sd[a + "key.weight"], sd[a + "value.weight"]]))
            qb = sd.get(a + "query.bias", sd.get(a + "q_bias"))  # transformers 5 / 4 names
            vb = sd.get(a + "value.bias", sd.get(a + "v_bias"))
            blk.qkv.bias.copy_(torch.cat([qb, torch.zeros_like(qb), vb]))
            blk.proj.weight.copy_(sd[L + "attention.output.dense.weight"])
            blk.proj.bias.copy_(sd[L + "attention.output.dense.bias"])
            for mine, theirs in ((blk.norm1, "layernorm_before"), (blk.norm2, "layernorm_after")):
                mine.weight.copy_(sd[L + theirs + ".weight"])
                mine.bias.copy_(sd[L + theirs + ".bias"])
            blk.fc1.weight.copy_(sd[L + "intermediate.dense.weight"])
            blk.fc1.bias.copy_(sd[L + "intermediate.dense.bias"])
            blk.fc2.weight.copy_(sd[L + "output.dense.weight"])
            blk.fc2.bias.copy_(sd[L + "output.dense.bias"])
        self.fc_norm.weight.copy_(sd["fc_norm.weight"])
        self.fc_norm.bias.copy_(sd["fc_norm.bias"])
        if sd["classifier.weight"].shape == self.head.weight.shape:
            self.head.weight.copy_(sd["classifier.weight"])
            self.head.bias.copy_(sd["classifier.bias"])

    # ---- embeddings -------------------------------------------------------------------------
    def embed(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B, T, 3, 224, 224), ImageNet-normalised -> coarse (B, S, 49, D), fine (B, S, 49, 4, D), positions included."""
        x = x.transpose(1, 2)  # (B, 3, T, H, W), the layout Conv3d expects
        fine_map = self.patch(x)  # (B, D, S, 14, 14)
        coarse_map = self.patch(F.avg_pool3d(x, (1, 2, 2))) + self._zero_branch(fine_map)  # (B, D, S, 7, 7)
        b, d, s = fine_map.shape[:3]
        pos = self.pos.view(1, s, GRID_FINE, GRID_FINE, d).permute(0, 4, 1, 2, 3)
        fine = to_regions(fine_map + pos)
        coarse = (coarse_map + F.avg_pool3d(pos, (1, 2, 2))).permute(0, 2, 3, 4, 1).reshape(b, s, N_REGIONS, d)
        return coarse, fine

    def _zero_branch(self, fine_map):
        agg = self.agg(fine_map)  # (B, D, S, 7, 7)
        return self.zero_mlp(agg.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)

    # ---- sequence assembly ------------------------------------------------------------------
    @staticmethod
    def assemble(coarse, fine, valid):
        """Pack each clip's kept tokens to the front (spatio-temporal order kept).

        Returns tokens (B, L, D), mask (B, L), run length (B, L) and coverage (B, L, 0 on padding).
        L is the longest clip in the batch, so a batch with equal token counts has no padding.
        """
        b, s, r, d = coarse.shape
        cand = torch.cat([coarse.unsqueeze(3), fine], dim=3).reshape(b, s * r * 5, d)
        ell, cover = run_lengths(valid)
        v = valid.reshape(b, -1)
        lengths = v.sum(1)
        L = int(lengths.max())
        order = torch.argsort((~v).to(torch.int8), dim=1, stable=True)[:, :L]
        tokens = torch.gather(cand, 1, order.unsqueeze(-1).expand(b, L, d))
        mask = torch.arange(L, device=v.device).unsqueeze(0) < lengths.unsqueeze(1)
        ell = torch.gather(ell.reshape(b, -1), 1, order)
        cover = torch.gather(cover.reshape(b, -1), 1, order) * mask
        return tokens, mask, ell, cover

    # ---- transformer ------------------------------------------------------------------------
    def forward_tokens(self, tokens, mask, ell, cover):
        x = tokens + self.len_embed(ell)
        m = None if bool(mask.all()) else mask
        ckpt = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for blk in self.blocks:
            x = checkpoint(blk, x, m, use_reentrant=False) if ckpt else blk(x, m)
        w = (cover if self.pool == "coverage" else mask.float()).unsqueeze(-1)
        feat = (x.float() * w).sum(1) / w.sum(1)
        return self.head(self.fc_norm(feat))

    def forward(self, x, valid, embeddings=None):
        coarse, fine = self.embed(x) if embeddings is None else embeddings
        return self.forward_tokens(*self.assemble(coarse, fine, valid))

    def coarse_context(self, coarse, n_blocks: int):
        """Per-slot coarse pass for the policy: the first n_blocks blocks over each slot's 49 coarse tokens alone.

        Nothing crosses slots, so decisions built on it stay per-frame (Phase 3). coarse (B, S, 49, D) -> same.
        Costs n_blocks x 8 x (one layer at 49 tokens): 1.4 GFLOPs per block, 1.2% of a full forward.
        """
        if n_blocks == 0:
            return coarse
        b, s, r, d = coarse.shape
        x = coarse.reshape(b * s, r, d)
        for blk in self.blocks[:n_blocks]:
            x = blk(x)
        return x.view(b, s, r, d)

    def new_parameters(self):
        return [*self.agg.parameters(), *self.zero_mlp.parameters(), *self.len_embed.parameters(), *self.head.parameters()]


def gflops(n_tokens, dim=384, depth=12, hidden=1536, num_classes=101):
    """Analytic GFLOPs (2 x MACs) per clip for n kept tokens: both embeddings + transformer + head.

    Padding is not counted (ideal packing). Verified against torch's FlopCounterMode in video_vit's self-check.
    """
    n = torch.as_tensor(n_tokens, dtype=torch.float64)
    patch_in = 3 * TUBELET * 16 * 16
    embed = N_FULL * patch_in * dim + N_COARSE * (patch_in * dim + 4 * dim * dim + dim * dim)
    per_layer = n * (4 * dim * dim + 2 * dim * hidden) + 2 * n * n * dim
    return 2 * (embed + depth * per_layer + dim * num_classes) / 1e9


def _self_check(device):
    """Equivalence with Hugging Face VideoMAE, padding invariance, run lengths, and the FLOP formula."""
    from transformers import VideoMAEConfig, VideoMAEForVideoClassification
    from transformers.utils import logging

    from .video_tokens import from_actions, random_mixed, uniform

    logging.set_verbosity_error()
    torch.manual_seed(0)
    cfg = VideoMAEConfig.from_pretrained(DEFAULT_HF, num_attention_heads=6)
    ref = VideoMAEForVideoClassification.from_pretrained(DEFAULT_HF, config=cfg).eval()
    model = MixedVideoViT(num_classes=400, pretrained=False).eval()
    model.load_hf(DEFAULT_HF, ref)
    assert torch.allclose(model.pos, ref.videomae.embeddings.position_embeddings.float(), atol=1e-6)
    x = torch.randn(2, FRAMES, 3, 224, 224)
    with torch.no_grad():
        want = ref(pixel_values=x).logits
        got = model(x, uniform(2, fine=True))
    print(f"all-fine vs Hugging Face VideoMAE (6 heads): max |dlogit| = {(want - got).abs().max():.2e}")
    assert (want - got).abs().max() < 1e-4

    model.to(device)
    x = x.to(device)
    valid = torch.cat([random_mixed(1, 10, 20, device), random_mixed(1, 40, 5, device)])
    with torch.no_grad():
        emb = model.embed(x)
        batched = model(x, valid, emb)
        single = torch.cat([model(x[i:i + 1], valid[i:i + 1]) for i in range(2)])
    print(f"padded mixed batch vs single clips: max |dlogit| = {(batched - single).abs().max():.2e}")
    assert (batched - single).abs().max() < 1e-3

    ell, cover = run_lengths(valid)
    assert torch.allclose((cover * valid).sum((1, 2, 3)), torch.full((2,), float(N_FULL), device=device))
    keep = torch.ones(1, SLOTS, N_REGIONS, 4, dtype=torch.bool)
    keep[0, 1:4, 0, 0] = False  # cell 0 dropped in slots 1-3, so slot 0's token stands for 4 slots
    ell, cover = run_lengths(from_actions(torch.ones(1, SLOTS, N_REGIONS, dtype=torch.bool), fine_keep=keep))
    assert ell[0, 0, 0, 1] == 4 and ell[0, 4, 0, 1] == 1 and ell[0, 0, 0, 2] == 1 and cover[0, 0, 0, 1] == 4
    print("run lengths and coverage: ok")

    from torch.utils.flop_counter import FlopCounterMode

    for n_split in (0, 49):
        v = random_mixed(1, n_split, 0, "cpu")
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            MixedVideoViT(pretrained=False)(x[:1].cpu(), v)
        n = int(v.sum())
        print(f"{n} tokens: counted {fc.get_total_flops() / 1e9:.2f} GFLOPs, formula {float(gflops(n)):.2f}")


if __name__ == "__main__":
    import argparse

    from .common import pick_device

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    _self_check(pick_device(ap.parse_args().device))
