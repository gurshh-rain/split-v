"""SPLIT-V policy: per region and per slot, REUSE / COARSE / SPLIT, with memory over the slots (Phase 4).

Actions for (slot s, region r):
    REUSE   no new token; the region's previous token(s) stand for slot s too (their run length and coverage grow,
            as in RLT). Not allowed in slot 0. In VideoMAE every token attends to every other, so re-attending to a
            cached copy would save nothing: REUSE is the proposal's "true run-length" variant.
    COARSE  one 32 px token
    SPLIT   four 16 px tokens

The policy walks the 8 slots in order, so each decision can depend on what it did before (the MDP of proposal 3.2).
Per slot s it builds, for every region,
    static   coarse-pass features (the first L frozen blocks over the slot's 49 coarse tokens, as Phase 3),
             their change since slot s-1, SPLIT's cosine dissimilarity (parent vs children embeddings), RLT's four
             pixel-change scores (log), and the slot index
    dynamic  the previous action, the kind of token currently held (coarse / split), its age in slots, and how
             much the coarse-pass features changed since the slot that token came from
then mixes regions with one transformer layer, updates a per-region GRU state, and reads 3 logits.

Phase 6 ablations (constructor flags, stored in the checkpoint's args):
    reuse=False    REUSE masked in every slot: the policy only chooses COARSE or SPLIT (H3)
    memory=False   no GRU state carried across slots and no inputs about earlier decisions (previous action, held
                   token, its age, change since it was made): each slot is decided from its own coarse-pass features
                   and their change since the previous slot only (sub-question 3)
    rho_set=[...]  budget-conditioned (H4): the target fraction rho enters as an input embedding; trained with rho
                   drawn per clip from the set, one Lagrange multiplier per value. At deployment rho = the target
                   budget, clamped to the trained range (set_budget), and mu is calibrated as usual.

Deployment: a = argmax_a [ log pi(a) - mu * tokens(a) ], tokens = (0, 1, 4). mu = 0 is the policy's mode; mu is
calibrated on training clips to hit a target token budget (eval_video --splitv), because PPO only controls the
expected budget of *sampled* masks (Phase 3 showed the mode can be far from it).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heuristics import cosine_dissimilarity
from .video_tokens import from_actions, rlt_diff
from .video_vit import N_REGIONS, SLOTS

REUSE, COARSE, SPLIT = 0, 1, 2
TOKENS = (0.0, 1.0, 4.0)
MAX_AGE = 7


def actions_to_valid(actions):
    """(B, S, 49) actions -> valid (B, S, 49, 5) for MixedVideoViT."""
    return from_actions(actions == SPLIT, drop=actions == REUSE)


@torch.no_grad()
def policy_inputs(model, emb, x, feat_blocks):
    """Static inputs, computed once per clip without gradients: dict of float32 tensors."""
    coarse, fine = emb
    b, s, r, d = coarse.shape
    parent = model.coarse_context(coarse, feat_blocks).float()
    cos = cosine_dissimilarity(coarse.reshape(b * s, r, d).float(), fine.reshape(b * s, r, 4, d).float()).view(b, s, r)
    diff = rlt_diff(x)
    diff = torch.log(diff.clamp(max=1e3) + 1e-3).masked_fill(torch.isinf(diff), 0.0)  # slot 0 carries no diff
    return {"parent": parent, "cos": cos, "diff": diff}


def expand_inputs(inp, k):
    return {n: t.repeat_interleave(k, 0) for n, t in inp.items()}


class SplitVPolicy(nn.Module):
    def __init__(self, dim=384, d=128, heads=4, reuse=True, memory=True, rho_set=None):
        super().__init__()
        self.d, self.reuse, self.memory = d, reuse, memory
        self.rho_set = sorted(rho_set) if rho_set else None
        if self.rho_set:
            self.in_rho = nn.Linear(1, d)
            self.deploy_rho = self.rho_set[len(self.rho_set) // 2]
        self.in_parent = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d))
        self.in_delta = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d))
        self.in_stale = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d))
        self.in_scalar = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.slot_emb = nn.Embedding(SLOTS, d)
        self.prev_emb = nn.Embedding(4, d)   # none (slot 0), REUSE, COARSE, SPLIT
        self.held_emb = nn.Embedding(3, d)   # none, coarse token, split tokens
        self.age_emb = nn.Embedding(MAX_AGE + 1, d)
        self.spatial = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.gru = nn.GRUCell(d, d)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        if not memory:
            forbidden = (torch.arange(SLOTS) == 0) | (not reuse)
            mask = forbidden.view(1, SLOTS, 1, 1) & (torch.arange(3) == REUSE)
            self.register_buffer("_reuse_mask", mask, persistent=False)
            self.register_buffer("_action_cost", torch.tensor(TOKENS), persistent=False)

    def forward(self, inp, actions=None, mode="mode", mu=0.0, eps=0.0, generator=None):
        """Walk the slots. inp: policy_inputs (B, ...). One of
            actions given     teacher forcing (warm-start / PPO update): logits for these actions
            mode="sample"     sample from (1 - eps) * pi + eps * uniform over the allowed actions
            mode="mode"       argmax_a log pi(a) - mu * tokens(a)   (mu: float or (B,) tensor)
        Returns logits (B, S, 49, 3) with REUSE masked in slot 0, and actions (B, S, 49) long.
        """
        with torch.autocast(inp["parent"].device.type, enabled=False):
            return self._walk(inp, actions, mode, mu, eps, generator)

    def _static_features(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
        parent, cos, diff = inp["parent"], inp["cos"], inp["diff"]
        b, s, r, _ = parent.shape
        dev = parent.device
        prev_parent = torch.cat([parent[:, :1], parent[:, :-1]], 1)
        static = (self.in_parent(parent) + self.in_delta(parent - prev_parent)
                  + self.in_scalar(torch.cat([cos.unsqueeze(-1), diff], -1))
                  + self.slot_emb.weight.view(1, s, 1, -1))
        if self.rho_set:
            rho = inp.get("rho")
            if rho is None:
                rho = torch.full((b,), float(self.deploy_rho), device=dev)
            static = static + self.in_rho(rho.view(b, 1, 1, 1).float())
        return static

    @torch.no_grad()
    def parallel_mode(self, inp: dict[str, torch.Tensor], mu: float | torch.Tensor
                      ) -> tuple[torch.Tensor, torch.Tensor]:
        """Greedy inference for a trained memoryless policy, with one attention sequence per clip and slot."""
        if self.memory or self.training:
            raise ValueError("parallel_mode requires an eval-mode checkpoint trained with --no-memory")
        with torch.autocast(inp["parent"].device.type, enabled=False):
            static = self._static_features(inp)
            b, s, r, d = static.shape
            spatial = self.spatial(static.reshape(b * s, r, d))
            # The trained GRU is still a nonlinear transform even with no state carried between slots.
            hidden = self.gru(spatial.reshape(b * s * r, d), static.new_zeros(b * s * r, d))
            logits = self.head(hidden).view(b, s, r, 3).masked_fill(self._reuse_mask, float("-inf"))
            price = mu.reshape(b, 1, 1, 1) if isinstance(mu, torch.Tensor) else mu
            actions = (F.log_softmax(logits, -1) - price * self._action_cost).argmax(-1)
            return logits, actions

    def _walk(self, inp, actions, mode, mu, eps, generator):
        parent = inp["parent"]
        b, s, r, _ = parent.shape
        dev = parent.device
        static = self._static_features(inp)
        cost = torch.tensor(TOKENS, device=dev)
        if not torch.is_tensor(mu):
            mu = torch.full((b,), float(mu), device=dev)
        mu = mu.view(b, 1, 1)

        h = torch.zeros(b * r, self.d, device=dev)
        prev = torch.zeros(b, r, dtype=torch.long, device=dev)   # 0 = none
        held = torch.zeros(b, r, dtype=torch.long, device=dev)   # 0 = none, 1 coarse, 2 split
        age = torch.zeros(b, r, dtype=torch.long, device=dev)
        src = parent[:, 0]                                       # coarse-pass features of the held token's slot
        all_logits, all_actions = [], []
        for t in range(s):
            x = static[:, t]
            if self.memory:
                x = (x + self.prev_emb(prev) + self.held_emb(held) + self.age_emb(age.clamp(max=MAX_AGE))
                     + self.in_stale(parent[:, t] - src))
            x = self.spatial(x)
            h = self.gru(x.reshape(b * r, -1), h if self.memory else torch.zeros_like(h))
            logits = self.head(h).view(b, r, 3)
            if t == 0 or not self.reuse:
                logits = logits.masked_fill(torch.arange(3, device=dev) == REUSE, float("-inf"))
            if actions is not None:
                a = actions[:, t]
            elif mode == "sample":
                p = F.softmax(logits, -1)
                allowed = torch.isfinite(logits).float()
                p = (1 - eps) * p + eps * allowed / allowed.sum(-1, keepdim=True)
                a = torch.multinomial(p.view(b * r, 3), 1, generator=generator).view(b, r)
            else:
                a = (F.log_softmax(logits, -1) - mu * cost).argmax(-1)
            all_logits.append(logits)
            all_actions.append(a)
            fresh = a != REUSE
            prev = a + 1
            held = torch.where(fresh, torch.where(a == SPLIT, 2, 1), held)
            age = torch.where(fresh, 1, age + 1)
            src = torch.where(fresh.unsqueeze(-1), parent[:, t], src)
        return torch.stack(all_logits, 1), torch.stack(all_actions, 1)


def behaviour_logprob(logits, actions, eps):
    """log q(a) for q = (1 - eps) * softmax(logits) + eps * uniform over the allowed actions."""
    p = F.softmax(logits, -1)
    allowed = torch.isfinite(logits).float()
    q = (1 - eps) * p + eps * allowed / allowed.sum(-1, keepdim=True)
    return torch.gather(q, -1, actions.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8).log()


def policy_entropy(logits):
    p = F.softmax(logits, -1)
    return -(p * F.log_softmax(logits, -1).masked_fill(p == 0, 0.0)).sum(-1)


def heuristic_actions(inp, rho, tau=0.1, reuse=True):
    """Warm-start targets (proposal 3.4: imitate RLT / a heuristic): REUSE where RLT finds all four fine tubelets
    static (slot >= 1), then SPLIT the clip's changed regions with the highest cosine dissimilarity until the clip
    reaches rho * 1568 tokens (if it can), COARSE for the rest. rho: float or (B,) tensor. reuse=False: no REUSE."""
    cos, diff = inp["cos"], inp["diff"]
    b, s, r = cos.shape
    static = (diff <= math.log(tau + 1e-3)).all(-1)
    static[:, 0] = False
    if not reuse:
        static[:] = False
    fresh = ~static
    n_fresh = fresh.sum((1, 2))
    n_split = ((rho * s * r * 4 - n_fresh) / 3).floor().clamp(min=0)                     # (B,)
    score = cos.masked_fill(~fresh, float("-inf")).reshape(b, -1)
    rank = score.argsort(1, descending=True).argsort(1).view(b, s, r)
    split = fresh & (rank < n_split.view(b, 1, 1))
    act = torch.full((b, s, r), COARSE, dtype=torch.long, device=cos.device)
    act[static] = REUSE
    act[split] = SPLIT
    return act


def load_splitv(path, dim, device):
    """(policy, feat_blocks, rho) from a train_splitv checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    policy = SplitVPolicy(dim, d=a.get("width", 128), reuse=not a.get("no_reuse", False),
                          memory=not a.get("no_memory", False), rho_set=a.get("rho_set"))
    policy.load_state_dict(ck["policy"])
    return policy.to(device).eval(), a["feat_blocks"], a["rho"]


def set_budget(policy, f=None):
    """Budget-conditioned policy: feed the target token fraction f (clamped to the trained range; None = the middle
    trained value). No-op for other policies."""
    if getattr(policy, "rho_set", None):
        rs = policy.rho_set
        policy.deploy_rho = rs[len(rs) // 2] if f is None else min(max(float(f), rs[0]), rs[-1])


assert N_REGIONS == 49
