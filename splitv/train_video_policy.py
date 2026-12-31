"""Phase 3: per-frame SPLIT on video, the "no temporal" baseline for SPLIT-V.

A split policy for the frozen Stage A video backbone decides, independently for every 2-frame slot, which of
its 49 coarse regions to split into four 16 px tubelets. It has no memory and no REUSE action: each slot's
decisions see only that slot's tokens. Same recipe as Phase 1 (SPLIT's), with the same SplitPolicy network
applied to each slot as if it were an image:
  1. warm-start: BCE on per-slot top-k cosine-dissimilarity pseudo-labels (k from the budget rho)
  2. PPO, one-step episodes: per clip, K masks over all 8 x 49 (slot, region) cells,
         cost = (CE + lam * tokens / 1568) / (1 + lam),  leave-one-out advantage over the K rollouts,
     ratio clipped per (slot, region) with the clip's shared advantage, dual ascent on lam for tokens <= rho,
     exploration floor eps on the split probability (Phase 1's anti-collapse settings)
--feat-blocks L: the policy sees each slot's coarse tokens after the first L frozen blocks, run per slot
(MixedVideoViT.coarse_context), as Phase 1's recommended --feat-blocks 1.

At evaluation (eval_video --policy) every slot splits exactly its top-k regions by policy logit, so the policy
is compared with random_split@k and entropy_split@k at identical tokens per clip.

    python -m splitv.train_video_policy --out runs/ucf101_dev --holdout --rho 0.4 --feat-blocks 1 --amp
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .common import autocast, log_memory, pick_device, seed_all, sync
from .heuristics import cosine_dissimilarity, splits_for_budget
from .policy import SplitPolicy, video_policy_logits
from .train_policy import load_policy
from .train_video import load_video_backbone
from .study_data import checkpoint_protocol, fit_loaders, timed_batches
from .video_data import Normalizer
from .video_tokens import _per_slot_topk, from_actions, n_tokens
from .video_vit import N_FULL, N_REGIONS


def load_video_policy(path, dim, device):
    """(policy, feat_blocks, rho), the same checkpoint format as Phase 1's policies."""
    return load_policy(path, dim, device)


@torch.no_grad()
def eval_video_policy(model, policy, loader, norm, device, k, amp, feat_blocks):
    """Test-subset accuracy with per-slot top-k masks (exact budget) and native masks (logit > 0)."""
    policy.eval()
    acc_topk = acc_native = tok_native = n = 0
    for clips, y in loader:
        x, _ = norm(clips)
        y = y.to(device)
        with autocast(device, amp):
            emb = model.embed(x)
            z = video_policy_logits(policy, model, emb, feat_blocks).float()
            acc_topk += (model(x, from_actions(_per_slot_topk(z, k)), emb).argmax(1) == y).sum().item()
            native = from_actions(z > 0)
            acc_native += (model(x, native, emb).argmax(1) == y).sum().item()
        tok_native += n_tokens(native).sum().item()
        n += len(y)
    policy.train()
    return acc_topk / n, acc_native / n, tok_native / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--holdout", action="store_true", help="require a development backbone")
    ap.add_argument("--out", default="runs/phase2_ucf101")
    ap.add_argument("--backbone", default=None, help="defaults to <out>/backbone.pt (Stage A)")
    ap.add_argument("--rho", type=float, default=0.4, help="target token fraction N / 1568")
    ap.add_argument("--feat-blocks", type=int, default=1, help="per-slot coarse-pass depth (0 = raw embeddings)")
    ap.add_argument("--bs", type=int, default=8, help="clips per PPO batch (x rollouts per ViT forward)")
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--ws-epochs", type=int, default=1)
    ap.add_argument("--ws-lr", type=float, default=1e-3)
    ap.add_argument("--rl-epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--lam", type=float, default=0.1, help="initial Lagrange multiplier")
    ap.add_argument("--dual-lr", type=float, default=0.1)
    ap.add_argument("--explore", type=float, default=0.05, help="split probability floor/ceiling, as Phase 1")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--eval-clips", type=int, default=512)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None, help="checkpoint file name (default vpolicy_rho{rho}_f{L}.pt)")
    args = ap.parse_args()

    seed_all(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    if out.resolve() == Path("runs/phase2_ucf101").resolve():
        ap.error("Pass a fresh --out directory for the new policy")
    out.mkdir(parents=True, exist_ok=True)
    bb = args.backbone or str(out / "backbone.pt")
    model = load_video_backbone(bb, device)
    protocol = checkpoint_protocol(Path(bb))
    if args.holdout and not protocol.holdout:
        ap.error("--holdout requires a backbone trained without the development clips")
    args.dataset, args.split, args.stride, args.holdout, args.fraction = protocol
    L = args.feat_blocks
    policy = SplitPolicy(model.dim, separate_inputs=L > 0).to(device)
    train, val = fit_loaders(Path(args.data), protocol, args.bs, args.workers, args.limit, args.seed, args.eval_clips)
    norm = Normalizer(device)
    k_budget = round(splits_for_budget(args.rho))
    print(f"backbone {bb}; rho={args.rho}: {k_budget} splits per slot = {8 * (49 + 3 * k_budget)} tokens of {N_FULL}; "
          f"per-slot coarse pass of {L} blocks; {sum(p.numel() for p in policy.parameters()) / 1e6:.2f}M policy params",
          flush=True)

    def features(x):
        with torch.no_grad(), autocast(device, args.amp):
            coarse, fine = model.embed(x)
            parent = model.coarse_context(coarse, L)
        return coarse.float(), fine.float(), parent.float()

    def logits(parent, fine):
        b, s, r, d = parent.shape
        return policy(parent.reshape(b * s, r, d), fine.reshape(b * s, r, 4, d)).view(b, s, r)

    # ---- 1. warm-start --------------------------------------------------------------------------
    opt = torch.optim.AdamW(policy.parameters(), lr=args.ws_lr, weight_decay=0.01)
    t0 = time.time()
    for epoch in range(args.ws_epochs):
        for i, (clips, _) in enumerate(timed_batches(train, "warm_start", epoch)):
            coarse, fine, parent = features(norm(clips)[0])
            b, s, r, d = coarse.shape
            target = _per_slot_topk(cosine_dissimilarity(coarse.reshape(b * s, r, d), fine.reshape(b * s, r, 4, d))
                                    .view(b, s, r), k_budget).float()
            loss = F.binary_cross_entropy_with_logits(logits(parent, fine), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (i + 1) % 200 == 0:
                print(f"warm-start {epoch} step {i + 1}/{len(train)} bce {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
    a_topk, a_nat, t_nat = eval_video_policy(model, policy, val, norm, device, k_budget, args.amp, L)
    print(f"after warm-start: monitor acc top-k {a_topk:.4f} | native {a_nat:.4f} at {t_nat:.0f} tokens", flush=True)

    history = [{"epoch": "warm-start", "val_topk": a_topk, "val_native": a_nat, "native_tokens": t_nat}]
    name = args.name or f"vpolicy_rho{args.rho}" + (f"_f{L}" if L else "") + ".pt"

    def save(lam):
        torch.save({"policy": policy.state_dict(), "args": {**vars(args), "context_layers": 0, "per_slot": True},
                    "lam": lam, "history": history}, out / name)

    save(args.lam)  # with --rl-epochs 0 this is the warm-start-only policy

    # ---- 2. PPO with a Lagrangian budget -------------------------------------------------------
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
    lam, K, eps = args.lam, args.rollouts, args.explore

    def split_prob(z):
        return eps + (1 - 2 * eps) * torch.sigmoid(z)

    for epoch in range(args.rl_epochs):
        stats = []
        for i, (clips, y) in enumerate(timed_batches(train, "ppo", epoch)):
            x, _ = norm(clips)
            y = y.to(device)
            b = len(y)
            coarse, fine, parent = features(x)
            with torch.no_grad():
                p_old = split_prob(logits(parent, fine))  # (B, S, 49)
                masks = torch.bernoulli(p_old.unsqueeze(1).expand(b, K, *p_old.shape[1:])).bool()  # (B, K, S, 49)
                emb = (coarse.repeat_interleave(K, 0), fine.repeat_interleave(K, 0))
                valid = from_actions(masks.flatten(0, 1))
                with autocast(device, args.amp):
                    out_logits = model(None, valid, emb).float()
                yk = y.repeat_interleave(K)
                err = F.cross_entropy(out_logits, yk, reduction="none").view(b, K)
                frac = (n_tokens(valid).float() / N_FULL).view(b, K)
                cost = (err + lam * frac) / (1 + lam)
                adv = -(cost - (cost.sum(1, keepdim=True) - cost) / (K - 1))
                adv = adv / (adv.std() + 1e-8)
                logp_old = torch.where(masks, p_old.unsqueeze(1).log(), (1 - p_old).unsqueeze(1).log())
                acc = (out_logits.argmax(1) == yk).float().mean().item()

            for _ in range(args.ppo_epochs):
                p = split_prob(logits(parent, fine)).unsqueeze(1)  # (B, 1, S, 49)
                logp = torch.where(masks, p.log(), (1 - p).log())
                ratio = (logp - logp_old).exp()
                a = adv[:, :, None, None]
                surr = torch.minimum(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                ent = -(p * p.log() + (1 - p) * (1 - p).log()).mean()
                loss = -surr - args.ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()

            mean_frac = frac.mean().item()
            lam = max(0.0, lam + args.dual_lr * (mean_frac - args.rho))
            stats.append((err.mean().item(), acc, mean_frac, ent.item()))
            if device.type == "mps" and (i + 1) % 50 == 0:
                torch.mps.empty_cache()
            if (i + 1) % 100 == 0:
                sync(device)
                e, a_, f, h = (sum(s[j] for s in stats[-100:]) / len(stats[-100:]) for j in range(4))
                print(f"ppo {epoch} step {i + 1}/{len(train)} ce {e:.3f} acc {a_:.3f} tokens {f:.3f} "
                      f"lam {lam:.3f} ent {h:.3f} ({time.time() - t0:.0f}s)", flush=True)
        a_topk, a_nat, t_nat = eval_video_policy(model, policy, val, norm, device, k_budget, args.amp, L)
        history.append({"epoch": epoch, "val_topk": a_topk, "val_native": a_nat, "native_tokens": t_nat, "lam": lam})
        print(f"ppo epoch {epoch}: monitor acc top-k {a_topk:.4f} | native {a_nat:.4f} at {t_nat:.0f} tokens | "
              f"lam {lam:.3f}", flush=True)
        save(lam)
    print(f"saved {out / name} ({(time.time() - t0) / 60:.1f} min)")
    log_memory(device)


if __name__ == "__main__":
    main()
