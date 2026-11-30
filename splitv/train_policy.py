"""Stage B: learn the split policy with the backbone frozen, following SPLIT's recipe.

1. Warm-start: imitate SPLIT's cosine-dissimilarity pseudo-labels with BCE (top-k at the budget).
2. PPO, one-step episodes. Per image, sample K masks m ~ Bernoulli(pi(x)) and score each with
       C = (E + lam * P) / (1 + lam),   E = cross-entropy of the frozen ViT,  P = tokens / 196
   Advantage = leave-one-out over the K rollouts: A_l = -(C_l - mean_{j != l} C_j).
   The surrogate is clipped per region (factorised policy, shared advantage, as in MAPPO).
   lam is a Lagrange multiplier on the budget constraint P <= rho, updated by dual ascent:
       lam <- max(0, lam + eta * (mean P - rho))

--feat-blocks L feeds the policy coarse-pass features (the first L frozen ViT blocks run over the
49 coarse tokens only) instead of raw patch embeddings.

    python -m splitv.train_policy --dataset imagewoof --out runs/phase1_imagewoof --rho 0.4 --feat-blocks 4 --amp
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .common import autocast, pick_device, seed_all
from .data import Batches, build_cache
from .heuristics import cosine_dissimilarity, splits_for_budget, topk_mask
from .mixed_vit import N_FINE, MixedViT
from .policy import SplitPolicy


def load_backbone(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = MixedViT(ck["args"]["model"], num_classes=10, pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device).eval().requires_grad_(False)
    return model


def load_policy(path, dim, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    fb = a.get("feat_blocks", 0)
    policy = SplitPolicy(dim, context_layers=a.get("context_layers", 0), separate_inputs=fb > 0)
    policy.load_state_dict(ck["policy"])
    return policy.to(device).eval(), fb, a["rho"]


def policy_logits(policy, model, emb, feat_blocks):
    """Split logits (B, 49) from embeddings (coarse, fine); the coarse pass is run if feat_blocks > 0."""
    coarse, fine = emb
    parent = model.coarse_context(coarse, feat_blocks)
    return policy(parent.float(), fine.float())


@torch.no_grad()
def eval_policy(model, policy, loader, device, k, amp, feat_blocks):
    policy.eval()
    acc_topk = acc_native = tok_native = n = 0
    for x, y, _ in loader:
        with autocast(device, amp):
            emb = model.embed(x)
            logits = policy_logits(policy, model, emb, feat_blocks).float()
            acc_topk += (model(x, topk_mask(logits, k), emb).argmax(1) == y).sum().item()
            native = logits > 0
            acc_native += (model(x, native, emb).argmax(1) == y).sum().item()
        tok_native += (49 + 3 * native.sum(1)).sum().item()
        n += len(y)
    policy.train()
    return acc_topk / n, acc_native / n, tok_native / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--dataset", default="imagenette", choices=["imagenette", "imagewoof"])
    ap.add_argument("--out", default="runs/phase1")
    ap.add_argument("--backbone", default=None, help="defaults to <out>/backbone.pt")
    ap.add_argument("--rho", type=float, default=0.6, help="target token fraction N / N_full")
    ap.add_argument("--feat-blocks", type=int, default=0, help="coarse-pass depth for policy features (0 = raw embeddings, as in SPLIT)")
    ap.add_argument("--context-layers", type=int, default=0, help="extra policy transformer layers over regions")
    ap.add_argument("--bs", type=int, default=32, help="images per PPO batch")
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--ws-epochs", type=int, default=1)
    ap.add_argument("--ws-lr", type=float, default=1e-3)
    ap.add_argument("--rl-epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--lam", type=float, default=0.1, help="initial Lagrange multiplier")
    ap.add_argument("--dual-lr", type=float, default=0.1)
    ap.add_argument("--explore", type=float, default=0.05,
                    help="training split probability is eps + (1 - 2 eps) * sigmoid(z): never fully deterministic, "
                         "so rollouts keep differing and the policy cannot collapse irreversibly")
    ap.add_argument("--no-adv-norm", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seed_all(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_backbone(args.backbone or out / "backbone.pt", device)
    L = args.feat_blocks
    policy = SplitPolicy(model.dim, context_layers=args.context_layers, separate_inputs=L > 0).to(device)

    xtr, ytr = build_cache(Path(args.data), "train", args.dataset)
    xva, yva = build_cache(Path(args.data), "val", args.dataset)
    train = Batches(xtr, ytr, args.bs, device, train=True, seed=args.seed, limit=args.limit)
    val = Batches(xva, yva, 128, device, train=False, limit=None if args.limit is None else args.limit // 2)
    k_budget = round(splits_for_budget(args.rho))
    print(f"rho={args.rho}: {k_budget} splits = {49 + 3 * k_budget} tokens of {N_FINE}; policy features from "
          f"{L} coarse-pass blocks; {sum(p.numel() for p in policy.parameters()) / 1e6:.2f}M policy params", flush=True)

    def features(x):
        with torch.no_grad(), autocast(device, args.amp):
            coarse, fine = model.embed(x)
            parent = model.coarse_context(coarse, L)
        return coarse.float(), fine.float(), parent.float()

    # ---- 1. warm-start --------------------------------------------------------------------------
    opt = torch.optim.AdamW(policy.parameters(), lr=args.ws_lr, weight_decay=0.01)
    t0 = time.time()
    for epoch in range(args.ws_epochs):
        for i, (x, _, _) in enumerate(train):
            coarse, fine, parent = features(x)
            target = topk_mask(cosine_dissimilarity(coarse, fine), k_budget).float()
            loss = F.binary_cross_entropy_with_logits(policy(parent, fine), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (i + 1) % 50 == 0:
                print(f"warm-start {epoch} step {i + 1}/{len(train)} bce {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
    a_topk, a_nat, t_nat = eval_policy(model, policy, val, device, k_budget, args.amp, L)
    print(f"after warm-start: val acc top-k {a_topk:.4f} | native {a_nat:.4f} at {t_nat:.1f} tokens", flush=True)

    # ---- 2. PPO with a Lagrangian budget -------------------------------------------------------
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
    lam, K, eps = args.lam, args.rollouts, args.explore
    history = []

    def split_prob(z):
        return eps + (1 - 2 * eps) * torch.sigmoid(z)

    for epoch in range(args.rl_epochs):
        stats = []
        for i, (x, y, _) in enumerate(train):
            b = len(y)
            coarse, fine, parent = features(x)
            with torch.no_grad():
                p_old = split_prob(policy(parent, fine))  # (B, 49)
                masks = torch.bernoulli(p_old.unsqueeze(1).expand(b, K, -1)).bool()  # (B, K, 49)
                emb = (coarse.repeat_interleave(K, 0), fine.repeat_interleave(K, 0))
                with autocast(device, args.amp):
                    logits = model(None, masks.reshape(b * K, -1), emb).float()
                yk = y.repeat_interleave(K)
                err = F.cross_entropy(logits, yk, reduction="none").view(b, K)
                frac = ((49 + 3 * masks.sum(-1)) / N_FINE).float()  # (B, K)
                cost = (err + lam * frac) / (1 + lam)
                adv = -(cost - (cost.sum(1, keepdim=True) - cost) / (K - 1))
                if not args.no_adv_norm:
                    adv = adv / (adv.std() + 1e-8)
                logp_old = torch.where(masks, p_old.unsqueeze(1).log(), (1 - p_old).unsqueeze(1).log())
                acc = (logits.argmax(1) == yk).float().mean().item()

            for _ in range(args.ppo_epochs):
                p = split_prob(policy(parent, fine).unsqueeze(1))  # (B, 1, 49)
                logp = torch.where(masks, p.log(), (1 - p).log())
                ratio = (logp - logp_old).exp()
                a = adv.unsqueeze(-1)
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
            if (i + 1) % 50 == 0:
                e, a_, f, h = (sum(s[j] for s in stats[-50:]) / len(stats[-50:]) for j in range(4))
                print(f"ppo {epoch} step {i + 1}/{len(train)} ce {e:.3f} acc {a_:.3f} tokens {f:.3f} "
                      f"lam {lam:.3f} ent {h:.3f} ({time.time() - t0:.0f}s)", flush=True)
        a_topk, a_nat, t_nat = eval_policy(model, policy, val, device, k_budget, args.amp, L)
        history.append({"epoch": epoch, "val_topk": a_topk, "val_native": a_nat, "native_tokens": t_nat, "lam": lam})
        print(f"ppo epoch {epoch}: val acc top-k {a_topk:.4f} | native {a_nat:.4f} at {t_nat:.1f} tokens | lam {lam:.3f}", flush=True)

    name = (f"policy_rho{args.rho}" + (f"_f{L}" if L else "") +
            (f"_ctx{args.context_layers}" if args.context_layers else "") + ".pt")
    torch.save({"policy": policy.state_dict(), "args": vars(args), "lam": lam, "history": history}, out / name)
    print(f"saved {out / name}")


if __name__ == "__main__":
    main()
