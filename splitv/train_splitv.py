"""Phase 4: train the SPLIT-V policy (REUSE / COARSE / SPLIT per region per slot, GRU memory) on the frozen
Stage A video backbone.

Stage A (backbone adaptation) is Phase 2's `train_video`: its random masks already include dropped regions and
dropped fine tokens, so the backbone is adapted to REUSE-as-drop. This script is Stage B:
  1. warm-start (proposal 3.4: imitate a heuristic): cross-entropy, teacher-forced, on heuristic_actions =
     RLT's static regions -> REUSE, then the highest cosine-dissimilarity changed regions -> SPLIT up to rho.
  2. PPO as in Phases 1 and 3: K sampled action sequences per clip, one reward per clip,
         cost = (D + lam * tokens / 1568) / (1 + lam),  leave-one-out advantage,
     with D the cross-entropy to the label (--reward ce, SPLIT's), or (--reward kl) the distillation loss
     T^2 KL(p_full^T || p_mask^T) to the backbone's own prediction from all 1568 tokens at temperature T. On
     training clips the backbone is ~99.5% right, so CE barely varies between masks; the softened KL still
     measures what a tokenization loses.
     ratio clipped per (slot, region) with the clip's shared advantage, entropy bonus, dual ascent on lam for
     E[tokens] <= rho, behaviour = (1 - eps) * pi + eps * uniform (exploration floor).

    python -m splitv.train_splitv --out runs/ucf101_dev --holdout --rho 0.4 --amp

Phase 6 ablations: --no-reuse (REUSE masked everywhere, warm-start heuristic without reuse), --no-memory (no state
or decision history across slots), --rho-set 0.25 0.4 0.6 (budget-conditioned: rho drawn per clip from the set and
fed to the policy, one Lagrange multiplier per value; --rho is then only the name and the logged default).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .common import autocast, log_memory, pick_device, seed_all, sync
from .splitv_policy import (COARSE, REUSE, SPLIT, SplitVPolicy, actions_to_valid, behaviour_logprob, expand_inputs,
                            heuristic_actions, policy_entropy, policy_inputs)
from .study_data import checkpoint_protocol, fit_loaders, timed_batches, validate_protocol
from .train_video import load_video_backbone
from .video_data import Normalizer
from .video_tokens import n_tokens, uniform
from .video_vit import N_FULL


def action_fracs(actions):
    return [(actions == a).float().mean().item() for a in (REUSE, COARSE, SPLIT)]


@torch.no_grad()
def evaluate(model, policy, loader, norm, device, amp, feat_blocks, rhos, with_heuristic=False, tau=0.1, reuse=True):
    """Test-subset accuracy and tokens for the policy's mode (mu = 0), sampled masks, and the heuristic, at each
    rho in `rhos` (more than one only for a budget-conditioned policy)."""
    policy.eval()
    res = {}
    for clips, y in loader:
        x, _ = norm(clips)
        y = y.to(device)
        with autocast(device, amp):
            emb = model.embed(x)
            inp = policy_inputs(model, emb, x, feat_blocks)
            acts = {}
            for rho in rhos:
                sfx = f"@{rho}" if len(rhos) > 1 else ""
                inp["rho"] = torch.full((len(y),), rho, device=device)
                acts["mode" + sfx] = policy(inp, mode="mode")[1]
                acts["sample" + sfx] = policy(inp, mode="sample")[1]
                if with_heuristic:
                    acts["heuristic" + sfx] = heuristic_actions(inp, rho, tau, reuse)
            for name, a in acts.items():
                v = actions_to_valid(a)
                r = res.setdefault(name, [0, 0, 0, [0.0, 0.0, 0.0]])
                r[0] += (model(x, v, emb).argmax(1) == y).sum().item()
                r[1] += n_tokens(v).sum().item()
                r[2] += len(y)
                r[3] = [u + w * len(y) for u, w in zip(r[3], action_fracs(a))]
    policy.train()
    return {k: {"acc": c / n, "tokens": t / n, "reuse/coarse/split": [round(f / n, 3) for f in fr]}
            for k, (c, t, n, fr) in res.items()}


def fmt(res):
    return " | ".join(f"{k} {100 * v['acc']:.2f}% at {v['tokens']:.0f} tok ({'/'.join(f'{f:.2f}' for f in v['reuse/coarse/split'])})"
                      for k, v in res.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--holdout", action="store_true", help="require a development backbone")
    ap.add_argument("--teacher", help="frozen full-token KL teacher from before method adaptation")
    ap.add_argument("--out", default="runs/phase2_ucf101")
    ap.add_argument("--backbone", default=None, help="defaults to <out>/backbone.pt (Stage A)")
    ap.add_argument("--rho", type=float, default=0.4, help="target token fraction N / 1568")
    ap.add_argument("--feat-blocks", type=int, default=1, help="per-slot coarse-pass depth")
    ap.add_argument("--width", type=int, default=128, help="policy width")
    ap.add_argument("--bs", type=int, default=8, help="clips per PPO batch (x rollouts per ViT forward)")
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--ws-epochs", type=int, default=1)
    ap.add_argument("--ws-lr", type=float, default=1e-3)
    ap.add_argument("--ws-tau", type=float, default=0.1, help="RLT threshold of the warm-start heuristic")
    ap.add_argument("--rl-epochs", type=int, default=3)
    ap.add_argument("--reward", choices=["ce", "kl"], default="ce", help="distortion term of the PPO cost")
    ap.add_argument("--kl-temp", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--lam", type=float, default=0.1, help="initial Lagrange multiplier")
    ap.add_argument("--dual-lr", type=float, default=0.1)
    ap.add_argument("--explore", type=float, default=0.05, help="behaviour = (1 - eps) pi + eps uniform")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--eval-clips", type=int, default=512)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None, help="checkpoint file name (default splitv_rho{rho}.pt)")
    ap.add_argument("--no-reuse", action="store_true", help="ablation: mask REUSE in every slot")
    ap.add_argument("--no-memory", action="store_true", help="ablation: no state or decision history across slots")
    ap.add_argument("--rho-set", type=float, nargs="*", default=None,
                    help="budget-conditioned policy: rho drawn per clip from these values and fed to the policy")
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
    if args.teacher:
        if args.reward != "kl":
            ap.error("--teacher is only valid with --reward kl")
        validate_protocol(Path(args.teacher), protocol)
    teacher = load_video_backbone(args.teacher, device) if args.teacher else model
    L = args.feat_blocks
    policy = SplitVPolicy(model.dim, d=args.width, reuse=not args.no_reuse, memory=not args.no_memory,
                          rho_set=args.rho_set).to(device)
    rhos = sorted(args.rho_set) if args.rho_set else [args.rho]
    rho_gen = torch.Generator().manual_seed(args.seed)

    def draw_rho(b):  # per-clip budget index and value (always args.rho for a fixed-budget policy)
        i = torch.randint(len(rhos), (b,), generator=rho_gen)
        return i, torch.tensor(rhos)[i].to(device)
    train, val = fit_loaders(Path(args.data), protocol, args.bs, args.workers, args.limit, args.seed, args.eval_clips)
    norm = Normalizer(device)
    name = args.name or f"splitv_rho{args.rho}.pt"
    print(f"backbone {bb}; rho={args.rho} ({args.rho * N_FULL:.0f} of {N_FULL} tokens); coarse pass {L} blocks; "
          f"{sum(p.numel() for p in policy.parameters()) / 1e6:.2f}M policy params; reuse {not args.no_reuse}, "
          f"memory {not args.no_memory}, budgets {rhos}", flush=True)

    def features(x):
        with torch.no_grad(), autocast(device, args.amp):
            emb = model.embed(x)
            inp = policy_inputs(model, emb, x, L)
        return emb, inp

    history = []

    def save(lam):
        torch.save({"policy": policy.state_dict(), "args": vars(args), "lam": lam, "history": history}, out / name)

    # ---- 1. warm-start: imitate the RLT + cosine heuristic ------------------------------------
    opt = torch.optim.AdamW(policy.parameters(), lr=args.ws_lr, weight_decay=0.01)
    t0 = time.time()
    for epoch in range(args.ws_epochs):
        for i, (clips, _) in enumerate(timed_batches(train, "warm_start", epoch)):
            _, inp = features(norm(clips)[0])
            _, inp["rho"] = draw_rho(len(clips))
            target = heuristic_actions(inp, inp["rho"], args.ws_tau, not args.no_reuse)
            logits, _ = policy(inp, actions=target)
            loss = F.cross_entropy(logits.reshape(-1, 3), target.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            if (i + 1) % 200 == 0:
                print(f"warm-start {epoch} step {i + 1}/{len(train)} ce {loss.item():.3f} ({time.time() - t0:.0f}s)",
                      flush=True)
    res = evaluate(model, policy, val, norm, device, args.amp, L, rhos, with_heuristic=True, tau=args.ws_tau,
                   reuse=not args.no_reuse)
    history.append({"epoch": "warm-start", **res})
    print(f"after warm-start (monitor): {fmt(res)}", flush=True)
    save(args.lam if len(rhos) == 1 else [args.lam] * len(rhos))

    # ---- 2. PPO with a Lagrangian budget -------------------------------------------------------
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
    lams, K, eps = [args.lam] * len(rhos), args.rollouts, args.explore
    for epoch in range(args.rl_epochs):
        stats = []
        for i, (clips, y) in enumerate(timed_batches(train, "ppo", epoch)):
            x, _ = norm(clips)
            y = y.to(device)
            b = len(y)
            (coarse, fine), inp = features(x)
            ri, inp["rho"] = draw_rho(b)
            lam = torch.tensor([lams[i] for i in ri.tolist()], device=device).view(b, 1)
            inp_k = expand_inputs(inp, K)
            with torch.no_grad():
                logits_old, acts = policy(inp_k, mode="sample", eps=eps)
                logq_old = behaviour_logprob(logits_old, acts, eps)
                valid = actions_to_valid(acts)
                with autocast(device, args.amp):
                    out_logits = model(None, valid, (coarse.repeat_interleave(K, 0), fine.repeat_interleave(K, 0))).float()
                    if args.reward == "kl":
                        full = teacher(x, uniform(b, True, device), (coarse, fine) if teacher is model else None).float()
                yk = y.repeat_interleave(K)
                if args.reward == "kl":
                    T = args.kl_temp
                    p_full = F.log_softmax(full / T, -1).repeat_interleave(K, 0)
                    err = (T * T * F.kl_div(F.log_softmax(out_logits / T, -1), p_full, log_target=True,
                                             reduction="none").sum(-1)).view(b, K)
                else:
                    err = F.cross_entropy(out_logits, yk, reduction="none").view(b, K)
                frac = (n_tokens(valid).float() / N_FULL).view(b, K)
                cost = (err + lam * frac) / (1 + lam)
                adv = -(cost - (cost.sum(1, keepdim=True) - cost) / (K - 1))
                adv = (adv / (adv.std() + 1e-8)).view(b * K, 1, 1)
                acc = (out_logits.argmax(1) == yk).float().mean().item()

            for _ in range(args.ppo_epochs):
                logits, _ = policy(inp_k, actions=acts)
                ratio = (behaviour_logprob(logits, acts, eps) - logq_old).exp()
                surr = torch.minimum(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
                ent = policy_entropy(logits).mean()
                loss = -surr - args.ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()

            mean_frac = frac.mean().item()
            for j, rho in enumerate(rhos):  # dual ascent per budget value, on this batch's clips at that value
                m = ri == j
                if m.any():
                    lams[j] = max(0.0, lams[j] + args.dual_lr * (frac[m.to(device)].mean().item() - rho))
            stats.append((err.mean().item(), acc, mean_frac, ent.item(), *action_fracs(acts)))
            if device.type == "mps" and (i + 1) % 50 == 0:
                torch.mps.empty_cache()
            if (i + 1) % 100 == 0:
                sync(device)
                m = [sum(s[j] for s in stats[-100:]) / len(stats[-100:]) for j in range(7)]
                print(f"ppo {epoch} step {i + 1}/{len(train)} {args.reward} {m[0]:.3f} acc {m[1]:.3f} tokens {m[2]:.3f} "
                      f"lam {'/'.join(f'{v:.3f}' for v in lams)} ent {m[3]:.3f} reuse/coarse/split {m[4]:.2f}/{m[5]:.2f}/{m[6]:.2f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        res = evaluate(model, policy, val, norm, device, args.amp, L, rhos)
        history.append({"epoch": epoch, "lam": list(lams), **res})
        print(f"ppo epoch {epoch} (monitor): {fmt(res)} | lam {'/'.join(f'{v:.3f}' for v in lams)}", flush=True)
        save(lams[0] if len(rhos) == 1 else list(lams))
    print(f"saved {out / name} ({(time.time() - t0) / 60:.1f} min)")
    log_memory(device)


if __name__ == "__main__":
    main()
