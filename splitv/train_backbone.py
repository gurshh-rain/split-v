"""Stage A: adapt a pretrained DeiT-S to mixed 32/16 px tokenizations.
Stage C: continue from Stage A on one selection method's masks.

Stage A: every batch uses a random number of splits k ~ U{0..49} on random regions, so the backbone
is not biased toward any selection rule (entropy, cosine or learned).

Stage C (proposal 3.4): start from the Stage A checkpoint (--init) and fine-tune on the top-k masks
of one method (--masks entropy|policy), k still ~ U{0..49}. The embeddings and the first --freeze-first
blocks stay frozen, so a coarse-pass policy's inputs do not drift. For a fair comparison, every
method gets its own Stage C backbone with the same recipe (this is also how APT is trained).

    python -m splitv.train_backbone --dataset imagewoof --out runs/phase1_imagewoof --epochs 5 --amp
    python -m splitv.train_backbone --dataset imagewoof --out runs/phase1_imagewoof --init runs/phase1_imagewoof/backbone.pt \\
        --masks policy --policy runs/phase1_imagewoof/policy_rho0.4_f4.pt --freeze-first 4 --epochs 3 --lr 2e-5 --amp
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .common import autocast, pick_device, seed_all
from .data import Batches, build_cache
from .heuristics import cosine_dissimilarity, entropy_scores, random_scores, topk_mask
from .mixed_vit import N_REGIONS, MixedViT


@torch.no_grad()
def quick_eval(model, loader, device, ks=(0, 24, 49), amp=False):
    model.eval()
    g = torch.Generator(device=device).manual_seed(0)
    out = {}
    for k in ks:
        correct = total = 0
        for x, y, _ in loader:
            with autocast(device, amp):
                logits = model(x, topk_mask(random_scores(len(y), device, g), k))
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
        out[k] = correct / total
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--dataset", default="imagenette", choices=["imagenette", "imagewoof"])
    ap.add_argument("--out", default="runs/phase1")
    ap.add_argument("--model", default="deit_small_patch16_224")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4, help="pretrained backbone")
    ap.add_argument("--lr-new", type=float, default=1e-3, help="head + APT aggregation branch")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None, help="use only N train images (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="Stage C: start from this backbone checkpoint")
    ap.add_argument("--masks", default="random", choices=["random", "entropy", "cosine", "policy"])
    ap.add_argument("--policy", default=None, help="policy checkpoint for --masks policy")
    ap.add_argument("--freeze-first", type=int, default=0, help="freeze embeddings + this many leading blocks")
    ap.add_argument("--name", default=None, help="output file; default backbone.pt or backbone_<masks>.pt")
    args = ap.parse_args()

    seed_all(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    xtr, ytr = build_cache(Path(args.data), "train", args.dataset)
    xva, yva = build_cache(Path(args.data), "val", args.dataset)
    train = Batches(xtr, ytr, args.bs, device, train=True, seed=args.seed, limit=args.limit)
    val = Batches(xva, yva, 128, device, train=False, limit=None if args.limit is None else args.limit // 2)

    if args.init:
        from .train_policy import load_backbone

        model = load_backbone(args.init, device).train().requires_grad_(True)
        args.model = torch.load(args.init, map_location="cpu", weights_only=False)["args"]["model"]
    else:
        model = MixedViT(args.model, num_classes=10).to(device)
    if args.freeze_first or args.init:
        for p in model.frozen_prefix(args.freeze_first):
            p.requires_grad_(False)

    policy, feat_blocks = None, 0
    if args.masks == "policy":
        from .train_policy import load_policy, policy_logits

        policy, feat_blocks, _ = load_policy(args.policy, model.dim, device)
        policy.requires_grad_(False)
        assert args.freeze_first >= feat_blocks, "--freeze-first must cover the policy's coarse-pass blocks"

    def mask_scores(x, raw, gen):
        if args.masks == "random":
            return random_scores(len(x), device, gen)
        if args.masks == "entropy":
            return entropy_scores(raw)
        with torch.no_grad(), autocast(device, args.amp):
            emb = model.embed(x)
            if args.masks == "cosine":
                return cosine_dissimilarity(emb[0].float(), emb[1].float())
            return policy_logits(policy, model, emb, feat_blocks).float()

    new = {id(p) for p in model.new_parameters()}
    trainable = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in trainable if id(p) not in new], "lr": args.lr},
        {"params": [p for p in trainable if id(p) in new], "lr": args.lr_new},
    ]
    print(f"masks={args.masks} init={args.init} trainable {sum(p.numel() for p in trainable) / 1e6:.1f}M params", flush=True)
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]
    total = args.epochs * len(train)

    step, t0 = 0, time.time()
    gen = torch.Generator(device=device).manual_seed(args.seed)
    for epoch in range(args.epochs):
        running = 0.0
        for i, (x, y, raw) in enumerate(train):
            scale = min(1.0, (step + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * step / total))
            for g, lr in zip(opt.param_groups, base_lrs):
                g["lr"] = lr * scale
            k = int(torch.randint(0, N_REGIONS + 1, (1,), generator=gen, device=device))
            split = topk_mask(mask_scores(x, raw, gen), k)
            with autocast(device, args.amp):
                loss = F.cross_entropy(model(x, split), y, label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.item()
            step += 1
            if (i + 1) % 50 == 0:
                print(f"epoch {epoch} step {i + 1}/{len(train)} loss {running / 50:.3f} ({time.time() - t0:.0f}s)", flush=True)
                running = 0.0
        acc = quick_eval(model, val, device, amp=args.amp)
        print(f"epoch {epoch} val acc (random splits) " + "  ".join(f"k={k}:{a:.4f}" for k, a in acc.items()), flush=True)

    name = args.name or ("backbone.pt" if args.masks == "random" and not args.init else f"backbone_{args.masks}.pt")
    torch.save({"model": model.state_dict(), "args": vars(args)}, out / name)
    print(f"saved {out / name}")


if __name__ == "__main__":
    main()
