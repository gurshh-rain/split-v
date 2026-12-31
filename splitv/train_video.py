"""Phase 2: fine-tune VideoMAE ViT-S (Kinetics-400) on UCF101 with mixed tokenizations.

--masks random (Stage A, default): one backbone that handles coarse, split and dropped (run-length) tokens
without favouring any selection rule. Each batch draws one family and its counts; every clip in the batch
gets the same token count, so there is no padding:
  spatial   n_split ~ U{0..49} regions split per slot, the rest coarse                      (per-frame SPLIT)
  mixed     n_split ~ U{0..49} and n_drop ~ U{0..49 - n_split} regions dropped per slot >= 1  (SPLIT-V)
  temporal  every region split, a fraction ~ U[0, 0.9] of the fine tokens in slots >= 1 dropped (RLT)
--masks full: standard fine-tuning on all 1568 tokens (the reference VideoMAE accuracy).
--budget-grid: use a random calibrated operating point per batch for RLT, SPLIT-V, per-frame SPLIT,
or a random placement of the SPLIT-V actions. Without a grid, RLT uses a single --tau.

    python -m splitv.train_video --out runs/ucf101_dev --holdout --epochs 3 --amp
"""

from __future__ import annotations

import argparse
import itertools
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .adaptation import adaptive_mask, load_adaptation
from .common import autocast, log_memory, pick_device, seed_all, sync
from .study_data import CLASSES, SSV2_HF, fit_loaders, protocol_from_args, timed_batches, validate_protocol
from .video_data import Normalizer
from .video_tokens import n_tokens, random_fine_drop, random_mixed, rlt, uniform
from .video_vit import DEFAULT_HF, N_FINE_SLOT, N_FULL, N_REGIONS, SLOTS, MixedVideoViT


def sample_random_masks(b, device, gen):
    family = int(torch.randint(0, 3, (1,), generator=gen))
    n_split = int(torch.randint(0, N_REGIONS + 1, (1,), generator=gen))
    if family == 0:
        return random_mixed(b, n_split, 0, device)
    if family == 1:
        n_drop = int(torch.randint(0, N_REGIONS - n_split + 1, (1,), generator=gen))
        return random_mixed(b, n_split, n_drop, device)
    frac = 0.9 * float(torch.rand(1, generator=gen))
    return random_fine_drop([round(frac * (SLOTS - 1) * N_FINE_SLOT)] * b, device)


def load_video_backbone(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    model = MixedVideoViT(num_classes=a.get("num_classes", 101), hf_name=a["hf"], pretrained=False, pool=a["pool"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def quick_eval(model, loader, norm, device, amp):
    """Test accuracy on a fixed subset at full tokens, all coarse, RLT (tau 0.1) and one random mixed budget."""
    model.eval()
    correct, tokens, total = {}, {}, 0
    for clips, y in loader:
        x, _ = norm(clips)
        y = y.to(device)
        b = len(y)
        settings = {"full": uniform(b, True, device), "coarse": uniform(b, False, device), "rlt0.1": rlt(x, 0.1),
                    "mixed24/12": random_mixed(b, 24, 12, device)}
        with autocast(device, amp):
            emb = model.embed(x)
            for name, v in settings.items():
                correct[name] = correct.get(name, 0) + (model(x, v, emb).argmax(1) == y).sum().item()
                tokens[name] = tokens.get(name, 0) + n_tokens(v).sum().item()
        total += b
    model.train()
    return {k: (correct[k] / total, tokens[k] / total) for k in correct}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--dataset", choices=tuple(CLASSES), default="ucf101")
    ap.add_argument("--holdout", action="store_true", help="exclude development clips from fitting and calibration")
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction of the eligible fitting pool")
    ap.add_argument("--out", default="runs/phase2_ucf101")
    ap.add_argument("--hf", default=DEFAULT_HF)
    ap.add_argument("--pool", default="coverage", choices=["coverage", "mean"])
    ap.add_argument("--split", type=int, default=1, help="UCF101 official split")
    ap.add_argument("--stride", type=int, default=4, help="frame sampling stride")
    ap.add_argument("--masks", default="random", choices=["random", "full", "rlt", "perframe", "splitv"])
    ap.add_argument("--budget-grid", help="training-calibrated study_eval JSON")
    ap.add_argument("--selector", help="frozen policy for adaptive or shuffled masks")
    ap.add_argument("--freeze-blocks", type=int, default=1, help="blocks to freeze along with token embeddings during adaptation")
    ap.add_argument("--tau", type=float, default=0.1, help="RLT threshold for --masks rlt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=4, help="clips per forward")
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation: optimizer batch = bs x accum")
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="disable activation checkpointing (faster, but batch 4 needs >7.8 GB at 1568 tokens)")
    ap.add_argument("--save-every", type=int, default=500, help="optimizer steps between resumable checkpoints")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/<name>.resume.pt")
    ap.add_argument("--init", default=None, help="Stage C: start from this backbone checkpoint instead of the HF weights")
    ap.add_argument("--lr", type=float, default=2e-5, help="pretrained weights")
    ap.add_argument("--lr-new", type=float, default=2e-4, help="head, APT aggregation branch, length embedding")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=2, help="decoding takes ~7 ms per clip; each spawned worker costs RAM")
    ap.add_argument("--eval-clips", type=int, default=512, help="development or training monitor size")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None, help="use only N train clips (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None, help="output file; default backbone.pt or backbone_<masks>.pt")
    args = ap.parse_args()
    args.num_classes = CLASSES[args.dataset]
    if args.dataset == "ssv2":
        args.hf = SSV2_HF
    protocol = protocol_from_args(args)
    if args.init:
        validate_protocol(Path(args.init), protocol)
    if not args.budget_grid and (args.selector or args.masks in ("perframe", "splitv")):
        ap.error("Learned masks require --budget-grid")
    if Path(args.out).resolve() == Path("runs/phase2_ucf101").resolve():
        ap.error("Pass a new --out directory to preserve the original research checkpoints")

    seed_all(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train, val = fit_loaders(Path(args.data), protocol, args.bs, args.workers, args.limit, args.seed, args.eval_clips)
    norm = Normalizer(device)
    model = MixedVideoViT(args.num_classes, args.hf, pretrained=args.init is None, pool=args.pool).to(device).train()
    if args.init:
        init = torch.load(args.init, map_location="cpu", weights_only=False)
        assert init["args"]["pool"] == args.pool, "--pool must match the --init backbone"
        model.load_state_dict(init["model"])
    model.grad_ckpt = not args.no_grad_ckpt
    plan = load_adaptation(args, protocol, model, device) if args.budget_grid else None
    if plan:
        for module in (model.patch, model.agg, model.zero_mlp, *model.blocks[:args.freeze_blocks]):
            module.requires_grad_(False)

    new = {id(p) for p in model.new_parameters()}
    groups = [{"params": [p for p in model.parameters() if id(p) not in new], "lr": args.lr},
              {"params": [p for p in model.parameters() if id(p) in new], "lr": args.lr_new}]
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]
    steps_per_epoch = len(train) // args.accum
    if steps_per_epoch < 1:
        raise ValueError("Not enough training examples for one complete optimizer step")
    total = args.epochs * steps_per_epoch
    name = args.name or ("backbone.pt" if args.masks == "random" else f"backbone_{args.masks}.pt")
    print(f"masks={args.masks} pool={args.pool} {len(train.dataset)} train clips, {total} steps of {args.bs} x {args.accum}, "
          f"saving {out / name}", flush=True)

    gen = torch.Generator().manual_seed(args.seed)
    resume_path = out / (name + ".resume.pt")
    step, start_epoch, start_i = 0, 0, 0
    if args.resume and resume_path.exists():
        validate_protocol(resume_path, protocol)
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        step, start_epoch, start_i = ck["step"], ck["epoch"], ck["i"]
        print(f"resumed at epoch {start_epoch} batch {start_i} (step {step}); the rest of that epoch is drawn from a "
              f"fresh shuffle", flush=True)

    def save_resume(epoch, i):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "step": step,
                    "epoch": epoch, "i": i, "args": vars(args)}, resume_path)

    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        run_loss = run_tok = 0.0
        t_log = time.time()
        first = start_i if epoch == start_epoch else 0
        batches = timed_batches(itertools.islice(train, steps_per_epoch * args.accum - first), "backbone", epoch)
        for i, (clips, y) in enumerate(batches, start=first):
            x, _ = norm(clips)
            y = y.to(device)
            emb = None
            if plan:
                index = int(torch.randint(0, len(plan.grid), (1,), generator=gen))
                with torch.no_grad(), autocast(device, args.amp):
                    emb = model.embed(x)
                    valid = adaptive_mask(plan, args.masks, model, x, emb, index)
            elif args.masks == "random":
                valid = sample_random_masks(len(y), device, gen)
            elif args.masks == "rlt":
                valid = rlt(x, args.tau)
            else:
                valid = uniform(len(y), True, device)
            with autocast(device, args.amp):
                loss = F.cross_entropy(model(x, valid, emb), y, label_smoothing=args.label_smoothing)
            (loss / args.accum).backward()
            run_loss += loss.item()
            run_tok += n_tokens(valid).float().mean().item()
            if (i + 1) % args.accum == 0:
                scale = min(1.0, (step + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * step / total))
                for g, lr in zip(opt.param_groups, base_lrs):
                    g["lr"] = lr * scale
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if device.type == "mps" and step % 50 == 0:
                    torch.mps.empty_cache()  # token counts change every batch; don't let cached buffers pile up
                if step % args.save_every == 0:
                    save_resume(epoch, i + 1)
            if (i + 1) % 100 == 0:
                sync(device)
                print(f"epoch {epoch} step {i + 1}/{len(train)} loss {run_loss / 100:.3f} tokens {run_tok / 100:.0f}/{N_FULL} "
                      f"{100 * args.bs / (time.time() - t_log):.1f} clips/s ({(time.time() - t0) / 60:.1f} min)", flush=True)
                run_loss = run_tok = 0.0
                t_log = time.time()
        res = quick_eval(model, val, norm, device, args.amp)
        print(f"epoch {epoch} {'dev' if args.holdout else 'train'} monitor ({len(val.dataset)} clips): " +
              "  ".join(f"{k} {100 * a:.2f}% @{t:.0f}" for k, (a, t) in res.items()), flush=True)
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, out / name)
        save_resume(epoch + 1, 0)
    resume_path.unlink(missing_ok=True)
    print(f"saved {out / name} ({(time.time() - t0) / 60:.1f} min)")
    log_memory(device)


if __name__ == "__main__":
    main()
