"""Phase 6: where the time goes per clip, stage by stage, for all tokens, RLT and SPLIT-V at matched budgets.

    python -m splitv.time_breakdown --amp --limit 512 --bs 8

Stages, each closed by a device sync so it is timed on its own:
  embed       patch embedding of the fine tubelets and the coarse regions (the same for every method)
  select      the method's decision: nothing (all tokens), RLT's pixel-difference test, or SPLIT-V's coarse pass
              (1 ViT block per slot over 49 coarse tokens) + cosine/pixel features + the 8-step policy walk
  assemble    gathering the kept tokens into a padded batch (run lengths and coverage included)
  transformer the 12 blocks, pooling and head

SPLIT-V's budgets reuse the cost knob calibrated on training clips in an earlier evaluation (--mu-from, default
eval_phase4_seeds.json); RLT's come from its thresholds. Batches are padded to their longest clip, as in every other
timing in this project (MPS has no variable-length attention). The first --warmup batches are not counted. Run it on an
idle machine: anything else on the GPU inflates every stage.
Writes <out>/timing_breakdown.json.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from .common import autocast, pick_device, sync
from .splitv_policy import actions_to_valid, load_splitv, policy_inputs
from .train_video import load_video_backbone
from .video_data import Normalizer, ucf101_loader
from .video_tokens import n_tokens, rlt, uniform

STAGES = ("embed", "select", "assemble", "transformer")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/phase2_ucf101")
    ap.add_argument("--splitv", default="splitv_rho0.4_kl", help="SPLIT-V checkpoint stem in --out")
    ap.add_argument("--mu-from", default="eval_phase4_seeds.json")
    ap.add_argument("--pairs", nargs="*", default=["0.4:0.3698", "0.8:0.2285"],
                    help="RLT tau : SPLIT-V budget fraction calibrated to that tau's token count")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=512)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    out = Path(args.out)
    if (out / "timing_breakdown.json").exists():
        ap.error("A timing record exists. Use splitv.cuda_benchmark with a fresh --output for CUDA runs.")
    model = load_video_backbone(str(out / "backbone.pt"), device)
    margs = torch.load(out / "backbone.pt", map_location="cpu", weights_only=False)["args"]
    if margs.get("holdout") or margs.get("dataset", "ucf101") != "ucf101":
        ap.error("This historical timing protocol requires the original UCF101 backbone")
    loader = ucf101_loader(args.data, False, args.bs, args.workers, margs["split"], margs["stride"], args.limit)
    pol, fb, _ = load_splitv(out / f"{args.splitv}.pt", model.dim, device)
    mus = json.loads((out / args.mu_from).read_text())["splitv_mu"][args.splitv]
    norm = Normalizer(device)

    def splitv_select(mu):
        def f(x, emb):
            return actions_to_valid(pol(policy_inputs(model, emb, x, fb), mode="mode", mu=mu)[1])
        return f

    methods = {"all tokens": lambda x, emb: uniform(len(x), True, x.device)}
    for pair in args.pairs:
        tau, frac = pair.split(":")
        methods[f"RLT tau{tau}"] = lambda x, emb, t=float(tau): rlt(x, t)
        methods[f"SPLIT-V @{frac}"] = splitv_select(mus[frac])

    secs = {m: defaultdict(float) for m in methods}
    stats = {m: defaultdict(float) for m in methods}
    n_clips, t0 = 0, time.time()
    for bi, (clips, y) in enumerate(loader):
        x, _ = norm(clips)
        y = y.to(device)
        count = bi >= args.warmup
        for name, select in methods.items():
            with autocast(device, args.amp):
                sync(device); t = time.perf_counter()
                emb = model.embed(x)
                sync(device); t1 = time.perf_counter()
                v = select(x, emb)
                sync(device); t2 = time.perf_counter()
                toks = model.assemble(*emb, v)
                sync(device); t3 = time.perf_counter()
                pred = model.forward_tokens(*toks).argmax(1)
                sync(device); t4 = time.perf_counter()
            if count:
                for s, dt in zip(STAGES, (t1 - t, t2 - t1, t3 - t2, t4 - t3)):
                    secs[name][s] += dt
                stats[name]["tokens"] += n_tokens(v).float().sum().item()
                stats[name]["padded"] += toks[0].shape[1] * len(x)
                stats[name]["correct"] += (pred == y).sum().item()
        if count:
            n_clips += len(x)
        if (bi + 1) % 10 == 0:
            print(f"  {(bi + 1) * args.bs} clips ({(time.time() - t0) / 60:.1f} min)", flush=True)

    res = {"device": str(device), "amp": args.amp, "bs": args.bs, "n_clips": n_clips, "splitv": args.splitv,
           "methods": {}}
    print(f"\n{n_clips} timed clips, batch {args.bs}, {device}, ms per clip")
    print(f"{'method':18s} {'tokens':>7s} {'padded':>7s} " + " ".join(f"{s:>11s}" for s in STAGES)
          + f" {'total':>8s} {'acc':>6s}")
    for name in methods:
        ms = {s: 1000 * secs[name][s] / n_clips for s in STAGES}
        r = {"ms": ms, "total_ms": sum(ms.values()), "tokens": stats[name]["tokens"] / n_clips,
             "padded_tokens": stats[name]["padded"] / n_clips, "acc": stats[name]["correct"] / n_clips}
        res["methods"][name] = r
        print(f"{name:18s} {r['tokens']:7.0f} {r['padded_tokens']:7.0f} " + " ".join(f"{ms[s]:11.2f}" for s in STAGES)
              + f" {r['total_ms']:8.2f} {100 * r['acc']:6.2f}")
    path = out / "timing_breakdown.json"
    path.write_text(json.dumps(res, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
