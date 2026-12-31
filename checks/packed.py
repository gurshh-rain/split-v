"""Parity and cross-clip isolation tests on real fitting clips before CUDA timing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor

from splitv.common import autocast, log_memory, seed_all
from splitv.packed import Packed, forward_packed, pack
from splitv.splitv_policy import actions_to_valid, load_splitv, policy_inputs
from splitv.study_data import centre_loader, checkpoint_protocol, partitions, subset
from splitv.train_video import load_video_backbone
from splitv.video_data import Normalizer
from splitv.video_tokens import random_mixed, rlt, uniform
from splitv.video_vit import N_FULL, MixedVideoViT


def compare(model: MixedVideoViT, emb: tuple[Tensor, Tensor], mask: Tensor, tolerance: float) -> dict:
    padded = model.assemble(*emb, mask)
    batch: Packed = pack(*emb, mask)
    for ref, observed in ((padded[0], batch.tokens), (padded[2], batch.ell), (padded[3], batch.cover)):
        torch.testing.assert_close(ref[padded[1]], observed, atol=0, rtol=0)
    expected: Tensor = mask.flatten(1).sum(1).int()
    torch.testing.assert_close(batch.offsets.diff(), expected, atol=0, rtol=0)
    torch.testing.assert_close(padded[3].sum(1), torch.full_like(expected.float(), N_FULL))
    ref_logits: Tensor = model.forward_tokens(*padded).float()
    logits: Tensor = forward_packed(model, batch).float()
    torch.testing.assert_close(logits, ref_logits, atol=tolerance, rtol=0)
    # A large change in one segment must have zero effect on every other segment, including adjacent ones.
    edges: list[int] = batch.offsets.tolist()
    for i, (start, stop) in enumerate(zip(edges, edges[1:])):
        changed: Tensor = batch.tokens.clone()
        changed[start:stop] = torch.randn_like(changed[start:stop]) * 8
        other: Tensor = forward_packed(model, batch._replace(tokens=changed)).float()
        keep: Tensor = torch.arange(len(mask), device=mask.device) != i
        torch.testing.assert_close(logits[keep], other[keep], atol=0, rtol=0)
        if torch.equal(logits[i], other[i]):
            raise AssertionError(f"Perturbation failed to change segment {i}")
    return {"lengths": expected.tolist(), "max_error": float((ref_logits - logits).abs().max()),
            "mean_error": float((ref_logits - logits).abs().mean()),
            "changed_top1": int((ref_logits.argmax(1) != logits.argmax(1)).sum()),
            "cross_clip_max": 0.0, "perturbations": len(mask)}


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--backbone", required=True, type=Path)
    ap.add_argument("--policy", required=True, type=Path)
    args = ap.parse_args()
    device = torch.device("cuda")
    seed_all(0)
    model = load_video_backbone(args.backbone, device)
    policy, blocks, _ = load_splitv(args.policy, model.dim, device)
    protocol = checkpoint_protocol(args.backbone)
    train, _ = partitions(Path("data"), protocol)
    clips, _ = next(iter(centre_loader(subset(train, 6), protocol, 6, 0)))
    x, _ = Normalizer(device)(clips)
    report: dict = {}
    for precision, tol in (("fp32", 0.0001), ("bf16", 0.125)):
        with autocast(device, precision == "bf16"):
            emb = model.embed(x)
            inp = policy_inputs(model, emb, x, blocks)
            acts = policy(inp, mode="mode", mu=0.)[1]
            mixed: Tensor = torch.cat([random_mixed(1, k, j, device) for k, j in
                                      ((0, 49), (1, 36), (17, 20), (33, 5), (46, 1), (49, 0))])
            masks = {"full": uniform(len(x), True, device), "mixed": mixed, "rlt04": rlt(x, 0.4),
                     "rlt08": rlt(x, 0.8), "splitv": actions_to_valid(acts)}
            for name, mask in masks.items():
                result: dict = compare(model, emb, mask, tol)
                report[f"{precision}/{name}"] = result
                print(json.dumps({"precision": precision, "method": name, **result}), flush=True)
    if any(r["changed_top1"] for r in report.values()):
        raise AssertionError("Inspect top-1 differences before benchmarking")
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    log_memory(device)


if __name__ == "__main__":
    main()
