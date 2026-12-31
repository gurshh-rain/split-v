"""Fit the child-first policy and lock its prices and region counts on training clips only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from splitv import rapid_embed as emb
from splitv import rapid_policy as policy
from splitv.common import autocast, seed_all
from splitv.fast_features import log_changes
from splitv.lean_features import compile_motion, motion
from splitv.lean_student import Student, actions, calibrate
from splitv.splitv_policy import SplitVPolicy, policy_inputs
from splitv.train_video import load_video_backbone
from splitv.video_data import Normalizer
from splitv.video_vit import MixedVideoViT

from .job import ROOT, digest
from .lean_data import CASES, Spec, batches, calibration, spec, training
from .lean_fit import Examples, folder as prior, imitate, take, teacher_path, teacher_policy
from .parallel import DEVICE
from .series import SEEDS, completed, read

OUT = ROOT / "rapid"
EPOCHS = 24
RESERVE = 128


class Fit(NamedTuple):
    train: Examples
    cal: Examples
    validation: Examples
    ids: list[str]


def folder(s: Spec) -> Path:
    return OUT / s.case / f"seed{s.seed}"


def count(s: Spec) -> int:
    return 2816 if s.protocol.corpus == "hmdb51" else 4096


@torch.no_grad()
def cache(s: Spec, model: MixedVideoViT, teacher: SplitVPolicy) -> Fit:
    """Pair the exact memoryless target with child-only features from the new projection."""
    weights, pool, mk = emb.prepare(model), policy.compile_pool(), compile_motion()
    n = count(s)
    items = calibration(s) + training(s, n + RESERVE)
    norm = Normalizer(DEVICE)
    rows: list[Examples] = []
    ids: list[str] = []
    for clips, _, names in batches(s, items, 16, 4):
        x = norm(clips)[0]
        with autocast(DEVICE, True):
            inp = policy_inputs(model, model.embed(x), x, 1)
            logits = teacher.parallel_mode(inp, 0.)[0].clamp_min(-1.e4)
            diff = log_changes(motion(mk, x))
            if not torch.equal(diff, inp["diff"]):
                raise ValueError(f"Motion differs at {names}")
            child, spread = policy.features(pool, emb.raw_fine(weights, x), weights.coarse_pos)
        rows.append(Examples(child, spread, diff, logits))
        ids.extend(names)
        if len(ids) % 512 == 0:
            print(json.dumps({"collected": len(ids), "total": len(items)}))
    if len(set(ids)) != len(items):
        raise ValueError(f"Invalid set of fitting and calibration IDs for {s.case}")
    data = Examples(*(torch.cat(p) for p in zip(*rows, strict=True)))
    return Fit(take(data, slice(512, 512 + n)), take(data, slice(0, 512)),
               take(data, slice(512 + n, None)), ids)


def fit(student: Student, data: Examples, prices: Tensor) -> None:
    """Supervise both margin ordering and expected cost at randomly paired training budgets."""
    opt = torch.optim.AdamW(student.parameters(), lr=0.003, weight_decay=0.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00012)
    for epoch in range(EPOCHS):
        losses: list[Tensor] = []
        for ids in torch.randperm(len(data.parent), device=DEVICE).split(32):
            v = take(data, ids)
            pred = student(v.parent, v.cos, v.diff)
            price = prices[torch.randint(len(prices), (len(ids),), device=DEVICE)]
            # Margins between COARSE and its two alternatives determine changes at nearby prices.
            reuse = F.smooth_l1_loss((pred[...,0]-pred[...,1])[:,1:],
                                     (v.teacher[...,0]-v.teacher[...,1])[:,1:], beta=0.25)
            split = F.smooth_l1_loss(pred[...,2]-pred[...,1], v.teacher[...,2]-v.teacher[...,1], beta=0.25)
            loss = imitate(pred, v.teacher, student.cost, price) + .08 * (reuse + split)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        schedule.step()
        print(json.dumps({"epoch": epoch+1, "loss": float(torch.stack(losses).mean())}))


@torch.no_grad()
def settings(s: Spec, data: Fit, net: Student, prices: Tensor) -> dict[str, object]:
    c, v = data.cal, data.validation
    logits = net(c.parent, c.cos, c.diff)
    mu, achieved = calibrate(logits, net.cost, s.fractions)
    validation = net(v.parent, v.cos, v.diff)
    student_counts: list[dict[str, int]] = []
    teacher_counts: list[dict[str, int]] = []
    held: list[float] = []
    for i, value in enumerate(mu):
        chosen = actions(logits, net.cost, logits.new_tensor(value))
        exact = actions(c.teacher.log_softmax(-1), net.cost, prices[i])
        for mask, counts in ((chosen, student_counts), (exact, teacher_counts)):
            splits = float((mask == 2).sum((1,2)).float().mean())
            counts.append(policy.allocation(s.fractions[i], splits)._asdict())
        y = actions(v.teacher.log_softmax(-1), net.cost, prices[i])
        p = actions(validation, net.cost, logits.new_tensor(value))
        held.append(float((y == p).float().mean()))
    return {"prices": prices.tolist(), "student_prices": mu, "student_achieved": achieved,
            "quota": student_counts, "quota_full": teacher_counts, "training_validation_agreement": held}


def run(s: Spec) -> None:
    completed("rapid/probe1")
    old = prior(s) / "locked.json"
    lock = read(old)
    for file, sha in lock["sha256"].items():
        if digest(Path(file)) != sha:
            raise ValueError(f"Input changed since the previous study at {file}")
    seed_all(s.seed)
    out = folder(s)
    out.mkdir(exist_ok=True, parents=True)
    model = load_video_backbone(s.backbone, DEVICE)
    data = cache(s, model, teacher_policy(s))
    if data.ids[:512] != lock["calibration_ids"]:
        raise ValueError("Training calibration IDs differ from the locked teacher calibration")
    student = Student().to(DEVICE)
    prices = student.cost.new_tensor(lock["prices"])
    fit(student, data.train, prices)
    config = settings(s, data, student.eval(), prices)
    path = out / "student.pt"
    with path.open("xb") as stream:
        torch.save(student.state_dict(), stream)
    sources = [old, s.backbone, teacher_path(s), path, Path("checks/rapid_fit.py"),
               Path("splitv/rapid_policy.py"), Path("splitv/rapid_embed.py"), Path("splitv/lean_student.py"),
               Path("checks/lean_data.py"), Path("checks/lean_fit.py")]
    result = {"case": s.case, "seed": s.seed, "sha256": {p.as_posix(): digest(p) for p in sources},
              "taus": s.taus, "fractions": s.fractions, "calibration_ids": data.ids[:512],
              "train_ids": data.ids[512:-RESERVE], "validation_ids": data.ids[-RESERVE:],
              "epochs": EPOCHS, **config}
    with (out / "locked.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
    print(json.dumps({"peak_allocated_bytes": torch.cuda.max_memory_allocated(), "fit": s.case, **config}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    run(spec(args.case, args.seed))
