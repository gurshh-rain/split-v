"""Fit and calibrate the compact policies without reading any final evaluation examples."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from splitv.common import autocast, seed_all
from splitv.fast_features import compile_cosine, cosine, log_changes
from splitv.fast_pack import PackKernels, compile_pack, fast_pack
from splitv.lean_features import compile_motion, motion
from splitv.lean_student import ROUTE_MIN, Student, actions, calibrate
from splitv.packed import forward_packed
from splitv.splitv_policy import SplitVPolicy, actions_to_valid, load_splitv, policy_inputs
from splitv.train_video import load_video_backbone
from splitv.video_data import Normalizer
from splitv.video_tokens import uniform
from splitv.video_vit import MixedVideoViT

from .job import digest
from .lean_data import CASES, Spec, batches, calibration, spec, training
from .lean_gate import CODE, OUT
from .parallel import DEVICE
from .series import completed, read

FIT_N = 2048
REWARD_N = 256
EPOCHS = 14
FIT_CODE = (*CODE, "splitv/lean_student.py", "checks/lean_data.py", "checks/lean_fit.py")


class Examples(NamedTuple):
    parent: Tensor
    cos: Tensor
    diff: Tensor
    teacher: Tensor


def folder(s: Spec) -> Path:
    return OUT / s.case / f"seed{s.seed}"


def teacher_path(s: Spec) -> Path:
    if not s.memory:
        return s.teacher
    path = folder(s) / "memoryless.pt"
    meta = completed(f"lean/{s.case}/seed{s.seed}/memoryless")
    if ("--no-memory" not in meta["argv"] or str(path) not in meta["outputs"]
            or meta["inputs"][str(s.backbone)] != digest(s.backbone)):
        raise ValueError(f"Unexpected memoryless run inputs at {path}")
    return path


def verified() -> list[float]:
    profile = read(OUT / "verified.json")
    if profile["code"] != {p: digest(Path(p)) for p in CODE}:
        raise ValueError("CUDA validation is stale")
    return next(p["coefficients_ms"] for p in profile["profiles"] if p["bs"] == 8)


def teacher_policy(s: Spec) -> SplitVPolicy:
    teacher, depth, _ = load_splitv(teacher_path(s), 384, DEVICE)
    if teacher.memory or depth != 1 or not teacher.reuse or teacher.rho_set:
        raise ValueError(f"Invalid source selector for {s.case}, {s.seed}")
    return teacher.requires_grad_(False)


@torch.no_grad()
def collect(s: Spec, model: MixedVideoViT, teacher: SplitVPolicy) -> tuple[Examples, list[str]]:
    norm, ck, mk = Normalizer(DEVICE), compile_cosine(), compile_motion()
    rows: list[Examples] = []
    ids: list[str] = []
    items = calibration(s) + training(s, FIT_N)
    for frames, _, names in batches(s, items, 16, 4):
        x = norm(frames)[0]
        with autocast(DEVICE, True):
            emb = model.embed(x)
            features = policy_inputs(model, emb, x, 1)
            logits = teacher.parallel_mode(features, 0.)[0].clamp_min(-1.e4)
            parent = emb[0].contiguous()
            diff = log_changes(motion(mk, x))
            if not torch.equal(features["diff"], diff):
                raise ValueError(f"Motion outputs changed on {names}")
            rows.append(Examples(parent, cosine(ck, parent, emb[1]), diff, logits))
        ids.extend(names)
        if len(ids) % 512 == 0:
            print(json.dumps({"fit_cache": len(ids), "planned": len(items)}))
    return Examples(*(torch.cat(x) for x in zip(*rows, strict=True))), ids


def take(data: Examples, idx: Tensor | slice) -> Examples:
    return Examples(*(x[idx] for x in data))


def imitate(pred: Tensor, teacher: Tensor, costs: Tensor, prices: Tensor) -> Tensor:
    shift = prices[:, None, None, None] * costs
    target = teacher - shift
    logp = F.log_softmax(pred - shift, -1)
    soft = F.kl_div(logp, F.softmax(target, -1), reduction="none").sum(-1).mean()
    hard = F.nll_loss(logp.flatten(0, 2), target.argmax(-1).flatten())
    spend = (logp.exp() * costs).sum(-1).mean((1, 2)) / 4
    desired = (F.softmax(target, -1) * costs).sum(-1).mean((1, 2)) / 4
    return soft + 0.2 * hard + 2 * F.mse_loss(spend, desired)


def distill(student: Student, data: Examples, prices: Tensor) -> None:
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.003, weight_decay=0.01)
    for epoch in range(EPOCHS):
        losses: list[Tensor] = []
        for ids in torch.randperm(len(data.parent), device=DEVICE).split(32):
            batch = take(data, ids)
            price = prices[torch.randint(len(prices), (len(ids),), device=DEVICE)]
            high = prices[-2:][torch.randint(2, (len(ids),), device=DEVICE)]
            rich = student(batch.parent, batch.cos, batch.diff)
            cheap = student.cheap(batch.diff)
            fine_target = batch.teacher.index_select(-1, ids.new_tensor([0, 2]))
            cheap_target = cheap.index_select(-1, ids.new_tensor([0, 2]))
            loss = (imitate(rich, batch.teacher, student.cost, price)
                    + imitate(cheap_target, fine_target, student.cost[::2], high))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        print(json.dumps({"distill_epoch": epoch, "mean_loss": float(torch.stack(losses).mean())}))


@torch.no_grad()
def reward(model: MixedVideoViT, ops: PackKernels, emb: tuple[Tensor, Tensor], labels: Tensor,
           samples: Tensor, coeff: Tensor, scale: float) -> Tensor:
    """Pair two sampled masks on each fitting clip, scoring labels, full-model KL and measured cost."""
    with autocast(DEVICE, True):
        ref = forward_packed(model, fast_pack(ops, *emb, uniform(len(labels), True, DEVICE))).float()
        valid = actions_to_valid(samples.flatten(0, 1))
        pred = forward_packed(model, fast_pack(ops, emb[0].repeat_interleave(2, 0),
                                              emb[1].repeat_interleave(2, 0), valid)).float()
    kl = 4 * F.kl_div((pred / 2).log_softmax(-1), (ref / 2).softmax(-1).repeat_interleave(2, 0),
                      reduction="none").sum(-1)
    ce = F.cross_entropy(pred, labels.repeat_interleave(2), reduction="none")
    f = valid.flatten(1).sum(1) / 1568
    latency = coeff[0] + coeff[1] * f + coeff[2] * f.square()
    return (kl + 0.1 * ce + scale * latency).reshape(-1, 2)


def refine(s: Spec, model: MixedVideoViT, student: Student, twin: Student, teacher: SplitVPolicy,
           prices: Tensor, coeff: Tensor) -> None:
    norm, ops = Normalizer(DEVICE), compile_pack()
    ck, mk = compile_cosine(), compile_motion()
    branches = [(net, torch.optim.AdamW(net.parameters(), lr=0.00015), scale)
                for net, scale in ((student, 0.), (twin, 0.15))]
    items = training(s, FIT_N + REWARD_N)[FIT_N:]
    for i, (frames, labels, _) in enumerate(batches(s, items, 8, 0)):
        x = norm(frames)[0]
        with torch.no_grad(), autocast(DEVICE, True):
            emb = model.embed(x)
            parent = emb[0].contiguous()
            cos = cosine(ck, parent, emb[1])
            diff = log_changes(motion(mk, x))
            expert = teacher.parallel_mode(policy_inputs(model, emb, x, 1), 0.)[0].clamp_min(-1.e4)
        budget = i % len(prices)
        mu = prices[budget].expand(len(x))
        u = torch.rand(len(x), 2, 8, 49, 1, device=DEVICE)
        for net, optimizer, scale in branches:
            rich = net(parent, cos, diff)
            cheap = net.cheap(diff)
            logits = cheap if s.fractions[budget] >= ROUTE_MIN else rich
            logp = (logits - mu[:, None, None, None] * net.cost).log_softmax(-1)
            probs = logp.detach().exp().cumsum(-1)
            sampled = (u > probs[:, None, :, :, :2]).sum(-1)
            costs = reward(model, ops, emb, labels.to(DEVICE), sampled, coeff, scale)
            contrast = costs - costs.flip(1)
            chosen = logp[:, None].expand(-1, 2, -1, -1, -1).gather(-1, sampled[..., None])
            pg = (chosen.mean((2, 3, 4)) * contrast).mean()
            fraction = (logp.exp() * net.cost).sum(-1).mean((1, 2)) / 4
            expected_ms = coeff[0] + coeff[1] * fraction + coeff[2] * fraction.square()
            loss = (imitate(rich, expert, net.cost, mu) + pg + scale * expected_ms.mean()
                    + 2 * (fraction.mean() - s.fractions[budget]).square())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if i % 8 == 0:
                print(json.dumps({"reward_batch": i, "index": budget, "latency_weight": scale,
                                  "predicted_ms": float(expected_ms.detach().mean()), "reward_cost": float(costs.mean())}))


@torch.no_grad()
def certify(net: Student, cal: Examples, s: Spec, prices: Tensor) -> dict[str, list[float]]:
    scores = net(cal.parent, cal.cos, cal.diff)
    high = net.cheap(cal.diff)
    mu, achieved = calibrate(scores, net.cost, s.fractions)
    cheap_mu, cheap_frac = calibrate(high, net.cost, s.fractions)
    agree: list[float] = []
    for i, value in enumerate(mu):
        y = actions(cal.teacher, net.cost, prices[i])
        result = actions(scores, net.cost, prices.new_tensor(value))
        agree.append(float((result == y).float().mean()))
    return {"prices": mu, "fractions": achieved, "motion_prices": cheap_mu,
            "motion_fractions": cheap_frac, "rich_agreement": agree}


def train(s: Spec) -> None:
    seed_all(s.seed)
    coeff = verified()
    out = folder(s)
    out.mkdir(exist_ok=True, parents=True)
    model = load_video_backbone(s.backbone, DEVICE)
    teacher = teacher_policy(s)
    data, ids = collect(s, model, teacher)
    cal = take(data, slice(0, 512))
    student = Student().to(DEVICE)
    if s.memory:
        mu, achieved = calibrate(cal.teacher, student.cost, s.fractions)
    else:
        mu = list(s.prices)
        achieved = [float(student.cost[actions(cal.teacher, student.cost, student.cost.new_tensor(m))].mean() / 4)
                    for m in mu]
    prices = student.cost.new_tensor(mu)
    print(json.dumps({"teacher_prices": mu, "teacher_achieved": achieved}))
    distill(student, take(data, slice(512, None)), prices)
    twin = copy.deepcopy(student)
    refine(s, model, student, twin, teacher, prices, prices.new_tensor(coeff))
    student.eval()
    twin.eval()
    grades = {"student": certify(student, cal, s, prices), "aware": certify(twin, cal, s, prices)}
    weights = out / "students.pt"
    with weights.open("xb") as f:
        torch.save({"student": student.state_dict(), "aware": twin.state_dict()}, f)
    sources = [s.backbone, teacher_path(s), weights, OUT / "verified.json", *map(Path, FIT_CODE)]
    result = {"case": s.case, "seed": s.seed, "sha256": {p.as_posix(): digest(p) for p in sources},
              "taus": s.taus, "fractions": s.fractions, "prices": mu, "teacher_achieved": achieved,
              "calibration_ids": ids[:512], "train_ids": ids[512:],
              "reward_ids": [Path(p).stem for p, _ in training(s, FIT_N + REWARD_N)[FIT_N:]],
              "route_min": ROUTE_MIN, "epochs": EPOCHS, "latency_coefficients": coeff, **grades}
    with (out / "locked.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(json.dumps({"trained": s.case, "seed": s.seed, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "grades": grades}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("seed", type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    train(spec(args.case, args.seed))
