"""Construct matched frozen selectors, with no trainable state or label inputs at inference."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor
from torch.cuda._utils import _CudaKernel

from splitv import fast_features as old
from splitv import lean_features as lean
from splitv.fast_pack import PackKernels, compile_pack, fast_pack
from splitv.lean_student import ROUTE_MIN, Student, actions
from splitv.packed import Packed, pack
from splitv.splitv_policy import SplitVPolicy, actions_to_valid
from splitv.train_video import load_video_backbone
from splitv.video_tokens import from_actions, rlt
from splitv.video_vit import MixedVideoViT

from .job import digest
from .lean_data import Spec
from .lean_fit import folder, teacher_policy, verified
from .parallel import DEVICE
from .series import read

Emb = tuple[Tensor | None, Tensor]
Selector = Callable[[Tensor, Emb], Tensor]
FAMILIES = ("rlt", "fine_rlt", "parallel", "lean", "student", "conditional", "aware")


class Method(NamedTuple):
    name: str
    index: int
    embed: Callable[[Tensor], Emb]
    select: Selector
    pack: Callable[[Emb, Tensor], Packed]


class Prices(NamedTuple):
    rich: list[float]
    cheap: list[float]


class Engine(NamedTuple):
    spec: Spec
    model: MixedVideoViT
    teacher: SplitVPolicy
    students: dict[str, Student]
    prices: list[float]
    knobs: dict[str, Prices]
    cos: _CudaKernel
    motion: _CudaKernel
    kernels: PackKernels
    weights: old.Coarse


def build(s: Spec) -> Engine:
    verified()
    root = folder(s)
    record = read(root / "locked.json")
    if (record["case"] != s.case or record["seed"] != s.seed or tuple(record["taus"]) != s.taus
            or tuple(record["fractions"]) != s.fractions or record["route_min"] != ROUTE_MIN):
        raise ValueError(f"Unexpected study configuration in {root}")
    for p, sha in record["sha256"].items():
        if digest(Path(p)) != sha:
            raise ValueError(f"Study inputs changed after fitting: {p}")
    sets = [set(record[key]) for key in ("train_ids", "reward_ids", "calibration_ids")]
    if sum(map(len, sets)) != len(set.union(*sets)):
        raise ValueError(f"Overlapping calibration and training sets for {root}")
    model = load_video_backbone(s.backbone, DEVICE)
    weights = torch.load(root / "students.pt", map_location="cpu", weights_only=True)
    students: dict[str, Student] = {}
    knobs: dict[str, Prices] = {}
    for name in ("student", "aware"):
        net = Student()
        net.load_state_dict(weights[name])
        students[name] = net.to(DEVICE).eval().requires_grad_(False)
        knobs[name] = Prices(record[name]["prices"], record[name]["motion_prices"])
    return Engine(s, model, teacher_policy(s), students, record["prices"], knobs, old.compile_cosine(),
                  lean.compile_motion(), compile_pack(), old.freeze(model))


def baseline_pack(emb: Emb, valid: Tensor) -> Packed:
    if emb[0] is None:
        raise ValueError("Full embedding required by the reference packer")
    return pack(emb[0], emb[1], valid)


def optimized_pack(kernels: PackKernels, emb: Emb, valid: Tensor) -> Packed:
    return fast_pack(kernels, *emb, valid)


def children(model: MixedVideoViT, x: Tensor) -> Emb:
    return None, lean.fine_embed(model, x)


def standard(tau: float, x: Tensor, emb: Emb) -> Tensor:
    return rlt(x, tau)


def fine_rlt(kernel: _CudaKernel, tau: float, x: Tensor, emb: Emb) -> Tensor:
    mask = lean.motion(kernel, x) > tau
    return torch.cat([torch.zeros_like(mask[..., :1]), mask], -1)


class Graph(NamedTuple):
    graph: torch.cuda.CUDAGraph
    parent: Tensor
    cos: Tensor
    score: Tensor
    mu: Tensor
    result: Tensor
    stream: torch.cuda.Stream
    engine: Engine


def capture(engine: Engine, bs: int, predict: Callable[[Tensor, Tensor, Tensor], Tensor], cost: Tensor) -> Graph:
    parent = torch.zeros(bs, 8, 49, 384, device=DEVICE)
    cos = torch.zeros(bs, 8, 49, device=DEVICE)
    score = torch.zeros(bs, 8, 49, 4, device=DEVICE)
    mu = torch.zeros(bs, device=DEVICE)

    def run() -> Tensor:
        logits = predict(parent, cos, old.log_changes(score))
        return actions_to_valid(actions(logits, cost, mu))

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    side.wait_stream(stream)
    with torch.cuda.stream(side):
        for _ in range(3):
            run()
        with torch.cuda.graph(graph, stream=side):
            result = run()
    stream.wait_stream(side)
    return Graph(graph, parent, cos, score, mu, result, stream, engine)


def execute(state: Graph, price: float, x: Tensor) -> Tensor:
    if len(x) != len(state.mu) or torch.cuda.current_stream() != state.stream:
        raise ValueError("Unexpected stream or batch size for student inference")
    lean._write_motion(state.engine.motion, x, state.score)
    state.mu.fill_(price)
    state.graph.replay()
    return state.result.clone()


def rich(state: Graph, price: float, x: Tensor, emb: Emb) -> Tensor:
    parent, fine = emb
    if (parent is None or parent.shape != state.parent.shape or fine.dtype != torch.float32
            or fine.shape != (*parent.shape[:3], 4, 384) or not fine.is_contiguous()
            or parent.device != state.parent.device or fine.device != parent.device):
        raise ValueError("Wrong rich-route embeddings")
    state.parent.copy_(parent)
    state.engine.cos(grid=(state.cos.numel() // 4, 1, 1), block=(128, 1, 1), args=[state.parent, fine, state.cos])
    return execute(state, price, x)


def cheap(state: Graph, price: float, x: Tensor, emb: Emb) -> Tensor:
    return execute(state, price, x)


def cheap_logits(net: Student, parent: Tensor, cos: Tensor, diff: Tensor) -> Tensor:
    return net.cheap(diff)


@torch.no_grad()
def methods(engine: Engine, bs: int) -> list[Method]:
    model, teacher = engine.model, engine.teacher
    original = old.prepare(model, engine.weights, engine.cos, teacher, bs)
    optimized = lean.prepare(model, engine.weights, engine.cos, engine.motion, teacher, bs, lean.simplified)
    fast = partial(optimized_pack, engine.kernels)
    fine = partial(children, model)
    deep = {k: capture(engine, bs, v, v.cost) for k, v in engine.students.items()}
    light = {k: capture(engine, bs, partial(cheap_logits, v), v.cost) for k, v in engine.students.items()}
    plan: list[Method] = []
    for i, tau in enumerate(engine.spec.taus):
        mu = engine.prices[i]
        plan.extend([Method("rlt", i, model.embed, partial(standard, tau), baseline_pack),
                     Method("fine_rlt", i, fine, partial(fine_rlt, engine.motion, tau), fast),
                     Method("parallel", i, model.embed, old.replay(original, mu), baseline_pack),
                     Method("lean", i, model.embed, lean.replay(optimized, mu), fast)])
        for name, key in (("student", "student"), ("conditional", "student"), ("aware", "aware")):
            prices = engine.knobs[key]
            if name != "student" and engine.spec.fractions[i] >= ROUTE_MIN:
                plan.append(Method(name, i, fine, partial(cheap, light[key], prices.cheap[i]), fast))
            else:
                plan.append(Method(name, i, model.embed, partial(rich, deep[key], prices.rich[i]), fast))
    return plan
