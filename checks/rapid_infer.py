"""Matched CUDA inference for the previous controls, fast dense path and child-first variants."""

from __future__ import annotations

import copy
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import torch
from torch import Tensor
from torch.cuda._utils import _CudaKernel

from splitv import fast_features as features
from splitv import lean_features as lean
from splitv import rapid_embed as emb
from splitv import rapid_pack as packing
from splitv import rapid_policy as policy
from splitv.lean_student import Student
from splitv.packed import Packed, forward_packed
from splitv.video_vit import MixedVideoViT

from . import lean_infer as old
from .lean_data import Spec
from .parallel import DEVICE
from .rapid_fit import folder
from .rapid_train import verify
from .series import read

FAMILIES = ("fine_rlt", "lean", "rapid_rlt", "rapid_full", "sparse", "quota", "quota_full")
CLASSIFIER_GRAPH_BATCHES = (1, 8)
Emb = tuple[Tensor | None, Tensor]
Classifier = Callable[[Packed], Tensor]


class Method(NamedTuple):
    name: str
    index: int
    embed: Callable[[Tensor], Emb]
    select: Callable[[Tensor, Emb], Tensor]
    pack: Callable[[Emb, Tensor], Packed]
    classify: Classifier


class Engine(NamedTuple):
    spec: Spec
    model: MixedVideoViT
    cached: MixedVideoViT
    ref: old.Engine
    student: Student
    weights: emb.Weights
    decisions: policy.Decisions
    ops: packing.Ops
    pool: _CudaKernel
    threshold: _CudaKernel
    prices: list[float]
    quotas: list[policy.Quota]
    full_quotas: list[policy.Quota]


THRESHOLD = r"""
extern "C" __global__ void threshold(const float *diff, double threshold, int n, unsigned char *mask) {
    int i = blockIdx.x*128 + threadIdx.x;
    if (i >= n) return;
    mask[5*i] = 0;
    #pragma unroll
    for (int j=0; j<4; ++j) mask[5*i+j+1] = diff[4*i+j] > (float)threshold;
}
"""


def cache_linear(model: MixedVideoViT) -> MixedVideoViT:
    """Materialize the exact autocast weights once, keeping norm, residuals and pooling in FP32."""
    frozen = copy.deepcopy(model)
    for stage in (*frozen.blocks, frozen.head):
        for module in stage.modules():
            if isinstance(module, torch.nn.Linear):
                module.to(dtype=torch.bfloat16)
    return frozen


@torch.no_grad()
def build(s: Spec) -> Engine:
    verify(s.case, s.seed)
    ref = old.build(s)
    source = folder(s)
    lock = read(source / "locked.json")
    if tuple(lock["taus"]) != s.taus or tuple(lock["fractions"]) != s.fractions:
        raise ValueError(f"Unexpected target grid at {source}")
    student = Student()
    student.load_state_dict(torch.load(source / "student.pt", map_location="cpu", weights_only=True))
    student = student.to(DEVICE).eval().requires_grad_(False)
    quotas, full = ([policy.Quota(**q) for q in lock[key]] for key in ("quota", "quota_full"))
    for values in (quotas, full):
        if [q.tokens for q in values] != [round(f*1568) for f in s.fractions]:
            raise ValueError(f"Budget mismatch at {source}")
    return Engine(s, ref.model, cache_linear(ref.model), ref, student, emb.prepare(ref.model), policy.compile_decisions(),
                  packing.compile_ops(), policy.compile_pool(), torch.cuda._compile_kernel(THRESHOLD,"threshold"),
                  lock["student_prices"], quotas, full)


class Replay(NamedTuple):
    graph: torch.cuda.CUDAGraph
    inputs: tuple[Tensor, ...]
    output: Tensor
    stream: torch.cuda.Stream
    engine: Engine


def capture(e: Engine, inputs: tuple[Tensor, ...], fn: Callable[[], Tensor]) -> Replay:
    """Keep graph pools independent. Randomized trials have no fixed replay order."""
    current = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    side.wait_stream(current)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for _ in range(3):
            fn()
        with torch.cuda.graph(graph, stream=side):
            output = fn()
    current.wait_stream(side)
    return Replay(graph, inputs, output, current, e)


def replay(state: Replay) -> Tensor:
    if torch.cuda.current_stream() != state.stream:
        raise ValueError("Inconsistent CUDA stream for a frozen graph")
    state.graph.replay()
    return state.output


def classifier(state: Replay, packed: Packed) -> Tensor:
    tokens, ell, cover = state.inputs[:3]
    if (tokens.shape != packed.tokens.shape or len(packed.offsets) != len(state.inputs[3])
            or packed.longest * (len(packed.offsets)-1) != len(tokens)):
        raise ValueError("Unexpected fixed-budget classifier input")
    tokens.copy_(packed.tokens)
    ell.copy_(packed.ell)
    cover.copy_(packed.cover)
    return replay(state).clone()


def frozen_classifier(e: Engine, bs: int, n: int) -> Classifier:
    """Only fixed-length methods can reuse one exact attention shape without extra tokens."""
    if bs not in CLASSIFIER_GRAPH_BATCHES:
        return partial(forward_packed, e.cached)
    fixed = Packed(torch.zeros(bs*n,384,device=DEVICE),
                   torch.arange(0,(bs+1)*n,n,device=DEVICE,dtype=torch.int32), n,
                   torch.ones(bs*n,device=DEVICE,dtype=torch.long), torch.ones(bs*n,device=DEVICE))
    state = capture(e, (fixed.tokens,fixed.ell,fixed.cover,fixed.offsets), partial(forward_packed,e.cached,fixed))
    return partial(classifier,state)


def policy_graph(e: Engine, bs: int, fn: Callable[[Tensor, Tensor, Tensor], Tensor]) -> Replay:
    parent = torch.zeros(bs,8,49,384,device=DEVICE)
    cos = torch.zeros(bs,8,49,device=DEVICE)
    diff = torch.zeros(bs,8,49,4,device=DEVICE)
    return capture(e,(parent,cos,diff),lambda: fn(parent,cos,features.log_changes(diff)))


def full_scores(e: Engine, parent: Tensor, cos: Tensor, diff: Tensor) -> Tensor:
    context = features.context(e.model,e.ref.weights,parent)
    logits = lean.simplified_logits(e.ref.teacher, {"parent":context,"cos":cos,"diff":diff})
    return logits.log_softmax(-1)


def dense_score(state: Replay, x: Tensor, inputs: Emb) -> Tensor:
    parent, fine = inputs
    target, cos, diff = state.inputs
    if parent is None or parent.shape != target.shape or not fine.is_contiguous():
        raise ValueError("Full selector needs contiguous positioned embeddings")
    target.copy_(parent)
    state.engine.ref.cos(grid=(cos.numel()//4,1,1),block=(128,1,1),args=[target,fine,cos])
    lean._write_motion(state.engine.ref.motion,x,diff)
    return replay(state)


def child_score(state: Replay, x: Tensor, inputs: Emb) -> Tensor:
    e = state.engine
    avg, disp = policy.features(e.pool,inputs[1],e.weights.coarse_pos)
    parent, cos, diff = state.inputs
    parent.copy_(avg)
    cos.copy_(disp)
    lean._write_motion(e.ref.motion,x,diff)
    return replay(state)


def select(ops: policy.Decisions, score: Callable[[Tensor, Emb], Tensor], price: float,
           q: policy.Quota | None, x: Tensor, inputs: Emb) -> Tensor:
    return policy.decide(ops,score(x,inputs),price,q)


def threshold(e: Engine, tau: float, x: Tensor, inputs: Emb) -> Tensor:
    diff = lean.motion(e.ref.motion,x)
    valid = diff.new_empty((*diff.shape[:3],5),dtype=torch.bool)
    n = len(x)*392
    e.threshold(grid=((n+127)//128,1,1), block=(128,1,1), args=[diff,tau,n,valid])
    return valid


def children(w: emb.Weights, x: Tensor) -> tuple[Tensor, Tensor]:
    return x, emb.raw_fine(w,x)


@torch.no_grad()
def methods(e: Engine, bs: int) -> list[Method]:
    ref = e.ref
    original = lean.prepare(e.model,ref.weights,ref.cos,ref.motion,ref.teacher,bs,lean.simplified)
    old_pack = partial(old.optimized_pack,ref.kernels)
    base = partial(forward_packed,e.model)
    accelerated = partial(forward_packed,e.cached)
    raw = partial(children,e.weights)
    both = partial(emb.both,e.weights)
    fast = partial(packing.dense,e.ops)
    delayed = partial(packing.sparse,e.ops,e.weights)
    rlt_pack = partial(packing.fine_only,e.ops,e.weights)
    rich = partial(dense_score,policy_graph(e,bs,partial(full_scores,e)))
    compact = partial(child_score,policy_graph(e,bs,e.student))
    plan: list[Method] = []
    for i, tau in enumerate(e.spec.taus):
        quota, full = e.quotas[i], e.full_quotas[i]
        classify = frozen_classifier(e,bs,quota.tokens)
        teacher = partial(select,e.decisions,rich,ref.prices[i])
        student = partial(select,e.decisions,compact,e.prices[i])
        plan.extend((
            Method("fine_rlt",i,partial(old.children,e.model),partial(old.fine_rlt,ref.motion,tau),old_pack,base),
            Method("lean",i,e.model.embed,lean.replay(original,ref.prices[i]),old_pack,base),
            Method("rapid_rlt",i,raw,partial(threshold,e,tau),rlt_pack,accelerated),
            Method("rapid_full",i,both,partial(teacher,None),partial(fast,None),accelerated),
            Method("sparse",i,raw,partial(student,None),partial(delayed,None),accelerated),
            Method("quota",i,raw,partial(student,quota),partial(delayed,quota),classify),
            Method("quota_full",i,both,partial(teacher,full),partial(fast,full),classify),
        ))
    return plan
