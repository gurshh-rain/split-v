"""Budget routing, exact-size transformer replay and matched inference controls on the RTX 5070."""

from __future__ import annotations

import hashlib
import json
from functools import partial
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor
from torch.cuda._utils import _CudaKernel

from splitv import lean_features as lean
from splitv import rapid_pack as packing
from splitv import rapid_policy as policy
from splitv.fast_features import log_changes
from splitv.lean_student import Student
from splitv.packed import Packed, forward_packed
from splitv.video_vit import MixedVideoViT

from . import flux_pack
from .batch64_series import verify_sources
from .flux_fit import BASE, dest, motion_score
from .flux_transform import NORM, fused
from .job import digest
from .lean_data import Spec
from .lean_infer import optimized_pack
from .parallel import DEVICE
from .rapid_infer import (Classifier, Emb, Engine, Method, build as original, child_score, children,
                          frozen_classifier, policy_graph, select, threshold)
from .series import read


class Rule(NamedTuple):
    log_tau: float
    cut: int
    low: policy.Quota
    high: policy.Quota
    price: float


class Runner(NamedTuple):
    e: Engine
    model: MixedVideoViT
    student: Student
    ops: flux_pack.Ops
    norm: _CudaKernel
    rules: tuple[Rule,...]


class ReplayBank(NamedTuple):
    inputs: Packed
    outputs: Tensor
    graphs: tuple[torch.cuda.CUDAGraph,...]
    stream: torch.cuda.Stream
    rule: Rule


class Route(NamedTuple):
    runner: Runner
    inputs: tuple[Tensor,Tensor,Tensor]
    menu: Tensor
    graph: torch.cuda.CUDAGraph
    plan: flux_pack.Plan
    high: Tensor
    rule: Rule
    stream: torch.cuda.Stream


def signature(s: Spec) -> str:
    verify_sources()
    src = [Path("checks")/f"flux_{name}.py" for name in ("fit","infer","transform","pack","eval")]
    src.extend([dest(s)/"locked.json",BASE/"design.json",BASE/"dispatch.json",BASE/"profile.json"])
    return hashlib.sha256(json.dumps({p.as_posix():digest(p) for p in src},sort_keys=True).encode()).hexdigest()


@torch.no_grad()
def build(s: Spec) -> Runner:
    src = dest(s)
    frozen = read(src/"locked.json")
    for path,key in frozen["sha256"].items():
        if digest(Path(path))!=key:
            raise ValueError(f"Changed latency training source at {path}")
    if (frozen["case"]!=s.case or frozen["seed"]!=s.seed or tuple(frozen["taus"])!=s.taus
            or tuple(frozen["fractions"])!=s.fractions):
        raise ValueError(f"Wrong quota grid in {src}")
    engine = original(s)
    net = Student()
    net.load_state_dict(torch.load(src/"student.pt",map_location="cpu",weights_only=True))
    methods_by_target = tuple(Rule(t,c,policy.Quota(**a),policy.Quota(**b),p)
                              for t,c,(a,b),p in zip(frozen["log_tau"],frozen["cuts"],frozen["buckets"],
                                                      frozen["prices"],strict=True))
    return Runner(engine,engine.model,net.to(DEVICE).eval().requires_grad_(False),flux_pack.compile_ops(),
                  torch.cuda._compile_kernel(NORM,"residual384"),methods_by_target)


def graph_bank(rule: Rule, bs: int, classify: Classifier, classes: int) -> ReplayBank:
    """One graph per possible total. Sequences remain independent and no padding reaches attention.

    All graph inputs, parameters and the output buffer live outside the scratch pool.
    Graphs have no data dependencies, execute serially on one stream, and return cloned logits.
    """
    current = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    pool = torch.cuda.graph_pool_handle()
    capacity = bs*rule.high.tokens
    batch = Packed(torch.zeros(capacity,384,device=DEVICE),torch.zeros(bs+1,dtype=torch.int32,device=DEVICE),
                   rule.high.tokens,torch.ones(capacity,dtype=torch.long,device=DEVICE),torch.ones(capacity,device=DEVICE))
    out = torch.empty(bs,classes,dtype=torch.bfloat16,device=DEVICE)
    side.wait_stream(current)
    graphs: list[torch.cuda.CUDAGraph] = []
    with torch.cuda.stream(side),torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
        for large in range(bs,-1,-1):
            size = large*rule.high.tokens+(bs-large)*rule.low.tokens
            lengths = [rule.high.tokens]*large+[rule.low.tokens]*(bs-large)
            batch.offsets[1:].copy_(torch.tensor(lengths,dtype=torch.int32,device=DEVICE).cumsum(0,dtype=torch.int32))
            x = Packed(batch.tokens[:size],batch.offsets,max(lengths),batch.ell[:size],batch.cover[:size])
            if large==bs:
                for _ in range(3):
                    out.copy_(classify(x))
            g = torch.cuda.CUDAGraph()
            g.capture_begin(pool=pool)
            out.copy_(classify(x))
            g.capture_end()
            graphs.append(g)
    current.wait_stream(side)
    return ReplayBank(batch,out,tuple(reversed(graphs)),current,rule)


def replay(bank: ReplayBank, batch: Packed) -> Tensor:
    n = len(batch.tokens)
    b = len(batch.offsets)-1
    q = bank.rule
    large,rem = divmod(n-b*q.low.tokens,q.high.tokens-q.low.tokens)
    if (torch.cuda.current_stream()!=bank.stream or b+1!=len(bank.graphs) or not 0<=large<=b or rem
            or batch.longest!=(q.high.tokens if large else q.low.tokens)):
        raise ValueError(f"Unknown classifier shape for {b} clips with {n} tokens")
    bank.inputs.tokens[:n].copy_(batch.tokens)
    bank.inputs.ell[:n].copy_(batch.ell)
    bank.inputs.cover[:n].copy_(batch.cover)
    bank.inputs.offsets.copy_(batch.offsets)
    bank.graphs[large].replay()
    return bank.outputs.clone()


def choices(rule: Rule, diff: Tensor, menu: Tensor) -> tuple[Tensor,Tensor]:
    high = motion_score(diff,rule.log_tau)>rule.cut
    return menu.index_select(0,high.int()),high.sum(dtype=torch.int32)


def make_route(r: Runner, bs: int, rule: Rule, policy_net: Student, price: float) -> Route:
    avg = torch.zeros(bs,8,49,384,device=DEVICE)
    spread = torch.zeros(bs,8,49,device=DEVICE)
    motion = torch.zeros(bs,8,49,4,device=DEVICE)
    menu = torch.tensor([list(rule.low),list(rule.high)],device=DEVICE,dtype=torch.int32)
    current = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    side.wait_stream(current)
    g = torch.cuda.CUDAGraph()

    def compute() -> tuple[flux_pack.Plan,Tensor]:
        diff = log_changes(motion)
        selected,n = choices(rule,diff,menu)
        scores = policy_net(avg,spread,diff)
        return flux_pack.route(r.ops,scores,selected,price),n

    with torch.cuda.stream(side),torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
        for _ in range(3):
            compute()
        g.capture_begin()
        plan,high = compute()
        g.capture_end()
    current.wait_stream(side)
    # Replay dereferences this quota table at its original device address.
    return Route(r,(avg,spread,motion),menu,g,plan,high,rule,current)


def route(state: Route, x: Tensor, inputs: Emb) -> Tensor:
    if state.stream!=torch.cuda.current_stream() or len(x)!=len(state.plan.valid):
        raise ValueError("Unexpected batch or stream during policy replay")
    e = state.runner.e
    a,d = policy.features(e.pool,inputs[1],e.weights.coarse_pos)
    state.inputs[0].copy_(a)
    state.inputs[1].copy_(d)
    lean._write_motion(e.ref.motion,x,state.inputs[2])
    state.graph.replay()
    return state.plan.valid.clone()


def pack_selected(state: Route, inputs: Emb, valid: Tensor) -> Packed:
    """Consume the immediately preceding routing result on its capture stream."""
    if state.stream!=torch.cuda.current_stream() or valid.shape!=state.plan.valid.shape:
        raise ValueError("Changed routing stream or batch")
    n = int(state.high.item())
    m = len(valid)-n
    a,b = state.rule.low,state.rule.high
    return flux_pack.emit(state.runner.ops,state.runner.e.weights,inputs[0],inputs[1],state.plan,
                          m*a.tokens+n*b.tokens,m*a.parents+n*b.parents,b.tokens if n else a.tokens)


def controls(r: Runner, bs: int, index: int) -> list[Method]:
    e = r.e
    ref = e.ref
    raw = partial(children,e.weights)
    standard = partial(forward_packed,e.cached)
    rlt = Method("rapid_rlt",index,raw,partial(threshold,e,e.spec.taus[index]),
                 partial(packing.fine_only,e.ops,e.weights),standard)
    lean_state = lean.prepare(e.model,ref.weights,ref.cos,ref.motion,ref.teacher,bs,lean.simplified)
    prior = Method("lean",index,e.model.embed,lean.replay(lean_state,ref.prices[index]),
                   partial(optimized_pack,ref.kernels),partial(forward_packed,e.model))
    q = e.quotas[index]
    score = partial(child_score,policy_graph(e,bs,e.student))
    budget = Method("quota",index,raw,partial(select,e.decisions,score,e.prices[index],q),
                    partial(packing.sparse,e.ops,e.weights,q),frozen_classifier(e,bs,q.tokens))
    return [rlt,rlt._replace(name="fused_rlt",classify=partial(fused,r.norm,e.cached)),prior,budget]


def candidates(r: Runner, bs: int, index: int, classify: Classifier) -> list[Method]:
    rule = r.rules[index]
    variants = (("adaptive",r.e.student,r.e.prices[index]),("flux",r.student,rule.price))
    options: list[Method] = []
    for name,net,price in variants:
        state = make_route(r,bs,rule,net,price)
        options.append(Method(name,index,partial(children,r.e.weights),partial(route,state),
                              partial(pack_selected,state),classify))
    return options


@torch.no_grad()
def methods(runner: Runner, bs: int, index: int) -> list[Method]:
    dispatch = read(BASE/"dispatch.json")
    classify = (partial(fused,runner.norm,runner.e.cached) if bs in dispatch["fused"]
                else partial(forward_packed,runner.e.cached))
    if bs in dispatch["graphs"]:
        bank = graph_bank(runner.rules[index],bs,classify,runner.model.head.out_features)
        classify = partial(replay,bank)
    return controls(runner,bs,index)+candidates(runner,bs,index,classify)
