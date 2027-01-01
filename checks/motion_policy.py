"""Training-calibrated third quota and fixed-cost coverage alternatives for the frozen student."""
from __future__ import annotations

from functools import partial
from typing import NamedTuple

import torch
from torch import Tensor

from splitv import rapid_pack
from splitv.fast_features import log_changes
from splitv.packed import Packed, forward_packed
from splitv.rapid_policy import Quota, allocation
from . import flux_infer, flux_pack
from .flux_infer import Route, Rule, Runner
from .flux_transform import fused
from .motion_cache import ROOT
from .motion_features import Bounds, foreground, quiet, signals
from .parallel import DEVICE
from .rapid_infer import Classifier, Emb, Method, children, frozen_classifier, threshold
from .series import read


class Menu(NamedTuple):
    trim: Quota
    low: Quota
    high: Quota
    active: Quota


def menu(rule: Rule, trim: str, moving: str) -> Menu:
    """All tiers obey the original upper bound. Active and high have identical cost."""
    lo,hi = rule.low,rule.high
    ratio = {"base":1., "coarse":.80, "reuse":.80, "mild":.90}[trim]
    n = round(lo.tokens*ratio)
    target = (n-lo.active)/3 if trim=="coarse" else ratio*lo.split
    small = allocation(n/1568,target)
    offset = {"base":0,"cover":-10,"detail":10}[moving]
    return Menu(small,lo,hi,allocation(hi.tokens/1568,hi.split+offset))


def tier(raw: Tensor, diff: Tensor, rule: Rule, cuts: Bounds) -> Tensor:
    """Keep both original branches unless the lower one overspends or the upper sees broad motion."""
    changed = (diff[:,1:]>rule.log_tau).sum((1,3),dtype=torch.int32)
    n = changed.sum(1,dtype=torch.int32)
    upper = n+4*changed.amax(1)>rule.cut
    x = signals(raw)
    trim = quiet(x,cuts)&(196+n<=round(.8*rule.low.tokens))
    return torch.where(upper,2+(x.total>=cuts.busy).int(),1-trim.int())


def frozen(r: Runner, index: int) -> tuple[Bounds,Menu]:
    case = r.e.spec.case
    locked = read(ROOT/"locked.json")["cases"][case]
    return Bounds(*locked["bounds"]),menu(r.rules[index],locked["trim"][index],locked["moving"])


def guarded(raw: Tensor, diff: Tensor, rule: Rule, cuts: Bounds) -> Tensor:
    rows = tier(raw,diff,rule,cuts)
    return torch.where((rows==0)&foreground(raw),1,rows)


def capture(r: Runner, bs: int, index: int) -> tuple[Route,Menu]:
    """Capture the unchanged policy and packer with a guarded per-clip quota lookup."""
    if not 1<=bs<=64:
        raise ValueError(f"Unsupported motion batch {bs}")
    rule = r.rules[index]
    bounds,options = frozen(r,index)
    ranking = read(ROOT/"locked.json")["cases"][r.e.spec.case]["ranking"]
    table = torch.tensor(options,device=DEVICE,dtype=torch.int32)
    avg = torch.zeros(bs,8,49,384,device=DEVICE)
    spread = torch.zeros(bs,8,49,device=DEVICE)
    raw = torch.zeros(bs,8,49,4,device=DEVICE)
    side = torch.cuda.Stream()
    current = torch.cuda.current_stream()
    side.wait_stream(current)
    graph = torch.cuda.CUDAGraph()

    def compute() -> tuple[flux_pack.Plan,Tensor]:
        diff = log_changes(raw)
        rows = guarded(raw,diff,rule,bounds)
        choices = table.index_select(0,rows)
        logits = priority(r.student(avg,spread,diff),diff,rows,rule,ranking)
        # Four seven-bit counters fit in one word. At most 64 clips increment each field.
        word = torch.bitwise_left_shift(1,7*rows).sum(dtype=torch.int32)
        return flux_pack.route(r.ops,logits,choices,rule.price),word

    with torch.cuda.stream(side),torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
        for _ in range(3):
            compute()
        with torch.cuda.graph(graph,stream=side):
            plan,word = compute()
    current.wait_stream(side)
    return Route(r,(avg,spread,raw),table,graph,plan,word,rule,current),options


def pack(state: Route, options: Menu, inputs: Emb, valid: Tensor) -> Packed:
    if state.stream!=torch.cuda.current_stream() or valid.shape!=state.plan.valid.shape:
        raise ValueError("Mismatched quota capture and packing context")
    word = int(state.high.item())
    a,b,c,d = word&127,(word>>7)&127,(word>>14)&127,word>>21
    if a+b+c+d!=len(valid):
        raise ValueError(f"Invalid route counts {word} for batch {len(valid)}")
    small,low,high,busy = options
    n = a*small.tokens+b*low.tokens+(c+d)*high.tokens
    p = a*small.parents+b*low.parents+c*high.parents+d*busy.parents
    k = high.tokens if c+d else low.tokens if b else small.tokens
    return flux_pack.emit(state.runner.ops,state.runner.e.weights,inputs[0],inputs[1],state.plan,n,p,k)


def single(extra: Classifier, regular: Classifier, size: int, batch: Packed) -> Tensor:
    return extra(batch) if batch.longest==size else regular(batch)


def candidate(r: Runner, bs: int, index: int) -> Method:
    """Use exact singleton replay and the existing eager fused transformer on B64."""
    rule = r.rules[index]
    _,options = frozen(r,index)
    ranking = read(ROOT/"locked.json")["cases"][r.e.spec.case]["ranking"]
    classify: Classifier = partial(fused,r.norm,r.e.cached) if bs==64 else partial(forward_packed,r.e.cached)
    if bs==1:
        bank = flux_infer.graph_bank(rule,bs,classify,r.model.head.out_features)
        classify = partial(flux_infer.replay,bank)
        if options.trim!=options.low:
            extra = frozen_classifier(r.e,1,options.trim.tokens)
            classify = partial(single,extra,classify,options.trim.tokens)
    if options.trim==options.low and options.active==options.high and ranking=="base":
        state = flux_infer.make_route(r,bs,rule,r.student,rule.price)
        return Method("candidate",index,partial(children,r.e.weights),partial(flux_infer.route,state),
                      partial(flux_infer.pack_selected,state),classify)
    state,options = capture(r,bs,index)
    return Method("candidate",index,partial(children,r.e.weights),partial(flux_infer.route,state),
                  partial(pack,state,options),classify)


@torch.no_grad()
def comparison(r: Runner, bs: int, index: int) -> list[Method]:
    if bs not in (1,64):
        raise ValueError(f"Unknown comparison batch {bs}")
    e = r.e
    classify = partial(fused,r.norm,e.cached) if bs==64 else partial(forward_packed,e.cached)
    rlt = Method("fused_rlt" if bs==64 else "rapid_rlt",index,partial(children,e.weights),
                 partial(threshold,e,e.spec.taus[index]),partial(rapid_pack.fine_only,e.ops,e.weights),classify)
    rule = r.rules[index]
    bank = flux_infer.graph_bank(rule,bs,classify,r.model.head.out_features)
    original = flux_infer.make_route(r,bs,rule,r.student,rule.price)
    flux = Method("flux",index,rlt.embed,partial(flux_infer.route,original),
                  partial(flux_infer.pack_selected,original),partial(flux_infer.replay,bank))
    return [rlt,flux,candidate(r,bs,index)]


def priority(logits: Tensor, diff: Tensor, rows: Tensor, rule: Rule, kind: str) -> Tensor:
    """Penalize stale regions in ranking only on the high, broad-motion route."""
    if kind=="base":
        return logits
    strong = (diff>rule.log_tau).sum(-1)
    if kind=="change":
        bias = (strong>0).float()
    elif kind=="density":
        bias = .5*strong.float()
    else:
        raise ValueError(f"Unknown motion ranking {kind}")
    reuse,parent,fine = logits.unbind(-1)
    return torch.stack((reuse-(rows==3)[:,None,None]*bias,parent,fine),-1)
