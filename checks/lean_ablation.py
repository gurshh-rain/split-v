"""Independent component timings on 64 fitting clips, outside the held-out measurements."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from statistics import median

import torch

from splitv import fast_features as old
from splitv import lean_features as lean
from splitv.common import autocast
from splitv.cuda_benchmark import stamp
from splitv.fast_pack import fast_pack
from splitv.packed import pack
from splitv.video_data import Normalizer
from splitv.video_tokens import rlt_diff

from .lean_data import batches, spec, training
from .lean_gate import OUT
from .lean_infer import build
from .parallel import DEVICE
from .parallel_timing import observe_load


@torch.no_grad()
def main() -> None:
    s = spec("ucf101", 0)
    engine = build(s)
    frames, _, names = next(batches(s, training(s, 2432)[-64:], 64, 0))
    model, ck, mk = engine.model, engine.cos, engine.motion
    net, mu = engine.teacher, engine.prices[2]
    norm = Normalizer(DEVICE)
    with observe_load(OUT / "ablation_load.csv"), (OUT / "ablation.jsonl").open("x", encoding="utf-8") as f:
        for bs in (8, 1, 32):
            state = old.prepare(model, engine.weights, ck, net, bs)
            baseline = old.replay(state, mu)
            parts = [(n, lean.replay(lean.prepare(model, engine.weights, ck, m, net, bs, fn), mu))
                     for n, m, fn in (("direct_cos", None, lean.original), ("zero_gru", None, lean.simplified),
                                      ("raw_scores", None, lean.unnormalized), ("motion_gru", mk, lean.simplified))]
            with autocast(DEVICE, True):
                inputs = [norm(part)[0] for part in frames.split(bs)]
                embs = [model.embed(x) for x in inputs]
                valids = [baseline(x, emb) for x, emb in zip(inputs, embs, strict=True)]
                changes = {n: sum(int((v != fn(x, e)).any(-1).sum())
                                  for x, e, v in zip(inputs, embs, valids, strict=True)) for n, fn in parts}
                if any(v for n, v in changes.items() if n != "raw_scores"):
                    raise ValueError(f"Unexpected mask drift: {changes}")
                ops: dict[str, Callable[[int], object]] = {
                    "parallel": lambda i: baseline(inputs[i], embs[i]),
                    "pack": lambda i: pack(*embs[i], valids[i]),
                    "fast_pack": lambda i: fast_pack(engine.kernels, *embs[i], valids[i]),
                    "both_embeddings": lambda i: model.embed(inputs[i]),
                    "fine_embedding": lambda i: lean.fine_embed(model, inputs[i]),
                    "rlt_diff": lambda i: rlt_diff(inputs[i]),
                    "motion": lambda i: lean.motion(mk, inputs[i])}

                def bind(selector: lean.Selector) -> Callable[[int], object]:
                    return lambda i: selector(inputs[i], embs[i])

                ops.update({n: bind(fn) for n, fn in parts})
                rows: dict[str, list[float]] = {k: [] for k in ops}
                for r in range(5):
                    order = random.Random(740 + bs + r).sample(list(ops), len(ops))
                    for name in order:
                        op = ops[name]
                        for _ in range(2):
                            op(0)
                        times: list[float] = []
                        for j in range(len(inputs)):
                            t0 = stamp()
                            result = op(j)
                            times.append(stamp() - t0)
                            del result
                        ms = sum(times) * 1000 / len(frames)
                        rows[name].append(ms)
                        print(json.dumps({"bs": bs, "name": name, "repeat": r, "ms_clip": ms, "ids": names,
                                          "batch_s": times, "changes": changes}), file=f, flush=True)
                print(json.dumps({"bs": bs, "changes": changes, "median_ms": {k: median(v) for k, v in rows.items()}}))


if __name__ == "__main__":
    main()
