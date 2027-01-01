"""SSv2 training-only ablation of transformer fusion, graph replay and metadata reuse.

Compare a 2 x 2 classifier design on identical dynamic allocations. A fifth
arm recomputes lengths and parent indices from the same mask using the earlier
sparse packer. This isolates descriptor reuse and gathering after selection,
not the effect of changing the policy's ranking algorithm.
"""

from __future__ import annotations

import gc
import json
import random
from functools import partial

import torch
from torch import Tensor

from splitv import rapid_pack
from splitv.common import autocast, seed_all
from splitv.packed import forward_packed
from splitv.video_data import Normalizer

from .flux_fit import BASE, dest
from .flux_infer import Runner, build, candidates, graph_bank, replay
from .flux_transform import fused
from .lean_data import batches, spec, training
from .parallel import DEVICE
from .rapid_fit import RESERVE, count
from .rapid_gate import same_batch
from .rapid_infer import Method
from .rapid_timing import direct, staged
from .series import read


def variants(r: Runner, bs: int, t: int) -> list[Method]:
    model = r.e.cached
    plain = partial(forward_packed, model)
    fast = partial(fused, r.norm, model)
    captured = graph_bank(r.rules[t], bs, plain, model.head.out_features)
    combined = graph_bank(r.rules[t], bs, fast, model.head.out_features)
    m = candidates(r, bs, t, plain)[-1]
    deployed = m._replace(name="both", classify=partial(replay, combined))
    separate = partial(rapid_pack.sparse, r.e.ops, r.e.weights, None)
    return [m._replace(name="plain"), m._replace(name="fused", classify=fast),
            m._replace(name="graph", classify=partial(replay, captured)), deployed,
            deployed._replace(name="repack", pack=separate)]


def trial(r: Runner, x: Tensor, t: int) -> dict[str, object]:
    b = len(x)
    torch.cuda.reset_peak_memory_stats()
    arms = variants(r, b, t)
    raw = arms[0].embed(x)
    mask = arms[0].select(x, raw)
    packed = arms[0].pack(raw, mask)
    same_batch(packed, arms[-1].pack(raw, mask), "descriptor reuse")
    plain, fast, replayed, combined = [m.classify(packed) for m in arms[:4]]
    torch.testing.assert_close(plain, replayed, rtol=0, atol=0)
    torch.testing.assert_close(fast, combined, rtol=0, atol=0)
    changed = int((plain.argmax(1) != fast.argmax(1)).sum())
    expected = [a.argmax(1) for a in (plain, fast, plain, fast, fast)]
    rng = random.Random(10507 + 7*b + t)
    rows: list[dict[str, object]] = []
    for rep in range(7):
        for pos, i in enumerate(rng.sample(range(len(arms)), len(arms))):
            m = arms[i]
            order = (direct, staged) if (rep+t)%2 else (staged, direct)
            runs = {step: step(r.model, m, x) for step in order}
            for result in runs.values():
                if not torch.equal(mask, result.valid) or not torch.equal(result.pred, expected[i]):
                    raise ValueError(f"Changed predictions or masks at {b}, {t}, {rep}, {m.name}")
            if rep >= 2:
                rows.append({"name": m.name, "repeat": rep-2, "order": pos,
                             "ms": 1000*runs[direct].durations[0]/b,
                             "staged_ms": [1000*v/b for v in runs[staged].durations]})
    peak = torch.cuda.max_memory_allocated()
    print(json.dumps({"batch": b, "target": t, "changed": changed, "peak": peak}), flush=True)
    return {"batch": b, "target": t, "changed": changed, "peak": peak, "rows": rows,
            "tokens": len(packed.tokens), "max_error": float((plain.float()-fast.float()).abs().max())}


@torch.no_grad()
def main() -> None:
    seed_all(0)
    s = spec("ssv2", 0)
    r = build(s)
    clips = training(s, count(s)+RESERVE)[-RESERVE:]
    frames, _, ids = next(batches(s, clips, 64, 0))
    if ids != read(dest(s)/"locked.json")["validation_ids"][:64] or ids != read(BASE/"pilot.json")["training_ids"]:
        raise ValueError("Expected the held-out training pilot identities")
    rows: list[dict[str, object]] = []
    norm = Normalizer(DEVICE)
    for b in (64, 32, 8, 1):
        for t in (3, 0, 2, 1):
            with autocast(DEVICE, True):
                rows.append(trial(r, norm(frames[:b])[0], t))
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
    with (BASE/"factor.json").open("x", encoding="utf8") as f:
        json.dump({"training_ids": ids, "records": rows}, f, allow_nan=False)
    print(json.dumps({"peak_allocated_bytes": max(v["peak"] for v in rows), "settings": len(rows)}))


if __name__ == "__main__":
    main()
