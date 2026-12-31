"""Check per-cell action replays, source hashes and the independent selector ablation on CPU."""

from __future__ import annotations

import json
from statistics import mean, median
from typing import TypedDict

import numpy as np

from .benchmark_analysis import Row, write_table
from .features_stats import KEYS, MEASURED, OUT, PRIOR, SOURCE, read_scores, repeats, trial_file
from .job import digest
from .parallel_stats import BATCHES, Scores, load_scores
from .reproduction import TAUS
from .series import SEEDS, completed


class Ablation(TypedDict):
    name: str
    bs: int
    seed: int
    repeat: int
    ids: list[str]
    batch_s: list[float]
    ms_clip: float


def ablation(scores: Scores, prefix: str) -> None:
    methods = ("rlt", "parallel", "coarse_only", "cosine_only", "both_eager", "optimized")
    data: dict[tuple[int, int, int, str], float] = {}
    path = SOURCE / (prefix + "selector_repeats.jsonl")
    readings: list[Ablation] = [json.loads(line) for line in path.read_text().splitlines()]
    fit = json.loads((SOURCE / "equivalence.json").read_bytes())["fit_ids"]
    ids = readings[0]["ids"]
    if len(set(ids)) != 64 or set(ids + fit) & set(scores.ids) or set(ids) & set(fit):
        raise ValueError("Check fitting, ablation and official test partitions")
    for r in readings:
        if (r["ids"] != ids or len(r["batch_s"]) != 64 // r["bs"] or min(r["batch_s"]) <= 0
                or not np.isclose(r["ms_clip"], sum(r["batch_s"]) * 1000 / 64)):
            raise ValueError("Check ablation identities and time units")
        data[r["bs"], r["seed"], r["repeat"], r["name"]] = r["ms_clip"]
    if len(data) != len(readings) or len(data) != 270:
        raise ValueError("Incomplete or duplicate ablation observations")
    summary: list[Row] = []
    for bs in BATCHES:
        for name in methods:
            values = [[data[bs, s, i, name] for i in range(5)] for s in SEEDS]
            by_repeat = [mean(x) for x in zip(*values, strict=True)]
            summary.append({"bs": bs, "name": name, "ms_clip": mean(median(x) for x in values),
                            "min": min(by_repeat), "max": max(by_repeat),
                            **{f"repeat_{i}": t for i, t in enumerate(by_repeat)}})
    write_table(OUT / (prefix + "ablation.csv"), summary)


def audit(scores: Scores) -> None:
    checks: list[Row] = []
    with np.load(SOURCE / "decisions_32.npz") as reference:
        controls = dict(zip(reference["cell_keys"], reference["cell_tokens"], strict=True))
    for bs in BATCHES:
        with np.load(SOURCE / f"decisions_{bs}.npz") as data:
            cells = dict(zip(data["cell_keys"], data["cell_tokens"], strict=True))
            lengths = dict(zip(data["keys"], data["lengths"], strict=True))
            if (not np.array_equal(data["ids"], scores.ids[MEASURED]) or set(lengths) != set(KEYS)
                    or set(cells) != {k for k in KEYS if not k.startswith("rlt_")}):
                raise ValueError(f"Wrong observed IDs or methods at batch {bs}")
            for key, (family, seed, tau) in KEYS.items():
                drift = 0
                for i in repeats(tau):
                    t = json.loads(trial_file(bs, i, key).read_bytes())
                    drift += int(np.count_nonzero(lengths[key] != t["lengths"]))
                if family == "rlt":
                    if drift:
                        raise ValueError(f"Changed RLT lengths for {key}")
                    continue
                a = cells[key]
                if (a.shape != (448, 8, 49) or (a[:, 0] == 0).any() or not np.isin(a, [0, 1, 4]).all()
                        or not np.array_equal(a.sum((1, 2)), lengths[key])):
                    raise ValueError(f"Incorrect action encoding for {key}")
                b = cells[f"parallel_{seed}_{tau}"]
                changes = int(np.count_nonzero(a != b))
                if family == "optimized" and changes != data["changed_actions"][seed, TAUS.index(tau)]:
                    raise ValueError(f"Action mismatch ledger error for {key}")
                checks.append({"bs": bs, "family": family, "seed": seed, "tau": tau, "decisions": a.size,
                               "changes_vs_parallel": changes, "changes_vs_bs32": int(np.count_nonzero(a != controls[key])),
                               "lengths_vs_timing": drift})
    write_table(OUT / "decisions.csv", checks)
    print(json.dumps({"paired_decisions": sum(int(r["decisions"]) for r in checks if r["family"] == "optimized"),
                      **{k: sum(int(r[k]) for r in checks) for k in ("changes_vs_parallel", "lengths_vs_timing")}}))


def main() -> None:
    for name in ("gate", "accuracy", "ablation", "timing", "direct"):
        meta = completed("features/" + name)
        for path in ("splitv/fast_features.py", "checks/features_gate.py", f"checks/features_{name}.py",
                     "checks/parallel.py", "splitv/cuda_benchmark.py", "splitv/packed.py"):
            if meta["source_sha256"][path] != digest(SOURCE.parents[2] / path):
                raise ValueError(f"Check the source snapshot for {name}, {path}")
    scores = read_scores(SOURCE / "accuracy.npz", load_scores(PRIOR / "accuracy.npz"))
    for source in ("checks/features_ablation.py", "checks/features_gate.py", "splitv/fast_features.py"):
        if completed("features/recheck")["source_sha256"][source] != completed("features/ablation")["source_sha256"][source]:
            raise ValueError(f"Check ablation code before comparing load conditions: {source}")
    ablation(scores, "busy_")
    ablation(scores, "")
    audit(scores)


if __name__ == "__main__":
    main()
