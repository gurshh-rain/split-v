"""CPU-only paired analysis of completed lean-study evaluations.

Run python -m checks.lean_stats from the repository root. Counts are raw paired
decisions across the included split, seed, target and clip axes. Percentages and
token counts are means. Pooled targets and HMDB51 splits have equal weight.
Pointwise 95% intervals condition on the fitted seeds and resample videos jointly
across all methods, seeds and targets, clustering by source for UCF101.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from .benchmark_analysis import Row, write_table
from .reproduction import TAUS, Curve

SOURCE = Path("runs/rtx5070/lean")
OUT = Path("../lean_study")
HMDB = ("hmdb51_1", "hmdb51_2", "hmdb51_3")
CASES = ("ucf101", *HMDB, "ssv2")
SEEDS = (0, 1, 2)
REQUIRED = {"rlt", "fine_rlt", "parallel", "lean", "student", "conditional", "aware"}
CONTROLS = ("fine_rlt", "parallel", "student", "conditional")
N_FULL = 1568
DRAWS = 2000
IDs = NDArray[np.str_]
Ints = NDArray[np.int64]
Mask = NDArray[np.bool_]


class Result(NamedTuple):
    ids: IDs
    labels: Ints
    families: tuple[str, ...]
    predictions: Ints
    lengths: Ints
    taus: Curve
    fractions: Curve


def read_result(path: Path, case: str) -> Result:
    """Reject partial archives and impossible labels, budgets or token counts."""
    n, classes, targets = {"ucf101": (3783, 101, 7), "hmdb51": (1530, 51, 7),
                           "ssv2": (24777, 174, 4)}[case.split("_")[0]]
    with np.load(path, allow_pickle=False) as z:
        missing = set(Result._fields).difference(z.files)
        if missing:
            raise ValueError(f"Missing fields in {path}: {sorted(missing)}")
        ids, labels, names = z["ids"], z["labels"], z["families"]
        pred, lengths, taus, fractions = z["predictions"], z["lengths"], z["taus"], z["fractions"]
    if (ids.shape != (n,) or ids.dtype.kind not in "US" or len(set(ids)) != n
            or any(not s.strip() for s in ids) or labels.shape != (n,) or labels.dtype.kind not in "iu"
            or set(labels) != set(range(classes))):
        raise ValueError(f"Expected {n} distinct IDs and labels in [0, {classes}) in {path}")
    if case in HMDB and not np.all(np.bincount(labels.astype(np.int64)) == 30):
        raise ValueError(f"Expected 30 test videos per HMDB51 class in {path}")
    if names.ndim != 1 or names.dtype.kind not in "US":
        raise ValueError(f"Expected an array of family names in {path}")
    families = names.astype(str).tolist()
    if len(set(families)) != len(families) or not REQUIRED.issubset(families) or not all(families):
        raise ValueError(f"Duplicate, blank or missing families in {path}: {families}")
    if (any(a.shape != (targets,) or a.dtype.kind != "f" or not np.isfinite(a).all() for a in (taus, fractions))
            or taus.min() <= 0 or fractions.min() <= 0 or fractions.max() > 1
            or not (np.diff(taus) < 0).all() or not (np.diff(fractions) > 0).all()
            or (case != "ssv2" and not np.allclose(taus, TAUS, atol=1e-7, rtol=0))
            or (case == "ssv2" and not np.allclose(fractions, (.25, .4, .6, .8), atol=2e-6, rtol=0))):
        raise ValueError(f"Unexpected threshold or target grid in {path}")
    if (pred.shape != (len(families), targets, n) or lengths.shape != pred.shape
            or pred.dtype.kind not in "iu" or lengths.dtype.kind not in "iu"
            or pred.min() < 0 or pred.max() >= classes or lengths.min() < 1 or lengths.max() > N_FULL):
        raise ValueError(f"Invalid prediction or token array in {path}")
    order = np.argsort(names)
    return Result(ids.astype(str), labels.astype(np.int64), tuple(sorted(families)),
                  pred[order].astype(np.int64), lengths[order].astype(np.int64),
                  taus.astype(float), fractions.astype(float))


def clusters(case: str, ids: IDs, labels: Ints) -> tuple[Ints, int]:
    """Map split-by-video rows to common resampling units, including recurring HMDB51 clips."""
    keys = ([s.rsplit("_c", 1)[0] for s in ids.ravel()] if case == "ucf101" else ids.ravel())
    unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    if case == "ucf101" and len(unique) != 707:
        raise ValueError(f"Expected 707 UCF101 class/source groups, got {len(unique)}")
    if not np.array_equal(labels.ravel()[first][inverse], labels.ravel()):
        raise ValueError(f"Inconsistent labels inside a resampling unit for {case}")
    return inverse.reshape(ids.shape), len(unique)


def bootstrap(correct: Mask, groups: Ints, n: int) -> Curve:
    """Apply common cluster multiplicities, renormalizing each split in every replicate."""
    rng = np.random.default_rng(0)
    draws = np.zeros((DRAWS, *correct.shape[1:-1]), dtype=float)
    matrices = [v.reshape(-1, v.shape[-1]).astype(float).T for v in correct]
    for start in range(0, DRAWS, 40):
        selected = rng.integers(0, n, (40, n)) + n * np.arange(40)[:, None]
        counts = np.bincount(selected.ravel(), minlength=40 * n).reshape(40, n)
        block = draws[start:start + 40].reshape(40, -1)
        for index, values in zip(groups, matrices, strict=True):
            weights = counts[:, index].astype(float)
            sizes = weights.sum(1, keepdims=True)
            if (sizes == 0).any():
                raise ValueError("A bootstrap draw was empty in at least one split")
            block += (weights @ values) / sizes
    return draws * (100 / len(groups))


def interval(values: Curve) -> tuple[float, float]:
    lo, hi = np.percentile(values, (2.5, 97.5))
    return float(lo), float(hi)


def summarize(case: str, seeds: tuple[int, ...], splits: list[list[Result]]) -> tuple[list[Row], list[Row]]:
    """Stack split, seed, method, target and video axes after checking sample identity."""
    ref = splits[0][0]
    for split in splits:
        for s, r in zip(seeds, split, strict=True):
            if (r.families != ref.families or not np.array_equal(r.taus, ref.taus)
                    or any(not np.array_equal(a, b) for a, b in ((r.ids, split[0].ids),
                           (r.labels, split[0].labels), (r.fractions, split[0].fractions)))):
                raise ValueError(f"Unmatched identities, labels, families or grids in {case}, seed {s}")
    ids = np.stack([split[0].ids for split in splits])
    labels = np.stack([split[0].labels for split in splits])
    fractions = np.stack([split[0].fractions for split in splits]).mean(0)
    pred = np.stack([[r.predictions for r in split] for split in splits])
    tokens = np.stack([[r.lengths for r in split] for split in splits])
    correct = pred == labels[:, None, None, None, :]
    groups, n = clusters(case, ids, labels)
    draws = bootstrap(correct, groups, n)
    seed_rows: list[tuple[int | str, slice]] = [(seed, slice(i, i + 1)) for i, seed in enumerate(seeds)]
    if seeds == SEEDS:
        seed_rows.append(("mean", slice(None)))
    targets: list[tuple[int | str, slice]] = [(i, slice(i, i + 1)) for i in range(len(ref.taus))]
    targets.append(("pooled", slice(None)))
    summary: list[Row] = []
    comparisons: list[Row] = []
    videos = len(set(ids.ravel()))
    for seed, s in seed_rows:
        for target, t in targets:
            p, a, length = pred[:, s, :, t], correct[:, s, :, t], tokens[:, s, :, t]
            reps = draws[:, s, :, t].mean((1, 3))
            means = a.mean((0, 1, 3, 4)) * 100
            cost = length.mean((0, 1, 3, 4))
            identity: Row = {"case": case, "seed": seed, "target": target,
                             "tau": float(ref.taus[t][0]) if target != "pooled" else None,
                             "fraction": float(fractions[t].mean()), "splits": len(splits),
                             "seeds": p.shape[1], "targets": p.shape[3], "clips": ids.size,
                             "videos": videos, "groups": n, "observations": a[:, :, 0].size}
            for i, family in enumerate(ref.families):
                lo, hi = interval(reps[:, i])
                row: Row = {**identity, "family": family, "correct": int(a[:, :, i].sum()),
                            "top1_pct": float(means[i]), "top1_lo_pct": lo, "top1_hi_pct": hi,
                            "tokens": float(cost[i]), "realized_pct": float(100 * cost[i] / N_FULL)}
                summary.append(row)
                for control in CONTROLS:
                    if family == control:
                        continue
                    j = ref.families.index(control)
                    win = a[:, :, i] & ~a[:, :, j]
                    loss = ~a[:, :, i] & a[:, :, j]
                    low, high = interval(reps[:, i] - reps[:, j])
                    comparisons.append({**row, "baseline": control, "baseline_pct": float(means[j]),
                                        "gap_pp": float(means[i] - means[j]), "group_lo_pp": low,
                                        "group_hi_pp": high, "baseline_tokens": float(cost[j]),
                                        "token_change_pct": float(100 * (cost[i] / cost[j] - 1)),
                                        "family_only_correct": int(win.sum()), "baseline_only_correct": int(loss.sum()),
                                        "changed_predictions": int((p[:, :, i] != p[:, :, j]).sum()),
                                        "changed_lengths": int((length[:, :, i] != length[:, :, j]).sum())})
    return summary, comparisons


def main() -> None:
    paths = {(case, s): SOURCE / case / f"seed{s}/accuracy.npz" for case in CASES for s in SEEDS}
    results = {key: read_result(path, key[0]) for key, path in paths.items() if path.exists()}
    print(json.dumps({"planned": len(paths), "completed": len(results),
                      "missing": [str(path) for key, path in paths.items() if key not in results]}))
    if not results:
        return
    accuracy: list[Row] = []
    paired: list[Row] = []
    for case in (*CASES, "hmdb51"):
        names = HMDB if case == "hmdb51" else (case,)
        seeds = tuple(s for s in SEEDS if all((name, s) in results for name in names))
        if not seeds or (case == "hmdb51" and seeds != SEEDS):
            continue
        splits = [[results[name, s] for s in seeds] for name in names]
        rows, pairs = summarize(case, seeds, splits)
        accuracy.extend(rows)
        paired.extend(pairs)
    OUT.mkdir(parents=True, exist_ok=True)
    write_table(OUT / "accuracy.csv", accuracy)
    write_table(OUT / "paired.csv", paired)
    print(json.dumps({"accuracy_rows": len(accuracy), "paired_rows": len(paired), "output": str(OUT)}))


if __name__ == "__main__":
    main()
