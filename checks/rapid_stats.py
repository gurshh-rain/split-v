"""CPU-only paired evaluation of the frozen rapid policies and three controls.

Run python -m checks.rapid_stats from the project root. Each completed seed is
reported separately. Means require all three seeds, and combined HMDB51 results
require every split. Bootstrap draws preserve paired video identities across
seeds, methods and budgets, including repeated videos across HMDB51 splits.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

from .benchmark_analysis import Row, write_table
from .lean_stats import (CASES, HMDB, N_FULL, SEEDS, SOURCE as PRIOR, Result, bootstrap,
                         clusters, interval, read_result as read_prior)
from .reproduction import Curve

SOURCE = Path("runs/rtx5070/rapid")
OUT = Path("../rapid_study")
CONTROLS = ("fine_rlt", "lean", "rapid_rlt")


class Tables(NamedTuple):
    accuracy: list[Row]
    paired: list[Row]
    all_targets: list[Row]


def read_result(path: Path, case: str) -> Result:
    """Require the original full-set grouping and both unchanged control predictions."""
    ref = read_prior(PRIOR / case / path.parent.name / "accuracy.npz", case)
    with np.load(path, allow_pickle=False) as z:
        missing = set(Result._fields).difference(z.files)
        if missing:
            raise ValueError(f"Missing fields in {path}: {sorted(missing)}")
        ids, labels, names = z["ids"], z["labels"], z["families"]
        pred, lengths, taus, fractions = z["predictions"], z["lengths"], z["taus"], z["fractions"]
    if (ids.dtype.kind not in "US" or labels.dtype.kind not in "iu"
            or not np.array_equal(ids.astype(str), ref.ids) or not np.array_equal(labels, ref.labels)):
        raise ValueError(f"Clip IDs, order or labels differ from the reference in {path}")
    if any(x.dtype.kind != "f" or not np.array_equal(x, y)
           for x, y in ((taus, ref.taus), (fractions, ref.fractions))):
        raise ValueError(f"Threshold or target grid differs from the reference in {path}")
    if names.ndim != 1 or names.dtype.kind not in "US":
        raise ValueError(f"Expected a vector of method names in {path}")
    families: tuple[str, ...] = tuple(names.astype(str).tolist())
    if (len(set(families)) != len(families) or not set(CONTROLS).issubset(families)
            or any(not f or f.strip() != f for f in families)):
        raise ValueError(f"Missing, blank or duplicate methods in {path}: {families}")
    if (pred.shape != (len(families), len(taus), len(ids)) or lengths.shape != pred.shape
            or pred.dtype.kind not in "iu" or lengths.dtype.kind not in "iu"
            or pred.min() < 0 or pred.max() > ref.labels.max() or lengths.min() < 1 or lengths.max() > N_FULL):
        raise ValueError(f"Invalid prediction or retained token arrays in {path}")
    for name in ("fine_rlt", "lean"):
        i, j = families.index(name), ref.families.index(name)
        if not np.array_equal(pred[i], ref.predictions[j]) or not np.array_equal(lengths[i], ref.lengths[j]):
            raise ValueError(f"Predictions or token counts differ from the saved {name} control in {path}")
    order = np.argsort(names)
    return Result(ref.ids, ref.labels, tuple(sorted(families)), pred[order].astype(np.int64),
                  lengths[order].astype(np.int64), ref.taus, ref.fractions)


def across_targets(case: str, families: tuple[str, ...], means: Curve, draws: Curve) -> list[Row]:
    """One-sided simultaneous 95% lower bound over targets for each fixed comparison.

    The bootstrap critical value is the 95th percentile of the maximum centered
    error in percentage points across targets. This adjusts within the comparison
    only. It does not adjust for selecting among models or combining datasets.
    """
    rows: list[Row] = []
    for i, family in enumerate(families):
        for control in CONTROLS:
            if control == family:
                continue
            j = families.index(control)
            gap = means[i] - means[j]
            paired = draws[:, i] - draws[:, j]
            low = float(np.percentile(paired, 2.5, axis=0).min())
            critical = float(np.percentile((paired - gap).max(axis=1), 95))
            rows.append({"case": case, "family": family, "baseline": control, "targets": len(gap),
                         "worst_target": int(gap.argmin()), "worst_gap_pp": float(gap.min()),
                         "min_pointwise_lo_pp": low, "all_nonnegative": low >= 0,
                         "simultaneous_lo_pp": float(gap.min() - critical)})
    return rows


def summarize(case: str, seeds: tuple[int, ...], splits: list[list[Result]]) -> Tables:
    """Use the same clustered draws, split weights and row order as the previous study."""
    ref = splits[0][0]
    for split in splits:
        for seed, r in zip(seeds, split, strict=True):
            if (r.families != ref.families or not np.array_equal(r.taus, ref.taus)
                    or any(not np.array_equal(x, y) for x, y in ((r.ids, split[0].ids),
                           (r.labels, split[0].labels), (r.fractions, split[0].fractions)))):
                raise ValueError(f"Unmatched IDs, labels, methods or budgets in {case}, seed {seed}")
    ids = np.stack([split[0].ids for split in splits])
    labels = np.stack([split[0].labels for split in splits])
    fractions = np.stack([split[0].fractions for split in splits]).mean(0)
    pred = np.stack([[r.predictions for r in split] for split in splits])
    tokens = np.stack([[r.lengths for r in split] for split in splits])
    correct = pred == labels[:, None, None, None, :]
    groups, n = clusters(case, ids, labels)
    draws = bootstrap(correct, groups, n)
    seed_rows: list[tuple[int | str, slice]] = [(seed, slice(i, i + 1)) for i, seed in enumerate(seeds)]
    all_targets: list[Row] = []
    if seeds == SEEDS:
        seed_rows.append(("mean", slice(None)))
        all_targets = across_targets(case, ref.families, correct.mean((0, 1, 4)) * 100, draws.mean(1))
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
                    low, high = interval(reps[:, i] - reps[:, j])
                    comparisons.append({**row, "baseline": control, "baseline_pct": float(means[j]),
                                        "gap_pp": float(means[i] - means[j]), "group_lo_pp": low,
                                        "group_hi_pp": high, "baseline_tokens": float(cost[j]),
                                        "token_change_pct": float(100 * (cost[i] / cost[j] - 1)),
                                        "family_only_correct": int((a[:, :, i] & ~a[:, :, j]).sum()),
                                        "baseline_only_correct": int((~a[:, :, i] & a[:, :, j]).sum()),
                                        "changed_predictions": int((p[:, :, i] != p[:, :, j]).sum()),
                                        "changed_lengths": int((length[:, :, i] != length[:, :, j]).sum())})
    return Tables(summary, comparisons, all_targets)


def analyze(source: Path, out: Path) -> None:
    """Validate the available seeds before replacing each CSV atomically."""
    paths = {(case, s): source / case / f"seed{s}/accuracy.npz" for case in CASES for s in SEEDS}
    results = {key: read_result(path, key[0]) for key, path in paths.items() if path.is_file()}
    print(json.dumps({"planned": len(paths), "completed": len(results),
                      "missing": [str(path) for key, path in paths.items() if key not in results]}))
    if not results:
        return
    if len({r.families for r in results.values()}) != 1:
        raise ValueError(f"Different sets of methods in the available runs at {source}")
    tables: list[Tables] = []
    for case in (*CASES, "hmdb51"):
        names = HMDB if case == "hmdb51" else (case,)
        seeds = tuple(s for s in SEEDS if all((name, s) in results for name in names))
        if not seeds or (case == "hmdb51" and seeds != SEEDS):
            continue
        tables.append(summarize(case, seeds, [[results[name, s] for s in seeds] for name in names]))
    out.mkdir(parents=True, exist_ok=True)
    sizes: dict[str, int] = {}
    with TemporaryDirectory(dir=out) as tmp:
        for field, column in zip(Tables._fields, zip(*tables, strict=True), strict=True):
            rows = [r for table in column for r in table]
            if rows:
                write_table(Path(tmp) / f"{field}.csv", rows)
                sizes[field] = len(rows)
        for name in sizes:
            (Path(tmp) / f"{name}.csv").replace(out / f"{name}.csv")
    print(json.dumps({"rows": sizes, "output": str(out)}))


def main() -> None:
    analyze(SOURCE, OUT)


if __name__ == "__main__":
    main()
