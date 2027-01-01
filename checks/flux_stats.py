"""Verify full batch cohorts and compute paired, fixed-seed accuracy and token estimates on CPU.

Run python -m checks.flux_stats 64 after all 15 evaluations for batch 64. Each
bootstrap shares cluster draws across policies, targets and fitted seeds. The
simultaneous bound covers a single dataset, batch size and policy pair.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

from .benchmark_analysis import Row, write_table
from .camera_audit import COHORTS, strata
from .job import ROOT, digest
from .lean_stats import CASES, HMDB, N_FULL, SEEDS, IDs, Ints, Mask, Result, bootstrap, interval
from .rapid_stats import SOURCE as PRIOR, Tables
from .rapid_summary import N, PREFIX
from .reproduction import Curve
from .series import completed, read

BASE = ROOT / "flux"
OUT = Path("reports/flux_study")
BATCHES = (1, 8, 32, 64)
FAMILIES = ("rapid_rlt", "fused_rlt", "lean", "quota", "adaptive", "flux")
CONTROLS = FAMILIES[:-1]
SIZES = {"ucf101": (3783, 101, 7), "hmdb51": (1530, 51, 7), "ssv2": (24777, 174, 4)}
Bits = NDArray[np.uint8]


class Choice(TypedDict):
    active: int
    split: int


class Cohort(NamedTuple):
    ids: IDs
    labels: Ints
    predictions: Ints
    lengths: Ints
    taus: Curve
    fractions: Curve


def _splits(case: str) -> tuple[str, ...]:
    if case not in (*CASES, "hmdb51"):
        raise ValueError(f"Unknown corpus or split {case}")
    return HMDB if case == "hmdb51" else (case,)


def _archive(case: str, seed: int, bs: int) -> Path:
    return BASE / case / f"seed{seed}" / f"accuracy_{bs}.npz"


def _validate(r: Result, case: str, n: int, path: Path) -> None:
    _, classes, targets = SIZES[case.split("_")[0]]
    shape = (len(FAMILIES), targets, n)
    if (r.families != FAMILIES or r.ids.shape != (n,) or r.ids.dtype.kind != "U"
            or len(set(r.ids)) != n or r.labels.shape != (n,) or r.labels.dtype.kind not in "iu"
            or r.labels.min() < 0 or r.labels.max() >= classes
            or r.predictions.shape != shape or r.lengths.shape != shape
            or r.predictions.dtype.kind not in "iu" or r.lengths.dtype.kind not in "iu"
            or r.predictions.min() < 0 or r.predictions.max() >= classes
            or r.lengths.min() < 49 or r.lengths.max() > N_FULL
            or r.taus.shape != (targets,) or r.fractions.shape != (targets,)
            or not np.all(np.diff(r.taus) < 0) or not np.all(np.diff(r.fractions) > 0)):
        raise ValueError(f"Invalid {case} cohort, methods, classes, counts or grid for {n} clips in {path}")
    if not np.array_equal(r.lengths[FAMILIES.index("adaptive")], r.lengths[FAMILIES.index("flux")]):
        raise ValueError(f"Adaptive and latency-trained policies must share each clip's bucket in {path}")


def _against_reference(r: Result, folder: Path, index: slice | Ints) -> None:
    with np.load(folder / "accuracy.npz", allow_pickle=False) as old:
        if (not np.array_equal(r.ids, old["ids"][index]) or not np.array_equal(r.labels, old["labels"][index])
                or not np.array_equal(r.taus, old["taus"]) or not np.array_equal(r.fractions, old["fractions"])
                or str(old["lock"]) != digest(folder / "locked.json")):
            raise ValueError(f"Changed IDs, labels, calibration or targets against {folder}")


def _check_masks(r: Result, masks: Bits, quotas: list[Choice], buckets: list[list[Choice]], path: Path) -> None:
    """Decode one target at a time, retaining only packed masks between comparisons."""
    if masks.shape != (*r.predictions.shape, 245) or masks.dtype != np.uint8:
        raise ValueError(f"Expected packed [family,target,clip,245] uint8 masks in {path}")
    if len(quotas) != len(r.taus) or len(buckets) != len(r.taus):
        raise ValueError(f"Missing target allocations in {path}")
    for t, rules in enumerate(buckets):
        upper = round(N_FULL * r.fractions[t])
        choices = [q["active"] + 3 * q["split"] for q in rules]
        if (len(choices) < 2 or sorted(set(choices)) != choices or choices[-1] > upper
                or any(not (49 <= q["active"] <= 392 and 0 <= q["split"] <= q["active"]) for q in rules)):
            raise ValueError(f"Invalid bucket menu at target {t} in {path}")
    for i, name in enumerate(FAMILIES):
        for t, fraction in enumerate(r.fractions):
            code = np.unpackbits(masks[i, t], axis=1).reshape(-1, 392, 5) @ np.array([16, 8, 4, 2, 1], np.uint8)
            if name in ("rapid_rlt","fused_rlt"):
                if not np.array_equal(masks[i,t],masks[0,t]):
                    raise ValueError(f"RLT thresholds differ at {path}, target {t}")
                if (code.max() > 15 or (code[:, :49] != 15).any() or
                        (t and (masks[i, t-1] & ~masks[i, t]).any())):
                    raise ValueError(f"RLT masks violate first-slot or threshold order in {path}, target {t}")
                counts = np.bitwise_count(code).sum(1)
            else:
                if ((code[:, :49] == 0).any() or ((code != 0) & (code != 15) & (code != 16)).any()):
                    raise ValueError(f"Missing coverage or invalid split in {path}, {name}, target {t}")
                active = np.count_nonzero(code, axis=1)
                split = np.count_nonzero(code == 15, axis=1)
                counts = active + 3 * split
                if name in ("quota", "adaptive", "flux"):
                    rules = [quotas[t]] if name == "quota" else buckets[t]
                    valid = [(active == q["active"]) & (split == q["split"]) for q in rules]
                    if (not valid or not np.logical_or.reduce(valid).all()
                            or (name == "quota" and not np.all(counts == round(N_FULL * fraction)))):
                        raise ValueError(f"Off-budget assignment in {path}, {name}, target {t}")
            if not np.array_equal(counts, r.lengths[i, t]):
                raise ValueError(f"Mask and token counts differ in {path}, {name}, target {t}")


def _drift(r: Result, masks: Bits, source: Path, case: str, seed: int, bs: int, ref_bs: int) -> list[Row]:
    rows: list[Row] = []
    with np.load(source, allow_pickle=False) as ref:
        if any(not np.array_equal(getattr(r, k), ref[k]) for k in ("ids", "labels", "fractions", "taus")):
            raise ValueError(f"Cannot compare unmatched evaluation cohorts in {source}")
        names = tuple(ref["families"].tolist())
        old, pred, lengths = ref["masks"], ref["predictions"], ref["lengths"]
    for i, name in enumerate(r.families):
        if name not in names:
            continue
        j = names.index(name)
        for t in range(len(r.taus)):
            changed = r.predictions[i, t] != pred[j, t]
            drift = (masks[i, t] != old[j, t]).any(1)
            if name == "rapid_rlt" and drift.any():
                raise ValueError(f"RLT selection drift against {source}, target {t}, batch {bs}")
            gap = (r.predictions[i, t] == r.labels).mean() - (pred[j, t] == r.labels).mean()
            rows.append({"case": case, "seed": seed, "bs": bs, "reference_bs": ref_bs,
                         "family": name, "target": t, "n": len(r.ids),
                         "different_masks": int(drift.sum()), "different_predictions": int(changed.sum()),
                         "different_predictions_same_mask": int((changed & ~drift).sum()),
                         "different_counts": int((r.lengths[i, t] != lengths[j, t]).sum()),
                         "gap_pp": float(100 * gap)})
    return rows


def _read(path: Path, bs: int) -> tuple[Result, Bits]:
    with np.load(path, allow_pickle=False) as z:
        if z["batch"].shape != () or z["batch"].dtype.kind not in "iu" or int(z["batch"]) != bs:
            raise ValueError(f"Wrong batch size in {path}, expected {bs}")
        r = Result(z["ids"], z["labels"], tuple(z["families"].tolist()), z["predictions"],
                   z["lengths"], z["taus"], z["fractions"])
        margins = z["margins"]
        if margins.shape != r.predictions.shape or not np.isfinite(margins).all() or margins.min() < 0:
            raise ValueError(f"Invalid top-two logit margins in {path}")
        return r, z["masks"]


def load(case: str, seed: int, bs: int) -> tuple[Result, list[Row]]:
    path = _archive(case, seed, bs)
    folder = PRIOR / case / f"seed{seed}"
    source = folder / "accuracy.npz"
    if digest(source) != completed(f"rapid/{case}/seed{seed}/test")["peak"][-1]["sha256"]:
        raise ValueError(f"Changed prior predictions at {source}")
    r, masks = _read(path, bs)
    _validate(r, case, SIZES[case.split("_")[0]][0], path)
    _against_reference(r, folder, slice(None))
    prior, new = read(folder / "locked.json"), read(path.parent / "locked.json")
    for lock in (prior, new):
        if (lock["case"] != case or lock["seed"] != seed or not np.array_equal(lock["taus"], r.taus)
                or not np.array_equal(lock["fractions"], r.fractions)):
            raise ValueError(f"Different split, seed or grid in calibration for {path}")
        excluded = set(lock["train_ids"] + lock["validation_ids"] + lock["calibration_ids"])
        if excluded.intersection(r.ids):
            raise ValueError(f"Development clips overlap evaluation in {path}")
    _check_masks(r, masks, cast(list[Choice], prior["quota"]), cast(list[list[Choice]], new["buckets"]), path)
    return r, _drift(r, masks, source, case, seed, bs, 32)


def _cohort(case: str, splits: list[list[Result]]) -> Cohort:
    first = splits[0][0]
    for d, group in zip(_splits(case), splits, strict=True):
        for seed, r in zip(SEEDS, group, strict=True):
            if (r.families != FAMILIES or not np.array_equal(first.taus, r.taus)
                    or any(not np.array_equal(getattr(group[0], k), getattr(r, k))
                           for k in ("ids", "labels", "fractions"))):
                raise ValueError(f"Different order, labels, methods or targets at {d}, seed {seed}")
    return Cohort(np.stack([g[0].ids for g in splits]), np.stack([g[0].labels for g in splits]),
                  np.stack([[r.predictions for r in g] for g in splits]),
                  np.stack([[r.lengths for r in g] for g in splits]),
                  first.taus, np.stack([g[0].fractions for g in splits]).mean(0))


def _clusters(case: str, ids: Sequence[IDs], labels: Sequence[Ints]) -> tuple[list[Ints], int]:
    """Share one source draw across clips and repeated videos, even for ragged subgroups."""
    keys = np.concatenate(ids)
    if case == "ucf101":
        keys = np.array([s.rsplit("_c", 1)[0] for s in keys])
    unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    y = np.concatenate(labels)
    if not np.array_equal(y[first][inverse], y):
        raise ValueError(f"Conflicting labels for shared source IDs in {case}")
    return np.split(inverse, np.cumsum([len(x) for x in ids])[:-1]), len(unique)


def _targets(count: int) -> Iterator[tuple[str | int, slice]]:
    for t in range(count):
        yield t, slice(t, t+1)
    yield "pooled", slice(None)


def _pairs() -> Iterator[tuple[int, int]]:
    for i in range(len(FAMILIES)):
        for j in range(len(CONTROLS)):
            if i != j:
                yield i, j


def _bounds(case: str, means: Curve, draws: Curve) -> list[Row]:
    """One-sided simultaneous lower limits following rapid_stats.across_targets."""
    rows: list[Row] = []
    for i, j in _pairs():
        gap = means[i] - means[j]
        paired = draws[:, i] - draws[:, j]
        low = float(np.percentile(paired, 2.5, axis=0).min())
        critical = float(np.percentile((paired - gap).max(axis=1), 95))
        rows.append({"case": case, "family": FAMILIES[i], "baseline": FAMILIES[j], "targets": len(gap),
                     "worst_target": int(gap.argmin()), "worst_gap_pp": float(gap.min()),
                     "min_pointwise_lo_pp": low, "all_nonnegative": low >= 0,
                     "simultaneous_lo_pp": float(gap.min() - critical)})
    return rows


def _summarize(case: str, c: Cohort) -> Tables:
    correct = c.predictions == c.labels[:, None, None, None, :]
    groups, n = _clusters(case, list(c.ids), list(c.labels))
    draws = bootstrap(correct, np.stack(groups), n)
    seeds: list[tuple[int | str, slice]] = [(s, slice(k, k+1)) for k, s in enumerate(SEEDS)]
    seeds.append(("mean", slice(None)))
    videos = len(set(c.ids.ravel()))
    summary: list[Row] = []
    pairs: list[Row] = []
    for seed, s in seeds:
        for target, t in _targets(len(c.taus)):
            pred, valid, tokens = c.predictions[:, s, :, t], correct[:, s, :, t], c.lengths[:, s, :, t]
            reps = draws[:, s, :, t].mean((1, 3))
            means = valid.mean((0, 1, 3, 4)) * 100
            cost = tokens.mean((0, 1, 3, 4))
            identity: Row = {"case": case, "seed": seed, "target": target,
                             "tau": float(c.taus[t][0]) if target != "pooled" else None,
                             "fraction": float(c.fractions[t].mean()), "splits": len(c.ids),
                             "seeds": pred.shape[1], "targets": pred.shape[3], "clips": c.ids.size,
                             "videos": videos, "groups": n, "observations": valid[:, :, 0].size}
            methods: list[Row] = []
            for i, family in enumerate(FAMILIES):
                lo, hi = interval(reps[:, i])
                methods.append({**identity, "family": family, "correct": int(valid[:, :, i].sum()),
                                "top1_pct": float(means[i]), "top1_lo_pct": lo, "top1_hi_pct": hi,
                                "tokens": float(cost[i]), "realized_pct": float(100 * cost[i] / N_FULL)})
            summary.extend(methods)
            for i, j in _pairs():
                low, high = interval(reps[:, i] - reps[:, j])
                pairs.append({**methods[i], "baseline": FAMILIES[j], "baseline_pct": float(means[j]),
                              "gap_pp": float(means[i] - means[j]), "group_lo_pp": low, "group_hi_pp": high,
                              "baseline_tokens": float(cost[j]), "token_change_pct": float(100 * (cost[i] / cost[j] - 1)),
                              "family_only_correct": int((valid[:, :, i] & ~valid[:, :, j]).sum()),
                              "baseline_only_correct": int((~valid[:, :, i] & valid[:, :, j]).sum()),
                              "changed_predictions": int((pred[:, :, i] != pred[:, :, j]).sum()),
                              "changed_lengths": int((tokens[:, :, i] != tokens[:, :, j]).sum())})
    return Tables(summary, pairs, _bounds(case, correct.mean((0, 1, 4)) * 100, draws.mean(1)))


def timed(case: str, splits: list[list[Result]]) -> Tables:
    """Recompute the accuracy tables on the original ordered timing cohort only, excluding warmup."""
    for d, group in zip(_splits(case), splits, strict=True):
        n = SIZES[d.split("_")[0]][0]
        index = np.sort(np.random.default_rng(1234).permutation(n)[:N+PREFIX])[PREFIX:]
        for seed, r in zip(SEEDS, group, strict=True):
            folder = PRIOR / d / f"seed{seed}"
            _validate(r, d, N, folder)
            _against_reference(r, folder, index)
    return _summarize(case, _cohort(case, splits))


def _camera(case: str, c: Cohort) -> list[Row]:
    """Use the original train-derived motion strata and equal split weights within each stratum."""
    settings = COHORTS[case]
    masks = [strata(d, src, ids, y) for (d, src), ids, y in zip(settings, c.ids, c.labels, strict=True)]
    correct = c.predictions == c.labels[:, None, None, None, :]
    rows: list[Row] = []
    for group in masks[0]:
        selected: list[Mask] = [m[group] for m in masks]
        if not all(m.any() for m in selected):
            raise ValueError(f"Empty camera group {case}, {group}")
        ids = [a[m] for a, m in zip(c.ids, selected, strict=True)]
        labels = [a[m] for a, m in zip(c.labels, selected, strict=True)]
        groups, n = _clusters(case, ids, labels)
        means = np.mean([a[..., m].mean((0, 3)) for a, m in zip(correct, selected, strict=True)], axis=0) * 100
        tokens = np.mean([a[..., m].mean((0, 3)) for a, m in zip(c.lengths, selected, strict=True)], axis=0)
        # Each bootstrap call restarts the same seeded stream over all unique groups.
        draws = np.mean([bootstrap(a[..., m][None], index[None], n).mean(1)
                         for a, m, index in zip(correct, selected, groups, strict=True)], axis=0)
        counts: Row = {"case": case, "group": group, "observations": sum(map(len, ids)),
                       "videos": len(set(np.concatenate(ids))), "clusters": n}
        for target, t in _targets(len(c.taus)):
            scores, costs, sample = means[:, t].mean(1), tokens[:, t].mean(1), draws[:, :, t].mean(2)
            for i, j in _pairs():
                lo, hi = interval(sample[:, i] - sample[:, j])
                rows.append({**counts, "target": target, "fraction": float(c.fractions[t].mean()),
                             "family": FAMILIES[i], "control": FAMILIES[j], "top1": float(scores[i]),
                             "baseline_pct": float(scores[j]), "gap_pp": float(scores[i]-scores[j]),
                             "lo_pp": lo, "hi_pp": hi, "tokens": float(costs[i]), "baseline_tokens": float(costs[j]),
                             "token_pct": float(100 * (costs[i] / costs[j] - 1))})
    return rows


def _save(out: Path, tables: dict[str, list[Row]]) -> None:
    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out) as tmp:
        for name, rows in tables.items():
            write_table(Path(tmp) / f"{name}.csv", rows)
        for name in tables:
            (Path(tmp) / f"{name}.csv").replace(out / f"{name}.csv")


def _regrouping() -> list[Row]:
    """Match each accelerated policy against itself at 64 over all clips, keeping tails."""
    rows: list[Row] = []
    for case in CASES:
        for seed in SEEDS:
            ref = _archive(case, seed, 64)
            for bs in BATCHES[:-1]:
                path = _archive(case, seed, bs)
                r, masks = _read(path, bs)
                rows.extend(_drift(r, masks, ref, case, seed, bs, 64))
    return rows


def analyze(bs: int) -> None:
    """Require fifteen complete full-split jobs and keep each batch size's estimates distinct."""
    if bs not in BATCHES:
        raise ValueError(f"Expected one of {BATCHES}, got {bs}")
    results = {(d, s): load(d, s, bs) for d in CASES for s in SEEDS}
    out = OUT / f"b{bs}"
    data: dict[str, list[Row]] = {field: [] for field in Tables._fields}
    data["camera"] = []
    data["regrouping"] = [r for _, rows in results.values() for r in rows]
    for case in (*CASES, "hmdb51"):
        parts = [[results[d, s][0] for s in SEEDS] for d in _splits(case)]
        cohort = _cohort(case, parts)
        for field, table in zip(Tables._fields, _summarize(case, cohort), strict=True):
            data[field].extend({"bs": bs, **r} for r in table)
        if case in COHORTS:
            data["camera"].extend({"bs": bs, **r} for r in _camera(case, cohort))
    _save(out, data)
    other = 0
    if all(_archive(d, s, b).is_file() for d in CASES for s in SEEDS for b in BATCHES):
        regrouped = _regrouping()
        _save(OUT, {"regrouping": regrouped})
        other = len(regrouped)
    print(json.dumps({"batch": bs, "evaluations": len(results), "rows": {k: len(v) for k, v in data.items()},
                      "comparisons_to_batch64": other}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bs", type=int, choices=BATCHES)
    analyze(parser.parse_args().bs)
