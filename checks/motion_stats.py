"""Run python -m checks.motion_stats after the full batch-64 motion evaluations.

Paired rows use fixed fitted seeds, equal target and split weights, and pointwise
percentile intervals from 2,000 shared video/source resamples. The seed table
reports the corresponding individual point estimates. The historical perframe,
noreuse and splitv predictions use the same test identities, backbones and nominal
targets on HMDB51 and SSv2 but an earlier batch-16 evaluator. They do not measure
speed or isolate the effect of enabling reuse in the current student. UCF101's
earlier joint evaluation used another backbone, so only its camera labels enter.
Masks can overlap. Low/high in interaction names denote still/moving for HMDB51.
Clips with missing displacement are retained overall and in the activity groups.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import flux_stats as flux
from .benchmark_analysis import Row
from .camera_audit import COHORTS, strata
from .job import ROOT, digest
from .lean_stats import DRAWS, HMDB, N_FULL, SEEDS, IDs, Ints, Mask, Result, interval
from .reproduction import Curve
from .series import completed, read

SOURCE = ROOT / "motion"
OUTPUT = Path("reports/motion_study/statistics")
PRIMARY = ("flux", "fused_rlt", "lean", "quota", "adaptive")
LEGACY = ("perframe", "noreuse", "splitv")
EXTRA = ("calm", "localized", "burst", "busy")


class Split(NamedTuple):
    name: str
    ref: Result
    groups: dict[str, Mask]
    families: tuple[str, ...]
    values: Curve  # seed, measurement (top-1 percent or tokens), method, target, clip


class Tables(NamedTuple):
    paired: list[Row]
    seeds: list[Row]
    counts: list[Row]


def reference(case: str, seed: int) -> Result:
    path = flux.BASE / case / f"seed{seed}" / "accuracy_64.npz"
    job = completed(f"flux/{case}/seed{seed}/eval_64")["peak"][-1]
    if (job["case"], job["seed"], job["batch"], job["sha256"]) != (case, seed, 64, digest(path)):
        raise ValueError(f"Archived prediction provenance mismatch at {path}")
    with np.load(path, allow_pickle=False) as z:
        if int(z["batch"]) != 64 or str(z["signature"]) != job["signature"]:
            raise ValueError(f"Unexpected inference settings in {path}")
        result = Result(z["ids"], z["labels"], tuple(z["families"].tolist()), z["predictions"],
                        z["lengths"], z["taus"], z["fractions"])
    flux._validate(result, case, flux.SIZES[case.split("_")[0]][0], path)
    return result


def match(z: np.lib.npyio.NpzFile, ref: Result, path: Path) -> None:
    if not np.array_equal(z["ids"], ref.ids) or not np.array_equal(z["labels"], ref.labels):
        raise ValueError(f"Ordered video identifiers or labels changed at {path}")


def subgroups(case: str, camera: dict[str, Mask], extra: dict[str, Mask]) -> dict[str, Mask]:
    low, high = (camera["still"], camera["moving"]) if case in HMDB else (camera["low"], camera["high"])
    if np.any(extra["calm"] & (extra["localized"] | extra["burst"] | extra["busy"])):
        raise ValueError(f"Conflicting calm and protected activity flags for {case}")
    return {"overall": np.ones_like(low), **camera, **extra,
            "localized_or_burst": extra["localized"] | extra["burst"],
            "calm_in_low_camera": low & extra["calm"], "other_in_low_camera": low & ~extra["calm"],
            "busy_in_high_camera": high & extra["busy"], "other_in_high_camera": high & ~extra["busy"]}


def groups(case: str, folder: Path, ref: Result) -> dict[str, Mask]:
    path = SOURCE / case / "groups.npz"
    with np.load(path, allow_pickle=False) as z:
        match(z, ref, path)
        extra = {key: z[key] for key in EXTRA}
        # A fixed absolute activity threshold checks whether the relative definition drives the result.
        extra["quietest"] = extra["calm"] & (z["total"]<=137) & (z["peak"]<=39)
    if any(m.dtype != np.bool_ or m.shape != ref.ids.shape for m in extra.values()):
        raise ValueError(f"Expected one Boolean flag for every clip in {path}")
    return subgroups(case, strata(case, folder, ref.ids, ref.labels), extra)


def candidate(case: str, seed: int, ref: Result) -> Curve:
    path = SOURCE / case / f"seed{seed}" / "accuracy_64.npz"
    with np.load(path, allow_pickle=False) as z:
        match(z, ref, path)
        for key, expected in (("batch", 64), ("seed", seed), ("taus", ref.taus), ("fractions", ref.fractions)):
            if key in z and not np.array_equal(z[key], expected):
                raise ValueError(f"{key} differs from the reference at {path}")
        pred, tok = z["predictions"], z["lengths"]
    if (pred.shape != ref.predictions.shape[1:] or tok.shape != pred.shape or pred.dtype.kind not in "iu"
            or tok.dtype.kind not in "iu" or pred.min() < 0 or pred.max() > ref.labels.max()
            or tok.min() < 49 or tok.max() > N_FULL):
        raise ValueError(f"Invalid candidate predictions or token counts in {path}")
    return np.stack((100.0 * (pred == ref.labels), tok))


def historical(case: str, folder: Path, seed: int, ref: Result) -> Curve:
    """Require the original nominal targets and exact backbone digest, independently of accuracy."""
    path = folder / "joint.npz"
    info, lock = read(folder / "joint.json"), read(folder / "locked.json")
    frozen = read(flux.BASE / case / f"seed{seed}" / "locked.json")
    if (info["phase"] != "final" or lock["bs"] != 16 or info["lock_sha256"] != digest(folder / "locked.json")
            or info["calibration_ids"] != frozen["calibration_ids"]
            or not np.array_equal([v["tau"] for v in info["grid"]], ref.taus)
            or not np.array_equal([v["fraction"] for v in info["grid"]], ref.fractions)):
        raise ValueError(f"Historical grid or calibration mismatch at {path}")
    heads = {h["name"]: h["backbone"] for h in lock["heads"]}
    data: list[Curve] = []
    with np.load(path, allow_pickle=False) as z:
        match(z, ref, path)
        for method in LEGACY:
            stem = f"{method}_s{seed}"
            model = heads[stem]
            if lock["sha256"][model] != frozen["sha256"][model]:
                raise ValueError(f"Different backbone for {stem} at {path}")
            values: list[Curve] = []
            for t, budget in enumerate(info["grid"]):
                key = f"{stem}/t{t}"
                pred, tok = z[key + "__pred"], z[key + "__tokens"]
                correct = pred == ref.labels
                prev = info["settings"][key]
                if (pred.shape != ref.labels.shape or tok.shape != pred.shape or pred.min() < 0
                        or pred.max() > ref.labels.max() or tok.min() < 49 or tok.max() > N_FULL
                        or not np.array_equal(correct, z[key + "__correct"])
                        or correct.mean() != prev["accuracy"] or tok.mean() != prev["tokens"]
                        or (method == "perframe" and not np.all(tok == 392 + 24 * budget["k"]))):
                    raise ValueError(f"Historical predictions or lengths changed for {key} in {path}")
                values.append(np.stack((100.0 * correct, tok)))
            data.append(np.stack(values, axis=1))
    return np.stack(data, axis=1)


def controls(case: str, folder: Path, seed: int, ref: Result) -> Curve:
    indices = [ref.families.index(name) for name in PRIMARY]
    current = np.stack((100.0 * (ref.predictions[indices] == ref.labels), ref.lengths[indices]))
    if case == "ucf101":
        return current
    return np.concatenate((current, historical(case, folder, seed, ref)), axis=1)


def load_split(case: str, folder: Path) -> Split:
    refs = [reference(case, seed) for seed in SEEDS]
    first = refs[0]
    if any(not np.array_equal(getattr(first, k), getattr(r, k))
           for r in refs[1:] for k in ("ids", "labels", "taus", "fractions")):
        raise ValueError(f"Seed alignment changed for {case}")
    names = ("candidate", *PRIMARY) if case == "ucf101" else ("candidate", *PRIMARY, *LEGACY)
    arrays = [np.concatenate((candidate(case, seed, r)[:, None], controls(case, folder, seed, r)), axis=1)
              for seed, r in zip(SEEDS, refs, strict=True)]
    return Split(case, first, groups(case, folder, first), names, np.stack(arrays))


def resample(values: list[Curve], indices: list[Ints], n: int) -> Curve:
    """Use the same cluster multiplicities for both metrics and all splits, including repeat HMDB videos."""
    rng = np.random.default_rng(0)
    shape = values[0].shape[:-1]
    matrices = [np.ascontiguousarray(v.reshape(-1, v.shape[-1]).T) for v in values]
    blocks: list[Curve] = []
    for start in range(0, DRAWS, 40):
        size = min(40, DRAWS - start)
        sample = rng.integers(0, n, (size, n)) + n * np.arange(size)[:, None]
        counts = np.bincount(sample.ravel(), minlength=size * n).reshape(size, n)
        block = np.zeros((size, matrices[0].shape[1]))
        for ids, matrix in zip(indices, matrices, strict=True):
            weights = counts[:, ids].astype(float)
            denom = weights.sum(1, keepdims=True)
            if (denom == 0).any():
                raise ValueError("Empty split in a subgroup draw. Check the counts before estimating an interval.")
            block += (weights @ matrix) / denom
        blocks.append(block / len(values))
    return np.concatenate(blocks).reshape(DRAWS, *shape)


def comparisons(names: tuple[str, ...]) -> Iterator[tuple[int, int]]:
    for i, name in enumerate(names):
        for j, baseline in enumerate(names):
            if ((name == "candidate" and i != j) or (name == "flux" and baseline not in ("candidate", "flux"))
                    or (name == "splitv" and baseline == "noreuse")):
                yield i, j


def points(names: tuple[str, ...], scores: Curve, i: int, j: int) -> Row:
    acc, tok = scores
    return {"family": names[i], "control": names[j], "bs": 16 if names[i] in LEGACY else 64,
            "control_bs": 16 if names[j] in LEGACY else 64, "top1": acc[i], "baseline_pct": acc[j],
            "gap_pp": acc[i] - acc[j], "tokens": tok[i], "baseline_tokens": tok[j],
            "token_gap": tok[i] - tok[j], "token_pct": 100 * (tok[i] / tok[j] - 1)}


def summarize(case: str, parts: list[Split], group: str) -> Tables:
    masks = [p.groups[group] for p in parts]
    ids: list[IDs] = [p.ref.ids[m] for p, m in zip(parts, masks, strict=True)]
    labels = [p.ref.labels[m] for p, m in zip(parts, masks, strict=True)]
    index, n = flux._clusters(case, ids, labels)
    counts: Row = {"case": case, "group": group, "clips": sum(map(len, ids)),
                   "videos": len(set(np.concatenate(ids))), "clusters": n, "splits": len(parts)}
    camera = ("still", "moving") if case == "hmdb51" else ("low", "middle", "high")
    missing = [int((mask & ~np.logical_or.reduce([p.groups[key] for key in camera])).sum())
               for p, mask in zip(parts, masks, strict=True)]
    by_split = [{**counts, "split": p.name, "clips": len(k), "videos": len(k), "clusters": len(set(idx)),
                 "splits": 1, "camera_missing": count}
                for p, k, idx, count in zip(parts, ids, index, missing, strict=True)]
    count_rows = [{**counts, "split": "pooled", "camera_missing": sum(missing)}, *by_split]
    if not all(map(len, ids)) or n < 2:
        raise ValueError(f"Insufficient subgroup support in {count_rows}")
    values = [p.values[..., m] for p, m in zip(parts, masks, strict=True)]
    means = np.mean([v.mean(-1) for v in values], axis=0)
    draws = resample([v.mean(0) for v in values], index, n)
    names, taus = parts[0].families, parts[0].ref.taus
    fractions = np.mean([p.ref.fractions for p in parts], axis=0)
    paired: list[Row] = []
    seeds: list[Row] = []
    for target, sel in flux._targets(len(taus)):
        meta: Row = {**counts, "target": target, "fraction": fractions[sel].mean(),
                     "tau": None if target == "pooled" else taus[sel][0], "targets": len(taus[sel])}
        scores, reps = means[..., sel].mean(-1), draws[..., sel].mean(-1)
        for i, j in comparisons(names):
            gap = reps[:, :, i] - reps[:, :, j]
            lo, hi = interval(gap[:, 0])
            token_lo, token_hi = interval(gap[:, 1])
            paired.append({**meta, **points(names, scores.mean(0), i, j), "lo_pp": lo, "hi_pp": hi,
                           "token_lo": token_lo, "token_hi": token_hi, "seeds": len(SEEDS), "draws": DRAWS})
            seeds.extend({**meta, **points(names, s, i, j), "seed": seed}
                         for seed, s in zip(SEEDS, scores, strict=True))
    return Tables(paired, seeds, count_rows)


def analyze(case: str) -> list[Tables]:
    parts = [load_split(name, folder) for name, folder in COHORTS[case]]
    if any(p.families != parts[0].families or not np.array_equal(p.ref.taus, parts[0].ref.taus)
           or p.groups.keys() != parts[0].groups.keys() for p in parts[1:]):
        raise ValueError(f"Unmatched controls or targets between splits of {case}")
    return [summarize(case, parts, group) for group in parts[0].groups]


def main() -> None:
    tables = [t for case in COHORTS for t in analyze(case)]
    files = {name: [row for t in tables for row in getattr(t, name)] for name in Tables._fields}
    flux._save(OUTPUT, files)
    print(json.dumps({"directory": str(OUTPUT), "rows": {k: len(v) for k, v in files.items()}}))


if __name__ == "__main__":
    main()
