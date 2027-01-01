"""Trace B64 decisions against the original flux and fused RLT on identical clips.

Run python -m checks.motion_audit after all 15 B64 evaluations. groups.csv
reports one split, seed, target and subgroup per row. Activity proxies can
overlap. Intersection rows are explicit. Classes pool targets and seeds
within each split. Wins/losses count paired observations. Token and region
counts are per-clip means. Correctness and route shares are percentages.

diagnostics.npz stores [target,clip] decisions with ordered IDs, [clip]
group memberships, [target] quota metadata and absolute predictions.
Quiet designates a post-first-slot region where no child passed the RLT
threshold at this budget. Spending on such regions is not proof of waste.
Changing the median by +/-10% measures routing sensitivity, not accuracy
under a different threshold. No evaluation statistic feeds policy fitting.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

from .benchmark_analysis import Row, write_table
from .camera_audit import COHORTS, strata
from .flux_stats import BASE, FAMILIES, SIZES, Bits, _read, _validate
from .job import ROOT, digest
from .lean_stats import SEEDS, IDs, Ints, Mask, Result
from .series import read

STUDY = ROOT / "motion"
OUT = Path("reports/motion_study/audit")
ACTIONS = ("calm", "localized", "burst", "busy")
RLT = FAMILIES.index("fused_rlt")
FLUX = FAMILIES.index("flux")
Values = dict[str, Ints | Mask]
Groups = dict[str, Mask]


class Cohort(NamedTuple):
    ids: IDs
    labels: Ints
    camera: Groups
    action: Groups
    signals: Values
    sources: IDs


class Prediction(NamedTuple):
    predictions: Ints
    tokens: Ints
    masks: Bits


def cohort(case: str, source: Path) -> Cohort:
    path = STUDY / case / "groups.npz"
    manifest = BASE / "pixels" / f"{case}.json"
    if digest(manifest) != read(BASE / "pixels" / f"{case}-decode.json")["peak"][-1]["sha256"]:
        raise ValueError(f"Changed decoder identities for {case}")
    ref = read(manifest)
    with np.load(path, allow_pickle=False) as z:
        ids, labels = z["ids"], z["labels"]
        action = {name: z[name] for name in ACTIONS}
        signals = {name: z[name] for name in ("score", "total", "peak", "hot")}
    n, _, targets = SIZES[case.split("_")[0]]
    if (not np.array_equal(ids, ref["ids"]) or not np.array_equal(labels, ref["labels"])
            or len(set(ids)) != n or any(v.shape != (n,) or v.dtype != bool for v in action.values())):
        raise ValueError(f"Invalid identities or action proxies in {path}")
    for name, a in signals.items():
        if a.shape != ((targets, n) if name == "score" else (n,)) or a.dtype.kind not in "iu":
            raise ValueError(f"Wrong dimensions or type for {name} in {path}")
    camera = strata(case, source, ids, labels)
    missing = ~np.logical_or.reduce(list(camera.values()))
    if missing.any():
        camera = {**camera, "invalid": missing}
    sources = np.array([x.rsplit("_c", 1)[0] for x in ids]) if case == "ucf101" else ids
    return Cohort(ids, labels, camera, action, signals, sources)


def candidate(path: Path, seed: int, before: Result) -> Prediction:
    with np.load(path, allow_pickle=False) as z:
        if not np.array_equal(z["ids"], before.ids) or not np.array_equal(z["labels"], before.labels):
            raise ValueError(f"Different evaluation IDs or labels in {path}")
        for key, expected in (("batch", 64), ("seed", seed), ("taus", before.taus), ("fractions", before.fractions)):
            if key in z and not np.array_equal(z[key], expected):
                raise ValueError(f"Different {key} in {path}")
        result = Prediction(z["predictions"], z["lengths"], z["masks"])
    shape = before.predictions.shape[1:]
    if (result.predictions.shape != shape or result.tokens.shape != shape or result.masks.shape != (*shape, 245)
            or result.predictions.dtype.kind not in "iu" or result.tokens.dtype.kind not in "iu"
            or result.predictions.min() < 0 or result.predictions.max() > before.labels.max()
            or result.masks.dtype != np.uint8):
        raise ValueError(f"Invalid prediction fields in {path}")
    return result


def regions(packed: Bits) -> Bits:
    """Count emitted tokens per region after validating the first slot."""
    bits = np.unpackbits(packed, axis=1).reshape(-1, 392, 5)
    counts = bits.sum(2, dtype=np.uint8)
    if (counts[:, :49] == 0).any():
        raise ValueError("Missing first-slot coverage")
    if not np.array_equal(bits[:, :, 0], counts == 1) or not np.isin(counts, [0, 1, 4]).all():
        raise ValueError("Expected complete REUSE, COARSE or SPLIT actions")
    return counts


def action_counts(method: str, emitted: Bits, lengths: Ints, changed: Mask) -> Values:
    if not np.array_equal(emitted.sum(1), lengths):
        raise ValueError(f"Action totals disagree with {method} lengths")
    later = emitted[:, 49:]
    return {f"{method}_reuse": (emitted == 0).sum(1),
            f"{method}_coarse": (emitted == 1).sum(1),
            f"{method}_split": (emitted == 4).sum(1),
            f"{method}_quiet_kept": ((later > 0) & ~changed).sum(1),
            f"{method}_quiet_tokens": (later * ~changed).sum(1),
            f"{method}_changed_reused": ((later == 0) & changed).sum(1)}


def inspect_masks(old: Result, masks: Bits, new: Prediction, t: int) -> Values:
    bits = np.unpackbits(masks[RLT, t], axis=1).reshape(-1, 392, 5)
    if (bits[:, :, 0].any() or not bits[:, :49, 1:].all()
            or not np.array_equal(bits.sum((1, 2)), old.lengths[RLT, t])):
        raise ValueError(f"Invalid RLT mask at target {t}")
    raw = bits[:, 49:, 1:].sum(2)
    counts = raw.reshape(-1, 7, 49).sum(1)
    changed = raw > 0
    flux, proposed = regions(masks[FLUX, t]), regions(new.masks[t])
    return {"rlt_score": (counts.sum(1) + 4 * counts.max(1)).astype(np.int64),
            "rlt_changed_regions": changed.sum(1), "changed_actions": (flux != proposed).sum(1),
            **action_counts("flux", flux, old.lengths[FLUX, t], changed),
            **action_counts("candidate", proposed, new.tokens[t], changed)}


def trace(case: str, seed: int, c: Cohort) -> tuple[Result, Values]:
    folder = BASE / case / f"seed{seed}"
    archive = folder / "accuracy_64.npz"
    if digest(archive) != read(folder / "eval_64.json")["peak"][-1]["sha256"]:
        raise ValueError(f"Changed B64 baseline at {archive}")
    old, masks = _read(archive, 64)
    _validate(old, case, len(c.ids), archive)
    if not np.array_equal(old.ids, c.ids) or not np.array_equal(old.labels, c.labels):
        raise ValueError(f"Different baseline identities at {archive}")
    lock = read(folder / "locked.json")
    new = candidate(STUDY / case / f"seed{seed}" / "accuracy_64.npz", seed, old)
    cuts = np.asarray(lock["cuts"], dtype=np.int64)[:, None]
    quotas = np.array([[q["active"] + 3*q["split"] for q in pair] for pair in lock["buckets"]])
    low, high = quotas[:, :1], quotas[:, 1:]
    data = [inspect_masks(old, masks, new, t) for t in range(len(old.taus))]
    arrays = {key: np.stack([a[key] for a in data]) for key in data[0]}
    score = c.signals["score"].astype(np.int64)
    light = score <= cuts
    if (not np.array_equal(old.fractions, lock["fractions"]) or not np.array_equal(old.taus, lock["taus"])
            or not np.array_equal(np.where(light, low, high), old.lengths[FLUX])):
        raise ValueError(f"Mismatch between measured motion scores and locked routes in {folder}")
    if not ((new.tokens <= low) | (new.tokens == high)).all():
        raise ValueError(f"Unexpected candidate quota for {case} seed {seed}")
    if (not np.array_equal(new.tokens == high, ~light)
            or ((new.tokens < low) & ~c.action["calm"]).any()):
        raise ValueError(f"Candidate changed quota outside the protected calm route for {case} seed {seed}")
    values: Values = {
        **arrays, "score": score, "raw_score_differs": arrays["rlt_score"] != score,
        "flip_cut_minus10": light & (10*score > 9*cuts), "flip_cut_plus10": ~light & (10*score <= 11*cuts),
        "flux_low": light, "flux_high": ~light, "candidate_extra": new.tokens < low,
        "candidate_low": new.tokens == low, "candidate_high": new.tokens == high,
        "rlt_tokens": old.lengths[RLT], "flux_tokens": old.lengths[FLUX], "candidate_tokens": new.tokens,
        "rlt_pred": old.predictions[RLT], "flux_pred": old.predictions[FLUX], "candidate_pred": new.predictions,
        "flux_over_rlt": old.lengths[FLUX] > old.lengths[RLT], "candidate_over_rlt": new.tokens > old.lengths[RLT],
        "rlt_correct": old.predictions[RLT] == c.labels, "flux_correct": old.predictions[FLUX] == c.labels,
        "candidate_correct": new.predictions == c.labels, "candidate_mask_changed": arrays["changed_actions"] > 0,
        **{k: np.broadcast_to(c.signals[k], score.shape) for k in ("total", "peak", "hot")}}
    destination = STUDY / case / f"seed{seed}" / "diagnostics.npz"
    with destination.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, ids=c.ids, labels=c.labels, taus=old.taus, fractions=old.fractions,
                            cuts=cuts[:, 0], low=low[:, 0], high=high[:, 0], **values,
                            **{f"camera_{k}": v for k, v in c.camera.items()}, **c.action)
    destination.with_suffix(".tmp").replace(destination)
    return old, values


def summarize(v: Values, selected: Mask) -> Row:
    """Pool any leading seed/target axes. Retain paired counts, even if accuracy is unchanged."""
    row: Row = {"clips": int(selected.sum()), "observations": int(v["score"][..., selected].size)}
    for k, a in v.items():
        if k.endswith("_pred"):
            continue
        scale = 100 if a.dtype == bool else 1
        key = k + "_pct" if scale == 100 else k
        row[key] = round(float(a[..., selected].mean()) * scale, 6) if row["clips"] else None
    for first, second in (("flux", "rlt"), ("candidate", "rlt"), ("candidate", "flux")):
        a, b = (v[f"{name}_correct"][..., selected] for name in (first, second))
        win, lose = int((a & ~b).sum()), int((~a & b).sum())
        prefix = f"{first}_vs_{second}"
        row[prefix+"_wins"] = win
        row[prefix+"_losses"] = lose
        row[prefix+"_gap_pp"] = round(100 * (win - lose) / a.size, 6) if a.size else None
    return row


def group_rows(case: str, seed: int, c: Cohort, result: Result, values: Values) -> list[Row]:
    rows: list[Row] = []
    cut = read(BASE / case / f"seed{seed}" / "locked.json")["cuts"]
    camera = {**c.camera, "overall": np.ones(len(c.ids), bool)}
    for t, (tau, f) in enumerate(zip(result.taus, result.fractions, strict=True)):
        v = {k: x[t] for k, x in values.items()}
        slices = {"overall": camera["overall"], **c.action, "flux_low": v["flux_low"], "flux_high": v["flux_high"],
                  "trimmed": v["candidate_extra"], "upper_changed": v["flux_high"] & v["candidate_mask_changed"]}
        for group, g in camera.items():
            for part, h in slices.items():
                m = g & h
                rows.append({"case": case, "seed": seed, "target": t, "tau": tau, "fraction": f,
                             "cut": cut[t], "camera": group, "subset": part, "clusters": len(set(c.sources[m])),
                             **summarize(v, m)})
    return rows


def class_names(case: str) -> list[str]:
    raw = Path("data/raw")
    if case == "ucf101":
        path = raw / "ucf101/ucfTrainTestlist/classInd.txt"
        return [s.split()[1] for s in path.read_text().splitlines() if s.strip()]
    if case == "ssv2":
        labels = read(raw / "ssv2/labels/labels.json")
        return sorted(labels, key=lambda name: int(labels[name]))
    splits = raw / "hmdb51/testTrainMulti_7030_splits"
    return [p.name.split("_test_split")[0] for p in sorted(splits.glob(f"*_test_split{case[-1]}.txt"))]


def class_rows(case: str, c: Cohort, seeds: list[Values]) -> list[Row]:
    labels = class_names(case)
    if set(c.labels) != set(range(len(labels))):
        raise ValueError(f"Class index mismatch in {case}")
    by_seed = {k: np.stack([s[k] for s in seeds]) for k in seeds[0]}
    return [{"case": case, "class": i, "name": name, "clusters": len(set(c.sources[c.labels == i])),
             **summarize(by_seed, c.labels == i)} for i, name in enumerate(labels)]


def main() -> None:
    groups: list[Row] = []
    classes: list[Row] = []
    for settings in COHORTS.values():
        for case, source in settings:
            c = cohort(case, source)
            seeds: list[Values] = []
            for seed in SEEDS:
                result, values = trace(case, seed, c)
                groups.extend(group_rows(case, seed, c, result, values))
                seeds.append(values)
            classes.extend(class_rows(case, c, seeds))
    OUT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        write_table(Path(tmp) / "groups.csv", groups)
        write_table(Path(tmp) / "classes.csv", classes)
        for p in Path(tmp).glob("*.csv"):
            p.replace(OUT / p.name)


if __name__ == "__main__":
    main()
