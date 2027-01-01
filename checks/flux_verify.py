"""Verify preflight evidence separately from full predictions, timings and subgroup analyses."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .benchmark_analysis import Row, write_table
from .flux_cache import CHUNK, MANIFEST
from .flux_infer import signature
from .flux_stats import BASE, BATCHES, FAMILIES, OUT
from .flux_train import verify_fit
from .job import digest
from .lean_data import spec
from .lean_timing import N, PREFIX
from .rapid_train import UNITS
from .series import completed, read


def preflight(log: Path, targets: int, bs: int, size: int) -> Row:
    records = [json.loads(line) for line in log.read_text("utf8").splitlines() if line.startswith("{")]
    probes = [r for r in records if "preflight" in r]
    tails = [r for r in records if "tail_preflight" in r]
    synthetic = [r for r in records if "synthetic" in r]
    if (sorted(t for r in probes for t in r["targets"]) != list(range(targets))
            or any(r["preflight"] != bs or r["checks"] != 2*bs*len(r["targets"]) for r in probes)
            or sorted(t for r in tails for t in r["targets"]) != (list(range(targets)) if size%bs else [])
            or any(r["tail_preflight"] != size%bs for r in tails)
            or synthetic != ([{"synthetic": 7, "checks": 14*targets}] if bs == 64 else [])):
        raise ValueError(f"Preflight records do not cover every expected target at {log}")
    return {"training_rows": sum(r["checks"] for r in probes), "tail_batch": size%bs,
            "training_tail_rows": 2*(size%bs)*targets, "synthetic_rows": sum(r["checks"] for r in synthetic),
            "clips": size, "targets": targets, "chunks": (size+CHUNK-1)//CHUNK}


def cohort(folder: Path, batch: int, targets: int, ids: list[str], labels: list[int]) -> tuple[str, list[Row]]:
    """Check every measured ID, independent of class order, across all repeats and batch sizes."""
    subset = np.sort(np.random.default_rng(1234).permutation(len(ids))[:N+PREFIX])[PREFIX:]
    expected = [ids[i] for i in subset]
    truth = [labels[i] for i in subset]
    key = hashlib.sha256(json.dumps(expected).encode()).hexdigest()
    rows: list[Row] = []
    for t in range(targets):
        for name in FAMILIES:
            paths = [folder / "timing" / f"{batch}_{t}_{name}_{r}.json" for r in range(3)]
            records = [read(p) for p in paths]
            for repeat, r in enumerate(records):
                if (r["ids"] != expected or r["labels"] != truth or r["name"] != name or r["index"] != t
                        or r["repeat"] != repeat or len(set(r["warmup_ids"])) != 2*batch
                        or set(expected).intersection(r["warmup_ids"]) or r["warmup_ids"] != records[0]["warmup_ids"]
                        or any(r[k] != records[0][k] for k in ("predictions", "lengths", "mask_sha256"))
                        or any(r[k] != r["staged_"+k] for k in ("predictions", "lengths"))):
                    raise ValueError(f"Changed timing identities or output drift at {paths[repeat]}")
            values = [r["ms_clip"] for r in records]
            rows.append({"family": name, "target": t, "ids_sha256": key, "observations": N, "warmup": 2*batch,
                         "median_ms": sorted(values)[1], "min_ms": min(values), "max_ms": max(values),
                         "repeat0_ms": values[0], "repeat1_ms": values[1], "repeat2_ms": values[2]})
    return key, rows


def compare(path: Path, signature_key: str, ids: list[str], labels: list[int]) -> list[Row]:
    """Quantify fusion drift at equal RLT actions and fit effects at identical per-clip allocations."""
    with np.load(path, allow_pickle=False) as z:
        if (z["ids"].tolist() != ids or z["labels"].tolist() != labels or tuple(z["families"]) != FAMILIES
                or str(z["signature"]) != signature_key):
            raise ValueError(f"Evaluation identity, signature or family mismatch at {path}")
        pred, lengths, masks, margins = (z[k] for k in ("predictions", "lengths", "masks", "margins"))
    rows: list[Row] = []
    for a, b in (("rapid_rlt", "fused_rlt"), ("adaptive", "flux")):
        i, j = FAMILIES.index(a), FAMILIES.index(b)
        if not np.array_equal(lengths[i], lengths[j]):
            raise ValueError(f"Per-clip token differences at {path} for {a}, {b}")
        if a == "rapid_rlt" and not np.array_equal(masks[i], masks[j]):
            raise ValueError(f"Changed RLT actions under fusion at {path}")
        for t in range(pred.shape[1]):
            changed = pred[i, t] != pred[j, t]
            actions = np.any(masks[i, t] != masks[j, t], axis=1)
            margin = margins[i, t, changed]
            before, after = pred[i, t] == labels, pred[j, t] == labels
            rows.append({"control": a, "family": b, "target": t, "clips": len(ids),
                         "changed_masks": int(actions.sum()), "changed_lengths": 0,
                         "changed_predictions": int(changed.sum()), "same_mask_flips": int((changed & ~actions).sum()),
                         "correct_to_wrong": int((before & ~after).sum()), "wrong_to_correct": int((after & ~before).sum()),
                         "tied_control_flips": int((margin == 0).sum()),
                         "max_control_margin_changed": float(margin.max()) if len(margin) else None})
    return rows


def verify(case: str, seed: int, bs: int) -> tuple[Row, list[Row], list[Row]]:
    s = spec(case, seed)
    verify_fit(case, seed)
    rel = f"{case}/seed{seed}"
    folder = BASE / rel
    manifest = MANIFEST / f"{case}.json"
    if digest(manifest) != completed(f"flux/pixels/{case}-decode")["peak"][-1]["sha256"]:
        raise ValueError(f"Changed identity manifest at {manifest}")
    meta = read(manifest)
    ids, labels = meta["ids"], meta["labels"]
    job = completed(f"flux/{rel}/eval_{bs}")
    archive = folder / f"accuracy_{bs}.npz"
    if job["peak"][-1]["sha256"] != digest(archive):
        raise ValueError(f"Different prediction digest at {archive}")
    tests = preflight(folder / f"eval_{bs}.log", len(s.taus), bs, len(ids))
    h, trials = cohort(folder, bs, len(s.taus), ids, labels)
    outputs = compare(archive, signature(s), ids, labels)
    common: Row = {"case": case, "seed": seed, "bs": bs}
    return ({**common, **tests, "measured_ids_sha256": h},
            [{**common, **r} for r in trials], [{**common, **r} for r in outputs])


def main() -> None:
    data = [verify(c, s, b) for c, s in UNITS for b in BATCHES]
    probes = [r for r, _, _ in data]
    for case, _ in UNITS:
        keys = {r["measured_ids_sha256"] for r in probes if r["case"] == case}
        if len(keys) != 1:
            raise ValueError(f"Timing cohort differs across batch sizes or seeds for {case}")
    repeats = [r for _, rows, _ in data for r in rows]
    outputs = [r for _, _, rows in data for r in rows]
    if (len(probes), len(repeats), len(outputs)) != (60, 2304, 768):
        raise ValueError("Incomplete preflight or full prediction grid")
    write_table(OUT / "preflight.csv", probes)
    write_table(OUT / "repeats.csv", repeats)
    write_table(OUT / "paired_outputs.csv", outputs)
    print(json.dumps({"archives": len(probes), "repeat_sets": len(repeats), "comparisons": len(outputs)}))


if __name__ == "__main__":
    main()
