"""Score the exact 448 measured clips separately and preserve batch-specific prediction drift."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lean_tables import CASES, NAMES, RAW, Row, save


def main() -> None:
    results: list[Row] = []
    audits: list[Row] = []
    for case in CASES:
        splits = [case] if case != "hmdb51" else [f"hmdb51_{n}" for n in (1, 2, 3)]
        targets = range(4 if case == "ssv2" else 7)
        for bs in (1, 8, 32):
            accuracy: list[np.ndarray] = []
            identifiers: list[list[str]] = []
            for split in splits:
                seeds: list[np.ndarray] = []
                for seed in range(3):
                    base = RAW / split / f"seed{seed}"
                    with np.load(base / "accuracy.npz") as z:
                        index = {name: i for i, name in enumerate(z["ids"])}
                        family = list(z["families"])
                        truth, pred, lengths = z["labels"], z["predictions"], z["lengths"]
                    cube = np.zeros((len(NAMES), len(targets), 448))
                    for i, name in enumerate(NAMES):
                        for t in targets:
                            path = base / "timing" / f"{bs}_{t}_{name}_0.json"
                            raw = json.loads(path.read_bytes())
                            ids = raw["ids"]
                            if not (seed or i or t):
                                identifiers.append(ids)
                            if ids != identifiers[-1]:
                                raise ValueError(f"Measured IDs differ at {path}")
                            subset = [index[k] for k in ids]
                            labels = truth[subset]
                            if labels.tolist() != raw["labels"]:
                                raise ValueError(f"Wrong measured labels at {path}")
                            cube[i, t] = (np.asarray(raw["predictions"]) == labels) * 100.
                            f = family.index(name)
                            audits.append({"case": split, "seed": seed, "bs": bs, "family": name, "target": t,
                                           "prediction_changes": int(np.sum(raw["predictions"] != pred[f, t, subset])),
                                           "length_changes": int(np.sum(raw["lengths"] != lengths[f, t, subset]))})
                    seeds.append(cube)
                accuracy.append(np.mean(seeds, 0))
            names = [name.rsplit("_c", 1)[0] if case == "ucf101" else name
                     for group in identifiers for name in group]
            unique, inv = np.unique(names, return_inverse=True)
            n = len(unique)
            rng = np.random.default_rng(0)
            ix = rng.integers(0, n, (2000, n)) + n * np.arange(2000)[:, None]
            counts = np.bincount(ix.ravel(), minlength=2000 * n).reshape(2000, n)
            values = np.mean(accuracy, 0)
            draws: list[np.ndarray] = []
            for group, array in zip(inv.reshape(len(splits), 448), accuracy, strict=True):
                weights = counts[:, group].astype(np.float64)
                scores = weights @ array.reshape(-1, 448).T / weights.sum(1, keepdims=True)
                draws.append(scores.reshape(2000, len(NAMES), len(targets)))
            pairs = np.mean(draws, 0)
            for baseline in ("fine_rlt", "parallel"):
                j = NAMES.index(baseline)
                for i, name in enumerate(NAMES):
                    if i == j:
                        continue
                    for t in targets:
                        lo, hi = np.percentile(pairs[:, i, t] - pairs[:, j, t], [2.5, 97.5])
                        results.append({"case": case, "bs": bs, "family": name, "target": t, "baseline": baseline,
                                        "clips_per_split": 448, "groups": n, "top1_pct": values[i, t].mean(),
                                        "baseline_pct": values[j, t].mean(),
                                        "gap_pp": (values[i, t] - values[j, t]).mean(), "lo_pp": lo, "hi_pp": hi})
    save("timed_accuracy.csv", results)
    save("batch_drift.csv", audits)


if __name__ == "__main__":
    main()
