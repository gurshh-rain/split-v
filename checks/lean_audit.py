"""Compare stored outputs to earlier controls and join each repeat to its desktop load readings."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .benchmark_analysis import Row, write_table
from .job import ROOT, digest
from .lean_stats import CASES, OUT, SEEDS, SOURCE, read_result
from .series import read


def inspect(folder: Path) -> list[Row]:
    case, seed = folder.parent.name, int(folder.name[-1])
    path = folder / "accuracy.npz"
    data = read_result(path, case)
    with np.load(path) as heldout:
        if (str(heldout["lock"]) != digest(folder / "locked.json")
                or str(heldout["code"]) != digest(Path("checks/lean_eval.py"))):
            raise ValueError(f"Frozen classifier or pricing record changed at {path}")
    lock = read(folder / "locked.json")
    ids = lock["calibration_ids"] + lock["train_ids"] + lock["reward_ids"]
    if (len(set(ids)) != len(ids) or set(ids).intersection(data.ids) or len(ids) != 2816
            or any(digest(Path(k)) != v for k, v in lock["sha256"].items())):
        raise ValueError(f"Partition or hash mismatch at {folder}")
    if case == "ucf101":
        prior = ROOT / "parallel/accuracy.npz"
    elif case == "ssv2":
        prior = ROOT / "stage4/full/joint.npz"
    else:
        prior = ROOT / f"hmdb51/split{case[-1]}/joint.npz"
    rows: list[Row] = []
    with np.load(prior) as original:
        if (not np.array_equal(data.ids, original["ids"]) or not np.array_equal(data.labels, original["labels"])):
            raise ValueError(f"Incorrect IDs or labels at {prior}")
        for i, tau in enumerate(data.taus):
            if case == "ucf101":
                keys = list(original["keys"])
                rlt = keys.index(f"rlt_0_{tau}")
                rec = keys.index(f"original_{seed}_{tau}")
                rp, rt = original["predictions"][rlt], original["lengths"][rlt]
                pp, pt = original["predictions"][rec], original["lengths"][rec]
            else:
                rp, rt = (original[f"rlt_s{seed}/t{i}__{field}"] for field in ("pred", "tokens"))
                pp, pt = (original[f"splitv_s{seed}/t{i}__{field}"] for field in ("pred", "tokens"))
            fine, lean = data.families.index("fine_rlt"), data.families.index("lean")
            changes: dict[str, int] = {}
            for name, new in (("rlt", fine), ("parallel", lean)):
                old = data.families.index(name)
                for field, array in (("pred", data.predictions), ("length", data.lengths)):
                    changes[f"changed_{name}_{field}"] = int(np.count_nonzero(array[old, i] != array[new, i]))
            if sum(changes.values()):
                raise ValueError(f"Control pair differs for {case}, seed {seed}, tau {tau}")
            rows.append({"case": case, "seed": seed, "target": i, "fraction": data.fractions[i],
                         "n": len(data.ids), "cells_per_pair": 392 * len(data.ids), **changes,
                         "archived_rlt_top1_pct": 100 * float(np.mean(rp == data.labels)),
                         "archived_recurrent_top1_pct": 100 * float(np.mean(pp == data.labels)),
                         "archived_recurrent_tokens": float(pt.mean()),
                         "rlt_pred_vs_archive": int(np.count_nonzero(data.predictions[fine, i] != rp)),
                         "rlt_lengths_vs_archive": int(np.count_nonzero(data.lengths[fine, i] != rt))})
    return rows


def load_checks() -> list[Row]:
    rows: list[Row] = []
    counter: dict[Path, np.ndarray] = {}
    for file in SOURCE.glob("desktop_*.csv"):
        if file.stat().st_size:
            counter[file] = np.loadtxt(file, delimiter=",", skiprows=1, ndmin=2)
    with (OUT / "trials.csv").open(encoding="utf-8") as f:
        for trial in csv.DictReader(f):
            p = SOURCE / trial["case"] / ("seed" + trial["seed"]) / trial["load_file"]
            if p not in counter:
                counter[p] = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
            data = counter[p]
            a, b = int(trial["start_ns"]) / 1e6, int(trial["end_ns"]) / 1e6
            window = data[(data[:, 0] >= a) & (data[:, 0] <= b)]
            slow = [v[(v[:, 0] >= a) & (v[:, 0] <= b)] for k, v in counter.items() if k.name.startswith("desktop_")]
            extra = np.vstack(slow) if slow else np.empty((0, 7))
            if not len(window):
                raise ValueError(f"Unobserved timing window in {p}: {a}, {b}")
            key: Row = {k: trial[k] for k in ("case", "seed", "bs", "index", "name", "repeat", "ms_clip")}
            rows.append({**key, "n": len(window), "invalid": int(window[:, 4].sum()),
                         "cpu_median_pct": float(np.median(window[:, 5])),
                         "other_engine_median_pct": float(np.median(window[:, 2])),
                         "other_engine_max_pct": float(window[:, 2].max()),
                         "desktop_n": len(extra), "simulator_max": int(extra[:, 1].max()) if len(extra) else None,
                         "cad_3d_max": float(extra[:, 4].max()) if len(extra) else None})
    return rows


def main() -> None:
    rows: list[Row] = []
    for case in CASES:
        for seed in SEEDS:
            folder = SOURCE / case / f"seed{seed}"
            if (folder / "accuracy.npz").is_file():
                rows.extend(inspect(folder))
    write_table(OUT / "verification.csv", rows)
    windows = load_checks()
    write_table(OUT / "trial_load.csv", windows)
    print(json.dumps({"targets_across_runs": len(rows), "timing_pairs": len(windows),
                      "verified_decisions_per_implementation_pair": sum(int(row["cells_per_pair"]) for row in rows),
                      "archived_rlt_pred_differences": sum(int(row["rlt_pred_vs_archive"]) for row in rows),
                      "archived_rlt_token_differences": sum(int(row["rlt_lengths_vs_archive"]) for row in rows)}))


if __name__ == "__main__":
    main()
