"""Check package hashes and recover primary paired gaps from the saved per-video predictions."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

BASE = Path(__file__).resolve().parent
RUNS = BASE / "outputs/results/runs/rtx5070"
Scores = NDArray[np.float64]
Identities = NDArray[np.str_]


class Cohort(NamedTuple):
    ids: Identities
    delta: Scores


def verify_hashes() -> None:
    with (BASE / "SHA256SUMS.csv").open(encoding="utf-8", newline="") as table:
        entries: list[dict[str, str]] = list(csv.DictReader(table))
    if not entries or len(entries) != len({row["path"] for row in entries}):
        raise ValueError("Empty checksum table or duplicate file path")
    for row in entries:
        path: Path = (BASE / row["path"]).resolve()
        if not path.is_relative_to(BASE) or path.stat().st_size != int(row["bytes"]):
            raise ValueError(f"Unexpected location or length for {path}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {path}")
    print(f"Verified all {len(entries)} listed files.")


def paired(folder: Path, videos: int, targets: int) -> Cohort:
    """Match both methods within each seed and budget before resampling clips."""
    meta = json.loads((folder / "joint.json").read_text(encoding="utf-8"))
    if meta["phase"] != "final" or len(meta["grid"]) != targets or meta["n"] != videos:
        raise ValueError(f"Wrong evaluation protocol in {folder}")
    with np.load(folder / "joint.npz", allow_pickle=False) as archive:
        ids: Identities = archive["ids"]
        labels: NDArray[np.int64] = archive["labels"]
        calibration: set[str] = set(meta["calibration_ids"])
        if (ids.shape != (videos,) or labels.shape != ids.shape or len(set(ids)) != videos
                or len(calibration) != 512 or calibration.intersection(ids)):
            raise ValueError(f"Incorrect identities or calibration overlap in {folder}")
        differences: list[Scores] = []
        for seed in range(3):
            rlt: str = "rlt" if meta["protocol"]["corpus"] == "ucf101" else f"rlt_s{seed}"
            for i in range(targets):
                learned: Scores = (archive[f"splitv_s{seed}/t{i}__pred"] == labels).astype(float)
                baseline: Scores = (archive[f"{rlt}/t{i}__pred"] == labels).astype(float)
                differences.append(100 * (learned - baseline))
    return Cohort(ids, np.mean(differences, axis=0))


def interval(cohorts: list[Cohort]) -> Scores:
    """Resample a shared video ID once across HMDB51 splits, then average the split estimates."""
    unique: Identities = np.unique(np.concatenate([part.ids for part in cohorts]))
    population: Identities = cohorts[0].ids if len(cohorts) == 1 else unique
    rows: dict[str, int] = {str(name): i for i, name in enumerate(population)}
    values: Scores = np.full((len(cohorts), len(population)), np.nan)
    for i, part in enumerate(cohorts):
        values[i, [rows[str(name)] for name in part.ids]] = part.delta
    rng: np.random.Generator = np.random.default_rng(0)
    draws: list[Scores] = []
    for _ in range(50):
        sample: NDArray[np.int64] = rng.integers(len(population), size=(40, len(population)))
        draws.append(np.nanmean(values[:, sample], axis=2).mean(axis=0))
    return np.array([np.nanmean(values, axis=1).mean(), *np.percentile(np.concatenate(draws), [2.5, 97.5])])


def compare(dataset: str, observed: Scores, expected: dict[str, float]) -> None:
    np.testing.assert_allclose(observed, [expected[k] for k in ("mean", "lo", "hi")],
                               atol=1e-9, rtol=0, err_msg=f"Paired estimate mismatch on {dataset}")
    print(f"{dataset} {observed[0]:+.3f} pp, 95% CI [{observed[1]:+.3f}, {observed[2]:+.3f}]")


def main() -> None:
    verify_hashes()
    ucf: Path = RUNS / "stage3/final"
    ss: Path = RUNS / "stage4/full"
    hmdb: Path = RUNS / "hmdb51"
    ucf_stats = json.loads((ucf / "details.json").read_text(encoding="utf-8"))
    ss_stats = json.loads((ss / "results.json").read_text(encoding="utf-8"))
    hmdb_stats = json.loads((hmdb / "results.json").read_text(encoding="utf-8"))
    compare("UCF101", interval([paired(ucf, 3783, 7)]), ucf_stats["vs_rlt"]["gap_pp"])
    compare("SSv2", interval([paired(ss, 24777, 4)]), ss_stats["gap_pp"])
    splits = [paired(hmdb / f"split{i}", 1530, 7) for i in (1, 2, 3)]
    compare("HMDB51", interval(splits), hmdb_stats["vs_rlt"]["gap_pp"])


if __name__ == "__main__":
    main()
