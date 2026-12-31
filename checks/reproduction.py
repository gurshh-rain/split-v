"""Verify the original paired curve on identical videos. All gaps are percentage points."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple, TypedDict

import numpy as np
from numpy.typing import NDArray

REFERENCE = Path("runs/phase2_ucf101/eval_phase4_seeds")
REPRO = Path("runs/rtx5070/stage0/eval_cuda_repro")
TAUS = (0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0.025)
POLICIES = ("splitv_rho0.4_kl", "splitv_rho0.4_kl_s1", "splitv_rho0.4_kl_s2")
Curve = NDArray[np.float64]


class Gap(TypedDict):
    mean: float
    lo: float
    hi: float


class Grid(NamedTuple):
    labels: NDArray[np.int64]
    full: Curve
    rlt: Curve
    policy: Curve
    budgets: list[float]
    rlt_tokens: Curve
    policy_tokens: Curve


def bootstrap(clip_delta: Curve) -> Gap:
    """Resample paired videos, preserving all budgets and seeds within a video."""
    if clip_delta.ndim != 1 or not len(clip_delta) or not np.isfinite(clip_delta).all():
        raise ValueError("Expected one finite difference per paired video")
    rng: np.random.Generator = np.random.default_rng(0)
    n: int = len(clip_delta)
    rep: Curve = np.concatenate([clip_delta[rng.integers(0, n, (50, n))].mean(1) for _ in range(40)])
    low, high = np.percentile(rep, (2.5, 97.5))
    return Gap(mean=float(clip_delta.mean()), lo=float(low), hi=float(high))


def read_grid(prefix: Path) -> Grid:
    knobs: dict[str, dict[str, float]] = json.loads(prefix.with_suffix(".json").read_text())["splitv_mu"]
    budgets: list[float] = sorted(map(float, knobs[POLICIES[0]]))
    if len(budgets) != len(TAUS) or any(sorted(map(float, knobs[p])) != budgets for p in POLICIES):
        raise ValueError(f"Missing calibrated operating points at {prefix}")
    # Thresholds were supplied in ascending order. Fixed training-derived fractions fall as tau rises.
    with np.load(str(prefix) + "_per_clip.npz") as z:
        def array(key: str) -> Curve:
            values: Curve = z[key].astype(np.float64)
            if values.shape != (3783,):
                raise ValueError(f"{prefix} {key}: expected 3,783 videos, got {values.shape}")
            return values

        def policy(metric: str) -> Curve:
            return np.array([[array(f"{name}@r{f}__{metric}") for f in budgets] for name in POLICIES])

        def rlt(metric: str) -> Curve:
            return np.array([array(f"rlt@tau{t}__{metric}") for t in TAUS])

        return Grid(z["labels"], array("uniform_fine__correct"), rlt("correct"), policy("correct"),
                    budgets, rlt("tokens"), policy("tokens"))


def describe(grid: Grid) -> dict:
    delta: Curve = (grid.policy - grid.rlt) * 100
    return {
        "full_pct": float(100 * grid.full.mean()),
        "rlt04_pct": float(100 * grid.rlt[TAUS.index(0.4)].mean()),
        "gap_pp": bootstrap(delta.mean((0, 1))),
        "seed_gaps_pp": [bootstrap(seed.mean(0)) for seed in delta],
        "curve": [{"tau": t, "train_target": grid.budgets[i],
                   "rlt_pct": float(grid.rlt[i].mean() * 100),
                   "policy_pct": float(grid.policy[:, i].mean() * 100),
                   "policy_seed_pct": (grid.policy[:, i].mean(1) * 100).tolist(),
                   "rlt_tokens": float(grid.rlt_tokens[i].mean()),
                   "policy_seed_tokens": grid.policy_tokens[:, i].mean(1).tolist(),
                   "gap_pp": bootstrap(delta[:, i].mean(0))}
                  for i, t in enumerate(TAUS)]
    }


def compare(mac: Grid, cuda: Grid) -> dict:
    if not np.array_equal(mac.labels, cuda.labels):
        raise ValueError("Original and CUDA label vectors differ")
    a, b = describe(mac), describe(cuda)
    gates: dict[str, bool] = {
        "full": abs(b["full_pct"] - 95.35) <= 0.1,
        "rlt04": abs(b["rlt04_pct"] - 94.26) <= 0.1,
        "mean_lead": abs(b["gap_pp"]["mean"] - 0.46) <= 0.1,
    }
    return {"m5": a, "cuda": b, "gates": gates, "pass": all(gates.values()),
            "close_definition": "Absolute distance from +0.46 <= 0.10 pp (investigator definition)",
            "paired_lead_shift_pp": bootstrap(100 * ((cuda.policy - cuda.rlt) -
                                                     (mac.policy - mac.rlt)).mean((0, 1))),
            "full_correctness_changes": int((mac.full != cuda.full).sum()),
            "rlt_correctness_changes": (mac.rlt != cuda.rlt).sum(1).tolist(),
            "policy_correctness_changes": (mac.policy != cuda.policy).sum(2).tolist()}


def main() -> None:
    result: dict = compare(read_grid(REFERENCE), read_grid(REPRO))
    path: Path = REPRO.parent / "gate.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({k: result[k] for k in ("gates", "pass", "paired_lead_shift_pp")}))
    if not result["pass"]:
        raise RuntimeError(f"Reproduction outside tolerance. Inspect {path} before training.")


if __name__ == "__main__":
    main()
