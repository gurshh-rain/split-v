"""Write one row per original operating point without pairing by observed test costs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from checks.reproduction import POLICIES, REFERENCE, REPRO, TAUS
from splitv.budgets import policy_gflops
from splitv.video_vit import N_FULL, gflops

FRAME = "vpolicy_rho0.4_f1"


def points(prefix: Path, device: str) -> list[dict]:
    result: dict = json.loads(prefix.with_suffix(".json").read_text())
    mapping: dict[float, float] = dict(zip(sorted(map(float, result["splitv_mu"][POLICIES[0]])), TAUS, strict=True))
    rows: list[dict] = []
    with np.load(str(prefix) + "_per_clip.npz") as z:
        for name, settings in result["settings"].items():
            family: str = name.split("@")[0]
            if family not in (*POLICIES, FRAME, "uniform_fine", "uniform_coarse", "rlt", "random_drop",
                              "random_split", "entropy_split") and not family.startswith(("rlt_entropy_", "rlt_cosine_")):
                continue
            sel: float = 0.
            tau: str = ""
            seed: str = ""
            if family in POLICIES:
                sel = policy_gflops(128, 1)
                seed = str(POLICIES.index(family))
                tau = str(mapping[float(name.split("@r")[1])])
            elif family == FRAME:
                sel = 2.05395456
                seed = "0"
            elif "@tau" in name:
                tau = name.split("@tau")[1]
            tok: np.ndarray = z[name + "__tokens"].astype(float)
            correct: np.ndarray = z[name + "__correct"]
            if len(tok) != 3783 or not np.isclose(correct.mean(), settings["acc"]):
                raise ValueError(f"Result mismatch in {device}: {name}")
            rows.append({"platform": device, "setting": name, "seed": seed, "rlt_tau": tau,
                         "n": len(tok), "correct": int(correct.sum()), "top1_pct": 100 * float(correct.mean()),
                         "tokens": float(tok.mean()), "token_reduction_pct": 100 * (1 - float(tok.mean()) / N_FULL),
                         "reported_gflops": settings["gflops"], "selector_matrix_gflops": sel,
                         "common_gflops": float(gflops(tok).mean()) + sel,
                         "evaluation_clips_s_single_pass": settings["clips_per_s"]})
    return rows


def main() -> None:
    rows: list[dict] = points(REFERENCE, "M5") + points(REPRO, "RTX5070")
    path: Path = REPRO.parent / "reference_points.csv"
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"points": len(rows), "output": str(path)}))


if __name__ == "__main__":
    main()
