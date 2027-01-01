"""Run the locked study serially. Validate existing completions before resuming work."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .flux_stats import BASE, BATCHES, FAMILIES, SIZES
from .flux_train import verify_fit
from .job import ROOT, digest, record
from .rapid_train import CASES_BY_SPEED, UNITS
from .series import completed, read


def prerequisites() -> None:
    for name in ("pilot_cost", "pilot_transform", "pilot_interleaved"):
        completed(f"flux/{name}")
    if len(read(BASE / "pilot.json")["records"]) != 16:
        raise ValueError("Expected the four-budget, four-batch training pilot")
    for case in CASES_BY_SPEED:
        info = completed(f"flux/pixels/{case}-decode")["peak"][-1]
        if (info["case"] != case or info["clips"] != SIZES[case.split("_")[0]][0]
                or info["sha256"] != digest(BASE / "pixels" / f"{case}.json")):
            raise ValueError(f"Unexpected decode manifest for {case}")
    for case, seed in UNITS:
        verify_fit(case, seed)


def ensure(folder: Path, step: str, module: str, args: list[str]) -> dict:
    stem = (folder / step).relative_to(ROOT).as_posix()
    if not (folder / f"{step}.json").exists():
        record(stem, module, args)
    job = completed(stem)
    script = module.replace(".", "/") + ".py"
    if job["argv"][2:] != [module, *args] or job["source_sha256"][script] != digest(Path(script)):
        raise ValueError(f"Job differs from expected source or arguments at {stem}")
    return job["peak"][-1]


def primary(case: str, seed: int, bs: int) -> int:
    folder = BASE / case / f"seed{seed}"
    args = [case, str(seed), str(bs)]
    size, _, targets = SIZES[case.split("_")[0]]
    result = ensure(folder, f"eval_{bs}", "checks.flux_eval", args)
    if ((result["case"], result["seed"], result["batch"], result["clips"]) != (case, seed, bs, size)
            or digest(folder / f"accuracy_{bs}.npz") != result["sha256"]):
        raise ValueError(f"Evaluation changed at {folder}, batch {bs}")
    timing = ensure(folder, f"matched_{bs}", "checks.flux_timing", args)
    count = targets * len(FAMILIES) * 3
    if (timing["case"], timing["seed"], timing["bs"], timing["validated"]) != (case, seed, bs, count):
        raise ValueError(f"Unexpected primary timing grid at {folder}, batch {bs}")
    return count


def supplement(case: str, seed: int, bs: int) -> int:
    plan = BASE / case / f"seed{seed}" / f"blocks_{bs}.json"
    blocks = json.loads(plan.read_bytes())
    if not blocks:
        return 0
    folder = BASE / "sensitivity" / case / f"seed{seed}"
    args = [case, str(seed), str(bs), "--extra", str(plan)]
    info = ensure(folder, f"extra_{bs}", "checks.flux_timing", args)
    count = len(blocks) * len(FAMILIES)
    if info["validated"] != count:
        raise ValueError(f"Supplemental trials do not cover {plan}")
    return count


def analyze(module: str, args: list[str]) -> None:
    subprocess.run([sys.executable, "-u", "-m", module, *args], check=True)


def main() -> None:
    prerequisites()
    for bs in reversed(BATCHES):
        count = sum(primary(case, seed, bs) for case, seed in UNITS)
        if count != 1728:
            raise ValueError(f"Only {count} trials for batch {bs}")
        analyze("checks.flux_stats", [str(bs)])
        analyze("checks.flux_audit", ["analyze", str(bs)])
        extra = sum(supplement(case, seed, bs) for case, seed in UNITS)
        analyze("checks.flux_audit", ["sensitivity", str(bs)])
        print(json.dumps({"completed_bs": bs, "trials": count, "extra": extra}), flush=True)
    print(json.dumps({"complete": True, "batches": BATCHES, "units": len(UNITS)}))


if __name__ == "__main__":
    main()
