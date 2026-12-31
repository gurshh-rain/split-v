"""Single-device experiment queue with per-fit locks, isolated measurements and verified resumption."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .job import ROOT, digest, record
from .series import SEEDS, completed, read, splitv, verify_reproduction

OUT = ROOT / "lean"
PLAN = ("ucf101", "hmdb51_1", "ssv2", "hmdb51_2", "hmdb51_3")


def task(stem: str, module: str, arguments: list[str]) -> None:
    path = OUT / (stem + ".json")
    key = "lean/" + stem
    if not path.exists():
        record(key, module, arguments)
    meta = completed(key)
    if meta["argv"][2:] != [module, *arguments]:
        raise ValueError(f"Different job at {path}")
    for src, sha in meta["source_sha256"].items():
        if src in (module.replace(".", "/") + ".py", "splitv/fast_pack.py", "splitv/lean_features.py",
                   "splitv/lean_student.py", "checks/lean_data.py", "checks/lean_infer.py") and digest(Path(src)) != sha:
            raise ValueError(f"Check changed source {src} at {path}")


def base(case: str, seed: int) -> None:
    if case == "ucf101":
        return
    folder = OUT / case / f"seed{seed}"
    key = "stage4/full" if case == "ssv2" else f"hmdb51/split{case[-1]}"
    name = f"backbone_s{seed}"
    completed(f"{key}/{name}")
    backbone = ROOT / key / (name + ".pt")
    extra = ["--no-memory", "--holdout"] if case == "ssv2" else ["--no-memory"]
    splitv(folder, "memoryless", backbone, seed, "D", "base", extra)


def lock_sources() -> None:
    paths = [OUT / "design.json", OUT / "verified.json", *Path("splitv").glob("*.py"),
             *(Path("checks") / f"lean_{name}.py" for name in ("fit", "gate", "infer", "data", "timing", "eval"))]
    hashes = {p.as_posix(): digest(p) for p in paths}
    target = OUT / "sources.json"
    if not target.exists():
        with target.open("x", encoding="utf-8") as f:
            json.dump(hashes, f, indent=2)
    if read(target) != hashes:
        raise ValueError(f"A frozen file changed; review {target}")


def score(case: str, seed: int) -> None:
    lock_sources()
    base(case, seed)
    key = f"{case}/seed{seed}"
    args = [case, str(seed)]
    task(key + "/distill", "checks.lean_fit", args)
    folder = OUT / key
    lock = read(folder / "locked.json")
    for name, expected in lock["sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Fitting inputs or model changed: {name}")
    task(key + "/test", "checks.lean_eval", args)
    if not (folder / "accuracy.npz").exists():
        raise FileNotFoundError(folder / "accuracy.npz")
    subprocess.run([sys.executable, "-m", "checks.lean_stats"], check=True)


def benchmark(case: str, seed: int) -> None:
    lock_sources()
    key = f"{case}/seed{seed}"
    completed(f"lean/{key}/test")
    task(key + "/matched", "checks.lean_timing", [case, str(seed)])
    if not (OUT / key / "timing_pairs.csv").is_file():
        raise FileNotFoundError(OUT / key / "timing_pairs.csv")
    subprocess.run([sys.executable, "-m", "checks.lean_summary"], check=True)


def main() -> None:
    print(json.dumps({"pid": os.getpid(), "start_ns": time.time_ns()}))
    verify_reproduction()
    completed("lean/gate")
    lock_sources()
    task("ablation", "checks.lean_ablation", [])
    # Run representative held-out jobs early. Never overlap a timed GPU job with another fit.
    score("hmdb51_1", 0)
    score("ucf101", 0)
    benchmark("hmdb51_1", 0)
    score("ssv2", 0)
    for seed in SEEDS:
        for case in PLAN:
            if seed or case not in ("hmdb51_1", "ucf101", "ssv2"):
                score(case, seed)
    for seed in SEEDS:
        for case in PLAN:
            if case != "hmdb51_1" or seed:
                benchmark(case, seed)
    print(json.dumps({"complete": True, "end_ns": time.time_ns()}))


if __name__ == "__main__":
    main()
