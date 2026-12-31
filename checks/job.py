"""Run one local experiment. Preserve command, code snapshot, artifacts and device-wide telemetry."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("runs/rtx5070")
ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUTF8": "1",
       "HF_HOME": str(Path("data/hf").resolve()), "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
       "TORCH_FORCE_WEIGHTS_ONLY_LOAD": "1", "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"}
GPU = ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm",
       "--format=csv,noheader,nounits", "--loop-ms=1000"]


def digest(file: Path) -> str:
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def snapshot() -> dict[str, str]:
    store: Path = ROOT / "sources"
    store.mkdir(exist_ok=True, parents=True)
    paths: list[Path] = sorted(p for d in ("splitv", "checks") for p in Path(d).glob("*.py"))
    paths.append(Path("records/ucf101-train-lengths.json"))
    hashes: dict[str, str] = {p.as_posix(): digest(p) for p in paths}
    for filename, key in hashes.items():
        target: Path = store / f"{key}{Path(filename).suffix}"
        if not target.exists():
            target.write_bytes(Path(filename).read_bytes())
        if digest(target) != key:
            raise OSError(f"Source changed during snapshot of {filename}")
    return hashes


def telemetry(file: Path) -> dict[str, float]:
    with file.open("r", encoding="utf-8") as handle:
        samples: list[list[str]] = list(csv.reader(handle))
    if not samples or any(len(row) != 6 for row in samples):
        raise ValueError(f"Incomplete nvidia-smi readings in {file}")
    util: list[float] = [float(row[1]) for row in samples]
    return {"samples": len(samples), "gpu_pct_mean": statistics.mean(util),
            "gpu_pct_p50": statistics.median(util), "gpu_mib_max": max(float(r[2]) for r in samples),
            "power_w_mean": statistics.mean(float(r[3]) for r in samples),
            "temperature_c_max": max(float(r[4]) for r in samples)}


def record(name: str, module: str, args: list[str]) -> None:
    base: Path = ROOT / name
    if not base.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError(f"Run {name} must be under {ROOT}")
    base.parent.mkdir(exist_ok=True, parents=True)
    log, meta, csv_path = (Path(str(base) + suffix) for suffix in (".log", ".json", ".gpu.csv"))
    cmd: list[str] = [sys.executable, "-m", module, *args]
    inputs: list[Path] = [Path(x) for x in args if x.endswith((".pt", ".json")) and Path(x).is_file()]
    info: dict = {"argv": cmd, "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  "branch": subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
                  "source_sha256": snapshot(), "inputs": {str(p): digest(p) for p in inputs},
                  "environment": ENV, "python": sys.version, "sampling": GPU,
                  "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,power.limit,memory.free",
                                                  "--format=csv,noheader"], text=True).strip(),
                  "started": datetime.now().astimezone().isoformat()}
    with meta.open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(json.dumps({"starting": name, "module": module, "log": str(log)}), flush=True)
    start: float = time.perf_counter()
    with csv_path.open("xb") as meter, log.open("xb") as output:
        sampler: subprocess.Popen = subprocess.Popen(GPU, stdout=meter, stderr=output)
        try:
            child: subprocess.CompletedProcess = subprocess.run(cmd, env={**os.environ, **ENV}, stdout=output,
                                                               stderr=subprocess.STDOUT, check=False)
        finally:
            sampler.terminate()
            sampler.wait(timeout=15)
    completed: dict = {**info, "wall_seconds": time.perf_counter() - start,
                       "end": datetime.now().astimezone().isoformat(), "exit_code": child.returncode}
    meta.write_text(json.dumps(completed, indent=2), encoding="utf-8")
    if child.returncode:
        tail: str = log.read_text("utf-8")[-2000:]
        print(json.dumps({"failed": name, "exit_code": child.returncode, "log": str(log), "tail": tail}),
              file=sys.stderr, flush=True)
        raise subprocess.CalledProcessError(child.returncode, cmd, output=tail)
    products: list[Path] = []
    if "--out" in args and "--name" in args:
        products.append(Path(args[args.index("--out") + 1]) / args[args.index("--name") + 1])
    stats: dict = telemetry(csv_path)
    results: dict = {"device": stats, "outputs": {str(p): digest(p) for p in products},
                     "peak": [json.loads(line) for line in log.read_text("utf-8").splitlines()
                              if line.startswith('{"peak_allocated_bytes"')]}
    meta.write_text(json.dumps({**completed, **results}, indent=2), encoding="utf-8")
    print(json.dumps({"completed": name, "wall_seconds": completed["wall_seconds"], **results}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("module")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    record(options.name, options.module, options.args)


if __name__ == "__main__":
    main()
