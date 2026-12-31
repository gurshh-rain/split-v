"""Export the completed study from the repository root with python -m checks.export_study.

Archived commands retain their original paths. Job and checkpoint indexes use present repository
paths. The checksum manifest is relative to the output directory and excludes itself. No model
weights, video files, papers or live evaluation code are executed during export.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Literal, NamedTuple
from zipfile import ZipFile

import numpy as np

from splitv.video_vit import N_FULL, gflops

from .job import ROOT, digest, telemetry
from .series import ORIG, SEEDS, read

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO.parent
AUDIT = ROOT / "stage1_header_audit"
UCF = ROOT / "stage3/final"
HMDB = ROOT / "hmdb51"
SS = ROOT / "stage4"
SPEED = ROOT / "stage5"
SOURCES = ROOT / "sources"
REFERENCE = ("camera_motion.npz", "eval_phase4_seeds.json", "eval_phase4_seeds_per_clip.npz",
             "timing_breakdown.json", "phase4_splitv_rho0.4_kl.log", "time_breakdown.log")
PLOTS = ("reference_tokens", "reference_compute", "reference_training", "dev_recipes", "dev_architecture",
         "dev_adaptation", "hmdb51_splits", "transfer_generalization", "transfer_camera", "ssv2_development",
         "ssv2_validation", "cuda_latency", "cuda_throughput", "platform_latency", "cuda_speedup", "cuda_packing",
         "cuda_memory", "cuda_breakdown")
TELEMETRY = ("samples", "gpu_pct_mean", "gpu_pct_p50", "gpu_mib_max", "power_w_mean", "temperature_c_max")
Status = Literal["included", "superseded", "integration", "preflight", "failed", "interrupted"]
Row = dict[str, str | int | float | None]


class Run(NamedTuple):
    path: Path
    status: Status
    metadata: dict


def local(path: Path) -> Path:
    """Reject absolute, parent-relative, redirected or empty source paths before opening them."""
    if (path.anchor or ".." in path.parts or path.resolve() != REPO / path
            or not path.is_file() or not path.stat().st_size):
        raise ValueError(f"Missing, empty or unsafe study file: {path}")
    return path


def verify(path: Path, expected: str) -> None:
    if digest(local(path)) != expected.lower():
        raise ValueError(f"SHA-256 mismatch at {path}")


def verify_map(hashes: dict[str, str]) -> None:
    for filename, key in hashes.items():
        verify(Path(filename), key)


def load_run(path: Path) -> Run:
    data: dict = read(local(path))
    status: Status
    if "failed" in path.parts:
        if data.get("exit_code") is None:
            interrupt: dict = read(local(path.parent / "interrupt.json"))
            if interrupt["status"] != "interrupted" or not interrupt["session_exit_code"]:
                raise ValueError(f"Unconfirmed interrupted run at {path}")
            partial: Path = path.with_suffix(".pt")
            if interrupt["checkpoint_sha256"] is not None:
                verify(partial, interrupt["checkpoint_sha256"])
            elif partial.exists():
                raise ValueError(f"Unrecorded partial checkpoint at {partial}")
            status = "interrupted"
        elif data["exit_code"] != 0:
            status = "failed"
        else:
            raise ValueError(f"Successful run in failure archive: {path}")
    elif data.get("exit_code") != 0 or "end" not in data:
        raise RuntimeError(f"Wait for the active run or resolve the failure before export: {path}")
    elif path.is_relative_to(AUDIT):
        status = "superseded"
    elif path.is_relative_to(ROOT / "integration"):
        status = "integration"
    elif path.is_relative_to(ROOT / "preflight"):
        status = "preflight"
    else:
        status = "included"
    return Run(path, status, data)


def current_path(run: Run, filename: str) -> Path:
    """The first Stage 1 folder was archived before repeating the corrected experiment."""
    path: Path = Path(filename)
    original: Path = ROOT / "stage1"
    if run.path.is_relative_to(AUDIT) and path.is_relative_to(original):
        return AUDIT / path.relative_to(original)
    return path


def run_row(run: Run) -> Row:
    path, status, data = run
    argv: list[str] = data["argv"]
    module: str = argv[argv.index("-m") + 1]
    log: Path = local(path.with_suffix(".log"))
    samples: Path = path.with_suffix(".gpu.csv")
    stats: dict[str, float] = {} if module == "splitv.eval_video" else telemetry(local(samples))
    if "device" in data and data["device"] != stats:
        raise ValueError(f"Telemetry summary differs from the samples in {samples}")
    peak: dict[str, int] = data["peak"][0] if data.get("peak") else {}
    saved: list[str] = re.findall(r"^saved .+\.pt \(([\d.]+) min\)", log.read_text("utf-8-sig"), re.MULTILINE)
    checkpoint: Path = path.with_suffix(".pt")
    if "--name" in argv and data.get("exit_code") == 0:
        if len(saved) != 1 or len(data["outputs"]) != 1 or current_path(run, next(iter(data["outputs"]))) != checkpoint:
            raise ValueError(f"Missing or ambiguous training result at {path}")
    # Stage 0's PowerShell recorder stored the arguments starting with -m.
    command: list[str] = ["python", *argv] if argv[0] == "-m" else argv
    return {"run": path.relative_to(ROOT).with_suffix("").as_posix(), "status": status, "module": module,
            "seed": argv[argv.index("--seed") + 1] if "--seed" in argv else None,
            "started": data["started"], "end": data.get("end"), "exit_code": data.get("exit_code"),
            "wall_seconds": data.get("wall_seconds"), "script_minutes": saved[0] if saved else None,
            "peak_allocated_bytes": peak.get("peak_allocated_bytes"),
            "peak_reserved_bytes": peak.get("peak_reserved_bytes"),
            **{key: stats.get(key) for key in TELEMETRY}, "gpu": data["gpu"],
            "checkpoint": checkpoint.as_posix() if checkpoint.exists() else None,
            "checkpoint_sha256": digest(local(checkpoint)) if checkpoint.exists() else None,
            "git_head": data["git_head"], "branch": data["branch"], "command": subprocess.list2cmdline(command),
            "metadata": path.as_posix(), "log": log.as_posix(), "telemetry": samples.as_posix() if stats else None}


def verify_runs(runs: list[Run]) -> None:
    hashes: set[tuple[Path, str]] = set()
    for run in runs:
        for field in ("inputs", "outputs"):
            for filename, key in run.metadata.get(field, {}).items():
                hashes.add((current_path(run, filename), key))
        for name, key in run.metadata.get("source_sha256", {}).items():
            if not re.fullmatch(r"[0-9a-f]{64}", key):
                raise ValueError(f"Malformed source hash in {run.path}")
            hashes.add((SOURCES / (key + Path(name).suffix), key))
        if run.metadata.get("exit_code") == 0 and "--output" in run.metadata["argv"]:
            args: list[str] = run.metadata["argv"]
            output: Path = current_path(run, args[args.index("--output") + 1])
            if output.suffix == ".jsonl":
                local(output)
            else:
                local(output.with_suffix(".json"))
                local(output.with_suffix(".npz"))
    for source, expected in sorted(hashes):
        verify(source, expected)


def original_sources() -> dict[Path, bytes]:
    """The original PowerShell launch recorded SHA-256 of Windows working-tree files before archiving began."""
    stage: dict = read(local(ROOT / "stage0/stage0-eval.json"))
    revision: str = stage["git_head"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"Invalid Stage 0 revision: {revision}")
    extra: dict[Path, bytes] = {}
    for entry in stage["script_hashes"]:
        name, key = entry.lower().split()
        if not re.fullmatch(r"\w+\.py", name) or not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError(f"Invalid Stage 0 source record: {entry}")
        target: Path = SOURCES / (key + ".py")
        if target.exists():
            verify(target, key)
        else:
            raw: bytes = subprocess.check_output(["git", "cat-file", "blob", f"{revision}:splitv/{name}"])
            source: bytes = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            if hashlib.sha256(source).hexdigest() != key:
                raise ValueError(f"Cannot reproduce archived Windows source: {name}")
            extra[target] = source
    return extra


def checkpoint_rows(jobs: list[Row]) -> list[Row]:
    setup: dict = read(local(Path("records/2026-12-26.json")))
    verify_map(setup["sha256"])
    ss: dict = read(local(Path("records/ssv2.json")))
    backbones: list[tuple[str, str, str]] = [
        (setup["hf"]["repo"], setup["hf"]["revision"], setup["hf"]["model_sha256"]),
        (ss["checkpoint"], ss["revision"], "e3a1aa3caef3828c9c3bc3240f7d2023d037962c0952db6d702779d05bbe5e09")]
    rows: list[Row] = []
    for repo, revision, key in backbones:
        weight = Path("data/hf/hub") / ("models--" + repo.replace("/", "--")) / "snapshots" / revision / "pytorch_model.bin"
        verify(weight, key)
        rows.append({"status": "pretrained", "run": repo, "path": weight.as_posix(), "sha256": key})
    for ref in read(local(Path("records/m5-inputs.json"))):
        path: Path = ORIG / ref["name"]
        verify(path, ref["sha256"])
        if path.suffix == ".pt":
            rows.append({"status": "reference", "run": "M5", "path": path.as_posix(), "sha256": ref["sha256"]})
    rows.extend({"status": row["status"], "run": row["run"], "path": row["checkpoint"],
                 "sha256": row["checkpoint_sha256"]} for row in jobs if row["checkpoint"])
    return rows


def verify_joint(folder: Path, phase: str, size: int, heads: int) -> None:
    lock: Path = local(folder / "locked.json")
    config: dict = read(lock)
    verify_map(config["sha256"])
    raw: dict = read(local(folder / "joint.json"))
    local(folder / "joint.npz")
    if (config["phase"] != phase or raw["phase"] != phase or raw["n"] != size or len(config["heads"]) != heads
            or raw["lock_sha256"] != digest(lock) or config["protocol"] != raw["protocol"]):
        raise ValueError(f"Joint predictions inconsistent with locked experiment at {folder}")


def joint_points(folder: Path, classes: int) -> list[Row]:
    """Reconstruct the reported metrics from class predictions and lengths without model execution."""
    meta: dict = read(local(folder / "joint.json"))
    points: list[Row] = []
    size: int = meta["n"]
    with np.load(local(folder / "joint.npz"), allow_pickle=False) as data:
        ids, labels = data["ids"], data["labels"]
        fit: set[str] = set(meta["calibration_ids"])
        if (ids.shape != (size,) or labels.shape != (size,) or len(set(ids)) != size
                or len(fit) != 512 or fit.intersection(ids) or set(labels) != set(range(classes))):
            raise ValueError(f"Invalid IDs, labels or calibration overlap in {folder}")
        for name, reported in meta["settings"].items():
            pred, tokens = data[name + "__pred"], data[name + "__tokens"]
            if (pred.shape != (size,) or tokens.shape != (size,) or pred.min() < 0 or pred.max() >= classes
                    or tokens.min() < 1 or tokens.max() > N_FULL
                    or not np.array_equal(data[name + "__correct"], pred == labels)):
                raise ValueError(f"Invalid class predictions or token counts for {folder}/{name}")
            head, _, target = name.partition("/")
            budget = meta["grid"][int(target.removeprefix("t"))] if target else None
            selection: float = meta["selection_gflops"][head]
            metrics = {"accuracy": float((pred == labels).mean()), "tokens": float(tokens.mean()),
                       "reduction": 1 - float(tokens.mean()) / N_FULL,
                       "gflops": float(gflops(tokens, num_classes=classes).mean()) + selection}
            for metric, value in metrics.items():
                np.testing.assert_allclose(value, reported[metric], rtol=0, atol=1e-9,
                                           err_msg=f"Metric mismatch at {folder}/{name}/{metric}")
            points.append({"run": folder.relative_to(ROOT).as_posix(), "phase": meta["phase"], "clips": size,
                           "classes": classes, "setting": name, "tau": budget["tau"] if budget else None,
                           "fit_rlt_fraction": budget["fraction"] if budget else None,
                           "top1_pct": 100 * metrics["accuracy"], "tokens": metrics["tokens"],
                           "reduction_pct": 100 * metrics["reduction"], "selection_gflops": selection,
                           "total_gflops": metrics["gflops"]})
    return points


def verify_reference_results() -> None:
    if not read(local(ROOT / "stage0/gate.json"))["pass"]:
        raise RuntimeError("Stage 0 gate did not pass")
    local(ROOT / "stage0/eval_cuda_repro_per_clip.npz")
    decision: Path = local(ROOT / "stage3/decision.json")
    verify_map(read(decision)["stages_sha256"])
    details: dict = read(local(UCF / "details.json"))
    for name, key in details["inputs_sha256"].items():
        verify((ORIG if name == "camera_motion.npz" else UCF) / name, key)
    for record in (UCF / "recipe.json", UCF / "results.json", HMDB / "recipe.json"):
        verify(decision, read(local(record))["decision_sha256"])
    verify_joint(UCF, "final", 3783, 8)
    if not details["primary_verified"] or details["seeds"] != list(SEEDS):
        raise ValueError("Final UCF101 results are unverified")
    hmdb: dict = read(local(HMDB / "results.json"))
    if hmdb["seeds"] != list(SEEDS) or hmdb["splits"] != [1, 2, 3] or hmdb["n"] != 4590:
        raise ValueError("Expected all three official HMDB51 splits with three seeds")
    analysis: Path = local(HMDB / "analysis_lock.json")
    verify(analysis, hmdb["analysis_lock_sha256"])
    verify_map(read(analysis)["locks"])
    verify(HMDB / "recipe.json", read(analysis)["recipe_sha256"])
    verify(Path("records/hmdb51.json"), read(HMDB / "recipe.json")["intake_sha256"])
    for split in hmdb["splits"]:
        verify_joint(HMDB / f"split{split}", "final", 1530, 15)
    for name, count in (("trials", 516), ("attention", 42)):
        with local(SPEED / f"{name}.jsonl").open(encoding="utf-8") as stream:
            trials = [json.loads(line) for line in stream]
        ids = {(r["bs"], r["layout"], r["method"], r["trial"]) for r in trials}
        if len(trials) != count or len(ids) != count or {r["trial"] for r in trials} != {0, 1, 2}:
            raise ValueError(f"Missing or duplicate CUDA trials in {name}")


def verify_transfer(folder: Path, phase: str, size: int, seeds: tuple[int, ...]) -> None:
    verify_joint(folder, phase, size, 5 * len(seeds))
    summary: dict = read(local(folder / "results.json"))
    if (summary["n"] != size or summary["phase"] != phase or summary["seeds"] != list(seeds)
            or len(summary["curve"]) != 4):
        raise ValueError(f"Expected the complete prespecified SSv2 comparison at {folder}")
    if folder.name != "full_dev":
        verify_map(read(local(folder / "analysis_lock.json")))
        local(folder / "motion_views.npz")
        if set(summary["camera"]["groups"]) != {"still", "middle", "moving"}:
            raise ValueError(f"Camera analysis incomplete under {folder}")


def verify_completion(runs: list[Run]) -> None:
    """Check the locked recipe used here. Scientific adoption criteria may legitimately fail."""
    verify_reference_results()
    verify_map(read(local(SS / "recipe.json"))["inputs"])
    verify_transfer(SS / "pilot", "dev", 1740, (0,))
    verify_transfer(SS / "full_dev", "dev", 1740, SEEDS)
    verify_transfer(SS / "full", "final", 24777, SEEDS)
    if {**read(SS / "full/locked.json"), "phase": "dev"} != read(SS / "full_dev/locked.json"):
        raise ValueError("The SSv2 final and development models differ")
    final: dict = read(SS / "full/results.json")
    if final["passed"] != (final["gap_pp"]["lo"] > 0):
        raise ValueError("SSv2 decision conflicts with the reported interval")
    counts = Counter(r.path.relative_to(ROOT).parts[0] for r in runs if r.status == "included")
    expected: dict[str, int] = {"stage0": 2, "stage1": 16, "stage2": 12, "stage3": 42,
                                "stage4": 28, "stage5": 3, "hmdb51": 48}
    if any(counts[stage] < count for stage, count in expected.items()):
        raise ValueError(f"Incomplete run records, observed {counts}, minimum {expected}")
    for plot in PLOTS:
        for suffix in (".png", ".pdf"):
            local(ROOT / "figures" / (plot + suffix))
    for table in ("stage0/reference_points", "stage1/development_summary", "stage2/development_summary",
                  "stage3/development_summary", "hmdb51/split_seed_points", "stage4/transfer_points",
                  "stage4/transfer_camera", "stage4/development_seed0", "stage5/timing_summary",
                  "stage5/time_pairs", "stage5/layout_agreement", "stage5/timing_components"):
        local(ROOT / (table + ".csv"))


def inventory() -> dict[Path, Path]:
    """Map paths inside a fresh export to immutable source paths under the checkout."""
    files: dict[Path, Path] = {}
    for name in REFERENCE:
        files[Path("results") / ORIG / name] = local(ORIG / name)
    for record in Path("records").glob("*.json"):
        files[Path("results") / record] = local(record)
    for path in sorted(ROOT.rglob("*")):
        if path.is_dir():
            continue
        if path.suffix in {".json", ".jsonl", ".csv", ".log", ".npz"} or path.parent == SOURCES and path.suffix == ".py":
            files[Path("results") / path] = local(path)
        elif path.suffix in {".png", ".pdf"} and (path.parent == ROOT / "figures" or path.name == "eval_cuda_repro.png"):
            target: Path = Path("figures") / path.name
            if target in files:
                raise ValueError(f"Conflicting figures at {target}")
            files[target] = local(path)
    return files


def write_csv(path: Path, rows: list[Row]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def assemble(staging: Path, jobs: list[Row], checkpoints: list[Row]) -> None:
    files: dict[Path, Path] = inventory()
    for relative, source in files.items():
        target: Path = staging / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        content: bytes = source.read_bytes()
        with target.open("xb") as stream:
            stream.write(content)
        if digest(target) != hashlib.sha256(content).hexdigest():
            raise OSError(f"Copy verification failed for {relative}")
        if target.suffix == ".npz":
            with ZipFile(target) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"Corrupt prediction archive at {relative}")
    for path, source_code in original_sources().items():
        with (staging / "results" / path).open("xb") as stream:
            stream.write(source_code)
    write_csv(staging / "results/jobs.csv", jobs)
    write_csv(staging / "results/checkpoints.csv", checkpoints)
    cohorts = [(UCF, 101), *((HMDB / f"split{s}", 51) for s in (1, 2, 3)),
               *((SS / name, 174) for name in ("pilot", "full_dev", "full"))]
    write_csv(staging / "results/joint_points.csv",
              [point for folder, classes in cohorts for point in joint_points(folder, classes)])
    manifest: list[Row] = [{"path": p.relative_to(staging).as_posix(), "bytes": p.stat().st_size, "sha256": digest(p)}
                           for p in sorted(staging.rglob("*")) if p.is_file()]
    write_csv(staging / "results/manifest.csv", manifest)


def main() -> None:
    if Path.cwd() != REPO or OUTPUT.name != "outputs":
        raise RuntimeError(f"Start from the project checkout at {REPO}")
    for name in ("results", "figures"):
        if (OUTPUT / name).exists() or (OUTPUT / name).is_symlink():
            raise FileExistsError(f"Preserve the existing export at {OUTPUT / name}")
    runs: list[Run] = [load_run(log.with_suffix(".json")) for log in sorted(ROOT.rglob("*.log"))]
    verify_completion(runs)
    verify_runs(runs)
    jobs: list[Row] = [run_row(r) for r in sorted(runs, key=lambda r: r.metadata["started"])]
    checkpoints: list[Row] = checkpoint_rows(jobs)
    work: Path = OUTPUT.parent / "work"
    if work.resolve() != work:
        raise ValueError(f"Unexpected staging directory at {work}")
    with tempfile.TemporaryDirectory(prefix="export-", dir=work) as scratch:
        staging: Path = Path(scratch)
        assemble(staging, jobs, checkpoints)
        for name in ("results", "figures"):
            src: Path = staging / name
            dest: Path = OUTPUT / name
            if src.resolve() != src or dest.resolve() != dest or dest.exists():
                raise ValueError(f"Unsafe or occupied destination for {name}")
            src.rename(dest)
    print(json.dumps({"runs": Counter(job["status"] for job in jobs), "checkpoints": len(checkpoints),
                      "results": str(OUTPUT / "results"), "figures": str(OUTPUT / "figures")}))


if __name__ == "__main__":
    main()
