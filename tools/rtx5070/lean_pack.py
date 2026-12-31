"""Create the local evidence bundle and verify its data, source and model checksums after writing."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lean_tables import OUT, RAW

TARGET = OUT.parent / "SPLIT_V_Three_Datasets_RTX5070.zip"


def digest(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    if any(p.suffix == ".tmp" for p in OUT.iterdir()):
        raise ValueError("Analysis output still being written")
    for name, count in (("comparison.csv", 378), ("trials.csv", 6048), ("accuracy.csv", 1260),
                        ("paired.csv", 4320), ("verification.csv", 96), ("archive_replay.csv", 747),
                        ("batch_drift.csv", 2016), ("timed_accuracy.csv", 648), ("trial_load.csv", 6048),
                        ("sensitivity.csv", 378), ("load_repeats.csv", 35)):
        with (OUT / name).open(encoding="utf-8") as f:
            actual = sum(1 for _ in csv.DictReader(f))
            if actual != count:
                raise ValueError(f"Unexpected rows at {name}, {actual} of {count}")
    for link in re.findall(r"\]\(([^)]+)\)", (OUT / "report.md").read_text(encoding="utf-8")):
        if not (OUT / link).exists():
            raise FileNotFoundError(link)
    if (len(list(RAW.glob("*/seed?/timing/*.json"))) != 6048
            or len(list(RAW.glob("sensitivity/*/seed?/timing/*.json"))) != 35
            or len(list(RAW.glob("*/seed?/locked.json"))) != 15
            or len(list(RAW.glob("*/seed?/actions/*.npz"))) != 2016
            or len(list(RAW.glob("*/seed?/memoryless.pt"))) != 12
            or len(list(RAW.glob("*/seed?/students.pt"))) != 15
            or len(list(RAW.glob("*/seed?/accuracy.npz"))) != 15):
        raise ValueError("An evaluation, checkpoint, action file or trial is missing")
    comparisons = 0
    for path in RAW.glob("*/seed?/timing_pairs.csv"):
        with path.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if any(int(row[k]) for k in ("changed_cells", "changed_clips", "changed_predictions", "changed_lengths")):
                    raise ValueError(f"Unexpected timing drift at {path}, {row}")
                comparisons += 1
    if comparisons != 576:
        raise ValueError(f"Expected 576 timed implementation checks, got {comparisons}")
    meta = [item for suffix in ("distill", "memoryless", "test", "matched")
            for item in RAW.glob(f"*/seed?/{suffix}.json")]
    meta.extend(RAW / (k + ".json") for k in ("gate", "ablation", "load_sensitivity", "archive_diagnostics"))
    if len(meta) != 61:
        raise ValueError(f"Found {len(meta)} of 61 expected run manifests")
    files = {f"results/{p.name}": p for p in OUT.iterdir() if p.is_file() and p.name != "sha256.txt"}
    for p in RAW.rglob("*"):
        if p.is_file() and p.suffix not in (".tmp", ".stop"):
            files[f"split-v/{p.as_posix()}"] = p
    for name in ("splitv", "checks", "records"):
        for p in Path(name).iterdir():
            if p.is_file() and p.suffix in (".py", ".ps1", ".json"):
                files[f"split-v/{p.as_posix()}"] = p
    for path in ("LICENSE", "requirements-win-cu132.txt"):
        files[f"split-v/{path}"] = Path(path)
    for p in Path("../../work").glob("lean_*"):
        if p.suffix in (".py", ".ps1"):
            files[f"work/{p.name}"] = p
    for manifest in meta:
        data = json.loads(manifest.read_bytes())
        if data["exit_code"] != 0 or not data["device"]["samples"]:
            raise ValueError(f"Failed or incomplete run {manifest}")
        for src, expected in data["source_sha256"].items():
            p = Path(src)
            snapshot = RAW.parent / "sources" / (expected + p.suffix)
            if digest(p) != expected:
                if digest(snapshot) != expected:
                    raise ValueError(f"Missing historical code {snapshot}")
                files[f"split-v/{snapshot.as_posix()}"] = snapshot
        for filename, key in data["outputs"].items():
            if digest(Path(filename)) != key:
                raise ValueError(f"Mutated output at {filename}")
    for name, expected in json.loads((RAW / "sources.json").read_bytes()).items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Study file changed {name}")
    for case in ("stage4/full", "hmdb51/split1", "hmdb51/split2", "hmdb51/split3"):
        for p in [RAW.parent / case / "locked.json", RAW.parent / case / "joint.npz",
                  *(RAW.parent / case).glob("fit_s?.json")]:
            files[f"split-v/{p.as_posix()}"] = p
    for p in (RAW.parent / "stage4/full/analysis_lock.json", RAW.parent / "hmdb51/analysis_lock.json",
              RAW.parent / "features/accuracy.npz", RAW.parent / "parallel/accuracy.npz",
              RAW.parent / "parallel/identity.csv", RAW.parent / "parallel/identity.json",
              Path("runs/phase2_ucf101/eval_phase6_ablation.json")):
        files[f"split-v/{p.as_posix()}"] = p
    manifest = OUT / "sha256.txt"
    keys = {k: digest(p) for k, p in sorted(files.items())}
    manifest.write_text("".join(f"{val}  {name}\n" for name, val in keys.items()), encoding="utf-8")
    with ZipFile(TARGET, "w", compression=ZIP_DEFLATED, compresslevel=4) as z:
        z.write(manifest, "sha256.txt")
        for name, path in sorted(files.items()):
            z.write(path, name)
    with ZipFile(TARGET) as z:
        if z.read("sha256.txt") != manifest.read_bytes() or len(z.namelist()) != len(keys) + 1:
            raise ValueError("Manifest and archive do not agree")
        for name, key in keys.items():
            if hashlib.sha256(z.read(name)).hexdigest() != key:
                raise ValueError(f"Zip member {name} differs from its source")
    print(json.dumps({"files": len(keys) + 1, "bytes": TARGET.stat().st_size, "sha256": digest(TARGET)}))


if __name__ == "__main__":
    main()
