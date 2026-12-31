"""Pack the audited outputs, raw evidence and sources for this experiment only."""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

RAW = Path("runs/rtx5070/features")
OUT = Path("../optimized_features")
TOOLS = Path("../../work")


def main() -> None:
    mapping = {p.name: p for p in OUT.iterdir() if p.is_file() and p.name != "sha256.txt"}
    for p in sorted(RAW.rglob("*")):
        if p.is_file() and p.suffix not in (".stop", ".pt"):
            mapping["raw/" + p.relative_to(RAW).as_posix()] = p
    dependencies = ("adapt_series", "benchmark_analysis", "job", "reproduction", "selection", "series",
                    "timing", "ucf_details")
    for p in (*Path("splitv").glob("*.py"), Path("requirements-win-cu132.txt"), Path("records/m5-inputs.json"),
              *(Path("checks") / f"{name}.py" for name in dependencies),
              *Path("checks").glob("parallel*.*"), *Path("checks").glob("features*.py")):
        mapping["source/" + p.as_posix()] = p
    for p in sorted(TOOLS.glob("features_*.*")):
        if p.suffix in {".py", ".ps1"}:
            mapping["analysis/" + p.name] = p
    if (len([k for k in mapping if k.startswith("raw/timing/")]) != 483
            or len([k for k in mapping if k.startswith("raw/direct/")]) != 378):
        raise ValueError("Incomplete main sweep or independent direct timing confirmations")
    if not {"report.md", "comparison.png", "direct.csv", "accuracy.csv", "timed_accuracy.csv",
            "ablation.csv", "trial_load.csv", "timing_parity.csv", "raw/accuracy.npz",
            "outer.csv", "outer_comparisons.csv", "outer_trials.csv", "audit.json"}.issubset(mapping):
        raise ValueError("Incomplete report folder")
    checksums = {name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in sorted(mapping.items())}
    manifest = OUT / "sha256.txt"
    manifest.write_text("".join(f"{key}  {name}\n" for name, key in checksums.items()), encoding="utf-8")
    target = OUT.parent / "SPLIT_V_Optimized_RTX5070.zip"
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
        z.write(manifest, "sha256.txt")
        for name, path in sorted(mapping.items()):
            z.write(path, name)
    with ZipFile(target) as z:
        if len(z.infolist()) != len(mapping) + 1 or z.read("sha256.txt") != manifest.read_bytes():
            raise ValueError("Archive manifest mismatch")
        for name, key in checksums.items():
            if hashlib.sha256(z.read(name)).hexdigest() != key:
                raise ValueError(f"Corrupt result {name}")
    print(target, len(mapping) + 1, target.stat().st_size)


if __name__ == "__main__":
    main()
