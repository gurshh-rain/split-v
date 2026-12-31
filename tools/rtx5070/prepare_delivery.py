"""Prepare a portable copy of the results and verify it in an isolated extraction directory."""

from __future__ import annotations

import csv
import hashlib
import io
import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from package_study import BUNDLE, OUT, PDF, WORK, digest

TARGET = OUT / "SPLIT_V_RTX5070_Final.zip"
UPSTREAM = "https://github.com/gurshh-rain/split-v/blob/a0ae97a970b5084369d3d729c9d5c121d947d5a1/"
INSTRUCTIONS = """SPLIT-V on the RTX 5070
Final experimental results | December 2026

Extract the complete ZIP before opening the project files. A short extraction path
helps with long filenames on Windows.

Quick checks

* The report opens with the accuracy and latency comparison. See pages 10–15
  for the final datasets, 16–23 for the GPU benchmarks, 24–26 for generalization,
  camera motion and statistics, and 27–29 for conclusions and the checklist.
* All reported scientific evaluations used the padded implementation. Training
  targets are common across methods, but validation token counts differ. The
  measured latency comparisons apply to the original UCF101 models at batch 8.
* For a read-only check, run python verify_results.py from this directory with
  Python 3.12 and NumPy 2.5.5. This checks every file listed in SHA256SUMS.csv
  and recomputes the three primary leads and paired 95% intervals from predictions.
  It needs no GPU, source videos, model weights or network access.
* On the study machine, source and checkpoint hashes, the 430 joint settings,
  516 timing trials, 42 attention profiles and 98 latency pairs were checked
  against the run records. The 170 recorded launches include 151 included jobs,
  9 integration checks, 1 preflight check, 6 superseded jobs, 1 failure and
  2 interrupted attempts. The unsuccessful attempts are retained for audit.
* The archive contains the complete final exported results folder and figures.
  Document links point to the extracted results. The original plan and proposal
  links refer to the project revision on GitHub. For a separate rerun, use the
  repository layout documented below.

"""


def portable(data: bytes) -> bytes:
    source: str = data.decode("utf-8-sig")
    replacements: tuple[tuple[str, str], ...] = (
        ("](runs/rtx5070/figures/", "](../figures/"),
        ("](runs/", "](../results/runs/"),
        ("](records/", "](../results/records/"),
        ("](plans/5070_test_plan.pdf)", "](" + UPSTREAM + "plans/5070_test_plan.pdf)"),
        ("](SPLIT-V_Research_Proposal.pdf)", "](" + UPSTREAM + "SPLIT-V_Research_Proposal.pdf)"),
    )
    for old, new in replacements:
        source = source.replace(old, new)
    return source.encode("utf-8")


def checksum_table(files: dict[str, bytes]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["path", "bytes", "sha256"])
    writer.writerows((name, len(value), hashlib.sha256(value).hexdigest()) for name, value in sorted(files.items()))
    return stream.getvalue().encode("utf-8")


def check_links(files: dict[str, bytes]) -> None:
    checked: int = 0
    for path, data in files.items():
        if not path.endswith(".md"):
            continue
        for link in re.findall(r"\]\(([^)\n]+)\)", data.decode("utf-8-sig")):
            if link.startswith(("http://", "https://", "#")):
                continue
            target: str = posixpath.normpath(posixpath.join(posixpath.dirname(path), link.partition("#")[0]))
            if target not in files and not any(k.startswith(target + "/") for k in files):
                raise ValueError(f"Broken reference in {path} to {target}")
            checked += 1
    print("Resolved local links", checked)


def collect() -> dict[str, bytes]:
    with ZipFile(BUNDLE) as source:
        original: dict[str, bytes] = {name: source.read(name) for name in source.namelist()}
    if len(original) != 878 or original["outputs/"+PDF.name] != PDF.read_bytes():
        raise ValueError("Unexpected original package or different standalone PDF")
    files = {key: portable(value) if key.endswith(".md") else value for key, value in original.items()}
    files["README.txt"] = (INSTRUCTIONS + original["README.txt"].decode("utf-8").split("\n\n", 1)[1]).encode("utf-8")
    files["verify_results.py"] = (WORK / "verify_results.py").read_bytes()
    check_links(files)
    for folder in ("results", "figures"):
        paths = [p for p in (OUT / folder).rglob("*") if p.is_file()]
        if any(files[p.relative_to(OUT.parent).as_posix()] != p.read_bytes() for p in paths):
            raise ValueError(f"Different file in {folder}")
        print("Exact original files", folder, len(paths))
    return {**files, "SHA256SUMS.csv": checksum_table(files)}


def check_copy(folder: Path, package: Path) -> None:
    with ZipFile(package) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != 880:
            raise ValueError("Corrupt or incomplete recipient archive")
        if not all((folder / p).resolve().is_relative_to(folder) for p in archive.namelist()):
            raise ValueError("Invalid archive path")
        archive.extractall(folder)
    subprocess.run([WORK / "venv/Scripts/python.exe", "-B", "verify_results.py"], cwd=folder, check=True)
    render = shutil.which("pdftoppm")
    if not render:
        raise FileNotFoundError("pdftoppm required for PDF verification")
    if digest(folder / "outputs" / PDF.name) != digest(PDF):
        raise ValueError("The packaged PDF differs from the standalone attachment")
    subprocess.run([sys.executable, "-B", "work/report_results.py"], cwd=folder, check=True, stdout=subprocess.PIPE)
    subprocess.run([render, "-r", "85", "-png", "outputs/" + PDF.name, "check"], cwd=folder, check=True)
    rendered = sorted(folder.glob("check-*.png"))
    if len(rendered) != 29 or any(digest(p) != digest(WORK / p.name.replace("check-", "study-")) for p in rendered):
        raise ValueError("PDF rebuild from extracted results differs from the inspected pages")
    print("All 29 rebuilt pages match the reviewed renders.")


def main() -> None:
    if TARGET.exists():
        raise FileExistsError(TARGET)
    files: dict[str, bytes] = collect()
    with TemporaryDirectory(prefix="final-check-", dir=WORK) as temp:
        root = Path(temp).resolve()
        if root.parent != WORK:
            raise ValueError(f"Unexpected temporary path {root}")
        draft = root / "archive.zip"
        with ZipFile(draft,"x",ZIP_DEFLATED,compresslevel=6) as archive:
            for name, value in files.items():
                archive.writestr(name, value)
        check_copy(root, draft)
        with TARGET.open("xb") as stream:
            stream.write(draft.read_bytes())
        if digest(TARGET) != digest(draft):
            raise OSError("ZIP copy differs from the verified archive")
    print(TARGET.name, TARGET.stat().st_size, digest(TARGET))


if __name__ == "__main__":
    main()
