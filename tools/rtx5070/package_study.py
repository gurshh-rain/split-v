"""Verify the inspected draft, original files and all delivered records before local packaging."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from pypdf import PdfReader

from report_pages import Chart, FIG, OUT, Table, WORK
from report_results import all_pages

ROOT = OUT.parent
REPO = OUT / "split-v"
DATA = OUT / "results"
DRAFT = WORK / "study.pdf"
PDF = OUT / "SPLIT_V_RTX5070_Results.pdf"
BUNDLE = OUT / "SPLIT_V_RTX5070_Files.zip"
GUIDE = """SPLIT-V on the RTX 5070
Local research archive | December 2026

Open outputs/SPLIT_V_RTX5070_Results.pdf for the study. The experimental checklist and command
sequence are in outputs/split-v/ROADMAP.md. The included code is a working copy based on
gurshh-rain/split-v at a0ae97a970b5084369d3d729c9d5c121d947d5a1.

Under outputs/results, start with jobs.csv, checkpoints.csv, joint_points.csv and manifest.csv.
The paths in the manifest are relative to outputs. In jobs.csv, the metadata, log and telemetry
columns are relative to outputs/results in this archive. Original absolute command paths preserve
the configuration of the study host. The sources folder under runs/rtx5070 contains per-job code
snapshots indexed by SHA-256. The complete records include excluded attempts and interruptions.

The primary timing file is outputs/results/runs/rtx5070/stage5/trials.jsonl. The repeat key is
(bs, layout, method, trial). timing_summary.csv contains medians and ranges. For identical video
membership at all three sizes use common_clip_summary.csv. The per-clip arrays are NumPy NPZ files.

The figure directory contains the report's 18 plots as PDF and PNG files, plus the original
CUDA evaluation program's diagnostic image. To build the report in a fresh extraction, use a
Windows Python environment with Cambria and Segoe UI and the following commands from this folder.
    python -m venv work/report-env
    work/report-env/Scripts/python.exe -m pip install -r work/requirements-report.txt
    work/report-env/Scripts/python.exe work/report_results.py
This recreates the PDF from the supplied tables and figures without running the models.

For experiments, preserve the original checkout. Use the source files under outputs/split-v
on a separate checkout of the stated revision. Follow SETUP.md for the environment, source
datasets and checkpoints. Raw run and record paths are under outputs/results in this archive.
For read-only analysis they correspond to runs and records under a separate study checkout.
The plotting scripts may require original checkpoints where they verify input digests.

The research data, public model caches, model checkpoint binaries, original manuscript and Git
history stay on the study machine. This local package includes per-video results and system logs.
Review the source dataset and checkpoint licences before redistributing derived material.
"""


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_originals() -> None:
    original = json.loads((REPO / "records/m5-inputs.json").read_text(encoding="utf-8-sig"))
    if len(original) != 92:
        raise ValueError("The M5 manifest must contain 92 entries")
    for entry in original:
        for parent in (REPO / "runs/phase2_ucf101", WORK / "mac-original"):
            src = parent / entry["name"]
            if digest(src) != entry["sha256"].lower():
                raise ValueError(f"Reference changed at {src}")
    paper = REPO / "paper/main.pdf"
    if digest(paper) != "e4e508a155f4cdd81acc7a611e3b1abdf0dbd87fc8bd467ee29f8d2c09f8fccf":
        raise ValueError(f"Unexpected manuscript digest at {paper}")
    print("M5 original and backup verified", len(original), "paper", digest(paper))


def verify_records() -> None:
    with (DATA / "manifest.csv").open(encoding="utf-8", newline="") as table:
        entries = list(csv.DictReader(table))
    for entry in entries:
        path = OUT / entry["path"]
        if path.stat().st_size != int(entry["bytes"]) or digest(path) != entry["sha256"]:
            raise ValueError(f"Invalid manifest entry at {path}")
    files = {p for d in (DATA, FIG) for p in d.rglob("*") if p.is_file()}
    if files != {OUT / r["path"] for r in entries} | {DATA / "manifest.csv"}:
        raise ValueError("Export inventory differs from manifest")
    with (DATA / "joint_points.csv").open(encoding="utf-8", newline="") as table:
        records = list(csv.DictReader(table))
    if len(records) != 430 or len({(r["run"], r["setting"]) for r in records}) != 430:
        raise ValueError("Missing or duplicate prediction records")
    with (DATA / "jobs.csv").open(encoding="utf-8", newline="") as table:
        jobs = list(csv.DictReader(table))
    for job in jobs:
        for name in ("log", "metadata", "telemetry"):
            if job[name] and not (DATA / job[name]).is_file():
                raise FileNotFoundError(f"{name} missing for {job['run']}")
    print("Verified", len(entries), "files and", len(records), "settings", Counter(r["status"] for r in jobs))


def verify_pdf() -> None:
    report = PdfReader(DRAFT)
    sheets = all_pages()
    if len(report.pages) != len(sheets) or len(report.outline) != len(sheets):
        raise ValueError("PDF page count or outline mismatch")
    figures = [elem.stem for s in sheets for elem in s.elements if isinstance(elem, Chart)]
    if len(figures) != 18 or set(figures) != {p.stem for p in FIG.glob("*.pdf")}:
        raise ValueError("Figures must appear exactly once")
    tn, fn = 0, 0
    for i, (page, sheet) in enumerate(zip(report.pages, sheets, strict=True), start=1):
        contents = " ".join(page.extract_text().split())
        if ("\ufffd" in contents or "\x00" in contents or sheet.title not in contents
                or f"{i:02d} / {len(sheets):02d}" not in contents):
            raise ValueError(f"Page text error at {i}: {contents[:150]}")
        for elem in sheet.elements:
            if isinstance(elem, Chart):
                fn += 1
                if f"Figure {fn}." not in contents:
                    raise ValueError(f"Figure {fn} missing on page {i}")
            if isinstance(elem, Table):
                tn += 1
                if f"Table {tn}." not in contents:
                    raise ValueError(f"Table {tn} missing on page {i}")
        if not (WORK / f"study-{i:02d}.png").is_file():
            raise FileNotFoundError(f"Missing rendered page {i}")
    links = {part.get_object()["/A"]["/URI"] for part in report.pages[-1]["/Annots"]}
    if len(links) != 9 or any(not url.startswith("https://") for url in links):
        raise ValueError("Check external reference links")
    print("Report", len(sheets), "pages,", fn, "figures,", tn, "tables, 9 references")


def payload() -> list[Path]:
    records = [p for d in (DATA, FIG) for p in d.rglob("*") if p.is_file()]
    sources = [p for d in (REPO / "splitv", REPO / "checks") for p in d.iterdir() if p.suffix in {".py",".ps1"}]
    notes = [REPO / name for name in ("LICENSE", "requirements.txt", "requirements-win-cu132.txt",
             "README.md", "ROADMAP.md", "CHANGELOG.md", "RESEARCH.md", "SETUP.md", "EXPERIMENTS.md")]
    printer = [*WORK.glob("report_*.py"), WORK / "requirements-report.txt"]
    files = sorted([*records, *sources, *notes, *printer, PDF])
    for path in files:
        if path.resolve()!=path or not path.is_relative_to(ROOT) or path.suffix in {".pt",".bin",".avi",".webm",".mp4"}:
            raise ValueError(f"Unexpected file in archive: {path}")
        if path.suffix in {".json",".jsonl",".log",".ps1",".md",".csv"}:
            if re.search(rb"(?:Bearer\s+[a-zA-Z0-9_.-]{24,}|hf_[a-zA-Z0-9]{30,}|ghp_[a-zA-Z0-9]{32,})", path.read_bytes()):
                raise ValueError(f"Review apparent access credential before packaging {path}")
    return files


def package() -> None:
    verify_originals()
    verify_records()
    verify_pdf()
    if PDF.exists() or BUNDLE.exists():
        raise FileExistsError("Preserve existing study files")
    with PDF.open("xb") as dst:
        dst.write(DRAFT.read_bytes())
    files = payload()
    with ZipFile(BUNDLE, "x", ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("README.txt",GUIDE)
        for file in files:
            archive.write(file, file.relative_to(ROOT).as_posix())
    with ZipFile(BUNDLE, "r") as archive:
        if (archive.testzip() is not None or len(archive.namelist())!=len(files)+1
                or archive.read(PDF.relative_to(ROOT).as_posix())!=DRAFT.read_bytes()):
            raise ValueError("Corrupt package or report mismatch")
    if digest(DRAFT)!=digest(PDF):
        raise ValueError("PDF copy changed")
    print("Packaged",len(files)+1,"files", BUNDLE.stat().st_size, digest(BUNDLE), PDF.stat().st_size, digest(PDF))


if __name__ == "__main__":
    package()
