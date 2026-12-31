"""Summarize file-backed run progress without querying the GPU or loading any test labels."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("runs/rtx5070/rapid")
OUT = Path("../rapid_study")
SETS = {"ucf101":"UCF101 split 1","hmdb51_1":"HMDB51 split 1","hmdb51_2":"HMDB51 split 2",
        "hmdb51_3":"HMDB51 split 3","ssv2":"SSv2 validation"}


def status() -> str:
    lines = ["# SPLIT-V on the RTX 5070", "", datetime.now().astimezone().isoformat(timespec="seconds"), "",
             "| Dataset | Fitted policies | Full evaluations | Repeats saved |",
             "|---|---:|---:|---:|"]
    total = 0
    tests = 0
    for name,label in SETS.items():
        fits = len(list((ROOT/name).glob("seed?/locked.json")))
        results = len(list((ROOT/name).glob("seed?/accuracy.npz")))
        records = len(list((ROOT/name).glob("seed?/timing/*.json")))
        goal = 756 if name=="ssv2" else 1323
        total += records
        tests += results
        lines.append(f"| {label} | {fits}/3 | {results}/3 | {records:,}/{goal:,} |")
    lines.extend(["",f"**{tests}/15 full evaluations and {total:,}/6,048 primary timing records saved.**","",
                  "Each repeat includes a direct and a diagnostic pass on the same 448 clips, with two warmup batches per pass. "
                  "Seven implementations use the same frozen training targets.",""])
    if all((OUT/f"{name}.csv").is_file() for name in ("verified_masks","batch_drift","sensitivity","timed_accuracy")):
        lines.extend(["Output, timing and load audits are complete. The 112 supplemental trials are recorded separately.",""])
    for name,caption in [("accuracy.csv","Full-set measurements"),("paired.csv","Paired accuracy intervals"),
                         ("timing.csv","Validated timing results"),("comparison.csv","Aggregated comparisons"),
                         ("report.md","Final report")]:
        if (OUT/name).is_file():
            lines.append(f"- [{caption}]({name})")
    lines.append("- [Study design](../split-v/runs/rtx5070/rapid/design.json)")
    return "\n".join(lines)+"\n"


def update() -> None:
    OUT.mkdir(exist_ok=True)
    tmp = OUT/f"status_{os.getpid()}.tmp"
    tmp.write_text(status(),encoding="utf-8")
    tmp.replace(OUT/"status.md")


def main() -> None:
    log = ROOT/"series.out"
    while True:
        update()
        if len(sys.argv)==1:
            break
        if (ROOT/"series.err").stat().st_size:
            print("Review the series error log",flush=True)
            break
        events = [json.loads(line) for line in log.read_bytes().split(b"\n")[:-1] if line.startswith(b"{")]
        if events and events[-1].get("complete"):
            break
        time.sleep(120)


if __name__=="__main__":
    main()
