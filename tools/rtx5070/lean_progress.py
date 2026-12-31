"""Produce a small local progress page from completed manifests and the running process log."""

from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("runs/rtx5070/lean")
OUT = Path("../lean_study")
CASES = {"ucf101": "UCF101 split 1", "hmdb51_1": "HMDB51 split 1", "hmdb51_2": "HMDB51 split 2",
         "hmdb51_3": "HMDB51 split 3", "ssv2": "Something-Something V2 validation"}


def report(log: Path) -> str:
    lines = log.read_bytes().split(b"\n")[:-1]
    events = [json.loads(line) for line in lines if line.startswith(b"{")]
    current = next((e["starting"] for e in reversed(events) if "starting" in e), "Preparing")
    if events and events[-1].get("complete"):
        current = "Queue completed. See the paired audit before drawing conclusions."
    elif log.with_suffix(".err").exists() and "Traceback (most recent call last)" in log.with_suffix(".err").read_text():
        current = "Investigate the queue error for " + current
    table: list[str] = []
    total = 0
    tested = 0
    for case, label in CASES.items():
        folders = list((ROOT / case).glob("seed?"))
        teachers = 3 if case == "ucf101" else sum((d / "memoryless.json").is_file()
                    and (d / "locked.json").is_file() for d in folders)
        fitted = sum((d / "locked.json").is_file() for d in folders)
        assessed = sum((d / "accuracy.npz").is_file() for d in folders)
        trials = sum(len(list((d / "timing").glob("*.json"))) for d in folders)
        total += trials
        tested += assessed
        table.append(f"| {label} | {teachers}/3 | {fitted}/3 | {assessed}/3 | {trials}/{756 if case=='ssv2' else 1323} |")
    text = ["# RTX 5070 · SPLIT-V experiment status", "",
            f"Local snapshot {datetime.now().astimezone().isoformat(timespec='seconds')}", "",
            f"**{tested}/15 held-out evaluations saved · {total:,}/6,048 timing records saved**", "",
            f"Latest job — {current}", "", "| Dataset | Teachers used | Student fits | Evaluations | Timing records |",
            "|---|---:|---:|---:|---:|", *table, "",
            "Each timing record covers two passes on 448 matched clips, one timed at the outer model boundaries "
            "and one timed at each stage. Saved files still require a final integrity check.", "",
            "The UCF101 memoryless teachers were already available. Each new teacher is counted here after its "
            "student fit has locked the checkpoint. All runs share one GPU and execute sequentially.", ""]
    if (OUT / "paired.csv").exists():
        with (OUT / "paired.csv").open(encoding="utf-8") as f:
            scores = [r for r in csv.DictReader(f) if r.get("target") == "pooled" and r.get("family") == "aware"
                      and r.get("baseline") == "fine_rlt" and r.get("group_hi_pp")]
        text.extend(["## Full-set accuracy so far", "",
                     "Equal-weight mean across each dataset’s target grid. Intervals use 2,000 paired bootstrap draws. "
                     "Individual seed results are preliminary. Completed three-seed averages appear as mean.", "",
                     "| Dataset | Seed | Hardware-aware | Fine-only RLT | Gap in points | 95% interval |",
                     "|---|---:|---:|---:|---:|---:|"])
        for row in scores:
            text.append(f"| {CASES.get(row['case'], 'HMDB51 all splits')} | {row['seed']} | "
                        f"{float(row['top1_pct']):.3f}% | {float(row['baseline_pct']):.3f}% | "
                        f"{float(row['gap_pp']):+.3f} | {float(row['group_lo_pp']):+.3f} to {float(row['group_hi_pp']):+.3f} |")
    text.extend(["", "## Measurement limits", "",
                 "SSv2 uses its official validation labels. Each HMDB51 split uses its own train and test sets. "
                 "The training targets were frozen before scoring. Realized token counts can differ. "
                 "The compact policy takes a motion-only path at training targets of at least 73%. "
                 "Exact implementation checks compare the two RLT paths and the two full parallel policies separately.", "",
                 "Shared desktop timing includes overlapping simulation activity during the first HMDB51 block. "
                 "Treat these timings as load-dependent. Small differences may be noise.", "",
                 "[Per-budget accuracy](accuracy.csv) · [Paired intervals](paired.csv) · "
                 "[Frozen design](../split-v/runs/rtx5070/lean/design.json) · [Raw records](../split-v/runs/rtx5070/lean/)", ""])
    if (OUT / "timing.csv").exists():
        text.extend(["[Validated timings](timing.csv) · [All trials](trials.csv) · [Sampled load](load.csv)", ""])
    return "\n".join(text)


def main() -> None:
    folder = OUT / "progress.md"
    log = ROOT / sys.argv[1]
    while True:
        page = report(log)
        folder.with_suffix(".tmp").write_text(page, encoding="utf-8")
        folder.with_suffix(".tmp").replace(folder)
        if "Queue completed." in page or "Investigate the queue error" in page:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
