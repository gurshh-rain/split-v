"""Freeze a small training-only choice before evaluating any candidate on benchmark clips."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .flux_fit import BASE
from .job import digest
from .lean_data import CASES
from .motion_cache import ROOT
from .motion_features import OUT, foreground
from .series import read


def motion_choice() -> tuple[str,str]:
    """Require movement-specific evidence beyond a change in class accuracy near ceiling."""
    with (OUT/"ranking.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    keys = sorted({(x["composition"],x["ranking"]) for x in rows})
    eligible: list[tuple[float,str,str]] = []
    for moving,ranking in keys:
        values = [x for x in rows if (x["composition"],x["ranking"])==(moving,ranking)]
        high = [x for x in values if x["group"]=="busy_high_camera"]
        if len(values)!=6 or {x["seed"] for x in high}!={"0","1","2"}:
            raise ValueError("Incomplete UCF101 ranking experiment")
        if (mean(float(x["gap_pp"]) for x in high)>=0 and
                mean(float(x["loss_delta"]) for x in high)<0 and
                all(float(x["kl_delta"])<0 for x in high) and
                mean(float(x["gap_pp"]) for x in values if x["group"]=="busy")>=0):
            eligible.append((mean(float(x["kl_delta"]) for x in high),moving,ranking))
    if not eligible:
        return "base","base"
    _,moving,kind = min(eligible)
    return moving,kind


def freeze() -> None:
    moving,kind = motion_choice()
    sources = [Path("checks")/f"motion_{name}.py" for name in
               ("cache","camera","features","pilot","rank","lock","policy","eval")]
    datasets = {}
    for case in CASES:
        with np.load(ROOT/case/"train.npz") as train:
            bounds = train["bounds"].tolist()
            protected = foreground(torch.from_numpy(train["raw"])).numpy()
        rule = read(BASE/case/"seed0"/"locked.json")
        # Avoid trimming already scarce budgets. Coverage matters most in the SSv2 training probe.
        trim = ["base" if f<.30 else "mild" if f<.45 and case!="ssv2" else "coarse"
                for f in rule["fractions"]]
        datasets[case] = {"bounds":bounds,"trim":trim,"moving":moving if case=="ucf101" else "base",
                          "ranking":kind if case=="ucf101" else "base",
                          "training_strong_child":int(protected.sum())}
    decision = {"cases":datasets,"sources":{k.as_posix():digest(k) for k in sources},
                "development":{k.name:digest(k) for k in (OUT/"development.csv",OUT/"ranking.csv")},
                "base":"flux","reference":{"1":"rapid_rlt","64":"fused_rlt"},
                "activity":"tau 0.4, total <= training q35, hot <24, peak <80. Exclude one child >0.8 at least 6 times.",
                "guard":"Keep original upper branch. Lower branch only trims if 196 + changed <= round(0.8*low).",
                "gate":"Keep default unless evidence supports savings with preserved overall accuracy and runtime. No test search."}
    for p in (ROOT/"locked.json",OUT/"locked.json"):
        text = json.dumps(decision,indent=2,allow_nan=False)+"\n"
        if p.exists() and p.read_text()!=text:
            raise ValueError(f"Refusing to change the existing motion rule at {p}")
        p.write_text(text,encoding="utf8",newline="\n")
    print(json.dumps(datasets))


if __name__=="__main__":
    freeze()
