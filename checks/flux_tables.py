"""Publish training diagnostics and a matched, budget-level comparison of the two new policies."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from statistics import mean, median

from .benchmark_analysis import Row, write_table
from .flux_stats import BASE, BATCHES, OUT, SIZES
from .job import digest
from .rapid_summary import AGGREGATES, csv_rows
from .rapid_train import UNITS
from .series import completed, read


def factors() -> list[Row]:
    """Median of five paired training-only trials per arm, with the raw trials retained."""
    doc = read(BASE / "factor.json")
    if doc["training_ids"] != read(BASE / "pilot.json")["training_ids"]:
        raise ValueError("Pilot and ablation must share the same training clips")
    grid = {(r["batch"], r["target"]): r for r in doc["records"]}
    if len(grid) != len(doc["records"]) or set(grid) != {(b, t) for b in BATCHES for t in range(4)}:
        raise ValueError("Training ablation grid is incomplete")
    arms = ("plain", "fused", "graph", "both", "repack")
    pairs = (("plain", "fused"), ("plain", "graph"), ("graph", "both"),
             ("fused", "both"), ("plain", "both"), ("repack", "both"))
    results: list[Row] = []
    for (bs, target), cell in sorted(grid.items()):
        data = {(r["name"], r["repeat"]): r for r in cell["rows"]}
        if len(data) != len(cell["rows"]) or set(data) != {(a, rep) for a in arms for rep in range(5)}:
            raise ValueError(f"Training ablation trials missing at {bs}, {target}")
        for ref, method in pairs:
            times = {a: [data[a, i]["ms"] for i in range(5)] for a in (ref, method)}
            saved = [1000*(x-y) for x, y in zip(times[ref], times[method], strict=True)]
            base, new = median(times[ref]), median(times[method])
            stages = {k+"_us_saved": 1000*(median(data[ref, i]["staged_ms"][j] for i in range(5))
                                           - median(data[method, i]["staged_ms"][j] for i in range(5)))
                      for j, k in enumerate(("embed", "selection", "assembly", "transformer"))}
            results.append({"bs": bs, "target": target, "tokens": cell["tokens"]/bs,
                            "control": ref, "method": method, "base_ms": base, "ms_clip": new,
                            "saved_pct": 100*(1-new/base), "min_us": min(saved), "median_us": median(saved),
                            "max_us": max(saved), "wins": sum(x > 0 for x in saved), **stages})
    return results


def calibration() -> Iterator[Row]:
    for case, seed in UNITS:
        path = BASE / case / f"seed{seed}" / "locked.json"
        lock = read(path)
        if digest(path) != completed(f"flux/{case}/seed{seed}/fit")["peak"][-1]["lock"]:
            raise ValueError(f"Unexpected calibration at {path}")
        for t, pair in enumerate(lock["buckets"]):
            low, high = pair
            yield {"case": case, "seed": seed, "target": t, "fraction": lock["fractions"][t],
                   "tau": lock["taus"][t], "cutoff": lock["cuts"][t], "low_rate": lock["low_rates"][t],
                   "low_active": low["active"], "low_splits": low["split"],
                   "low_tokens": low["active"] + 3*low["split"],
                   "high_active": high["active"], "high_splits": high["split"],
                   "high_tokens": high["active"] + 3*high["split"], "price": lock["prices"][t],
                   "calibration": len(lock["calibration_ids"]), "train": len(lock["train_ids"]),
                   "reserve": len(lock["validation_ids"]), "epochs": lock["epochs"],
                   "loss_start": lock["losses"][0], "loss_final": lock["losses"][-1],
                   "lock_sha256": digest(path)}


def training_tables() -> None:
    OUT.mkdir(exist_ok=True, parents=True)
    ids = read(BASE / "ssv2" / "seed0" / "locked.json")["validation_ids"]
    for name in ("profile", "transform", "pilot", "factor", "dispatch", "design"):
        source = BASE / f"{name}.json"
        if name in ("profile", "transform", "pilot", "factor"):
            selected = ids[-64:] if name in ("profile", "transform") else ids[:64]
            if read(source)["training_ids"] != selected:
                raise ValueError(f"Wrong training subset in {source}")
        (OUT / source.name).write_bytes(source.read_bytes())
    write_table(OUT / "calibration.csv", list(calibration()))
    write_table(OUT / "factors.csv", factors())


def jobs() -> Iterator[Row]:
    """Peak statistics are shared across methods in a process, including capture setup."""
    for case, seed in UNITS:
        root = f"{case}/seed{seed}"
        for bs in BATCHES:
            names = [f"{root}/eval_{bs}", f"{root}/matched_{bs}"]
            if json.loads((BASE / root / f"blocks_{bs}.json").read_bytes()):
                names.append(f"sensitivity/{root}/extra_{bs}")
            for name in names:
                record = completed("flux/"+name)
                peak = record["peak"][-1]
                if "sha256" in peak and digest(BASE / root / f"accuracy_{bs}.npz") != peak["sha256"]:
                    raise ValueError(f"Accuracy archive changed after {name}")
                yield {"case": case, "seed": seed, "bs": bs, "run": name.split("/")[-1],
                       "git_head": record["git_head"], "started": record["started"], "end": record["end"],
                       "seconds": record["wall_seconds"], "peak_allocated_mib": peak["peak_allocated_bytes"]/2**20,
                       "peak_reserved_mib": peak["peak_reserved_bytes"]/2**20, **record["device"],
                       "trials": peak.get("validated", 0), "archive_sha256": peak.get("sha256", "")}


def matched(bs: int) -> Iterator[Row]:
    """Use one training-selected RLT for primary results and the faster observed one for sensitivity."""
    folder = OUT / f"b{bs}"
    base = read(BASE / "dispatch.json")["optimized_rlt"][str(bs)]
    primary = {(r["case"], int(r["target"]), r["family"]): r for r in csv_rows(folder/"comparison.csv")}
    sensitivity = {(r["case"], int(r["target"]), r["family"]): r for r in csv_rows(folder/"sensitivity.csv")}
    if len(primary) != 108 or set(primary) != set(sensitivity):
        raise ValueError(f"Missing paired results for batch {bs}")
    for case in AGGREGATES:
        for t in range(SIZES[case][2]):
            ref = primary[case, t, base]
            faster = min(("rapid_rlt", "fused_rlt"), key=lambda f: float(primary[case, t, f]["ms_clip"]))
            for family in ("adaptive", "flux"):
                data = primary[case, t, family]
                extra = sensitivity[case, t, family]
                if data["optimized_rlt"] != base or data["fraction"] != ref["fraction"]:
                    raise ValueError(f"Changed operating point for {case}, {bs}, target {t}")
                keep = ("fraction", "ms_clip", "clips_s", "top1_pct", "tokens", "timed_tokens",
                        "paired_repeats", "faster_every_repeat", "passes_rlt", "passes")
                paired = ("ms", "saved_pct", "wins", "gap_pp", "lo_pp", "hi_pp")
                yield {"case": case, "bs": bs, "target": t, "family": family, "baseline": base,
                       **{k: data[k] for k in keep}, **{k: data["optimized_rlt_"+k] for k in paired if k != "ms"},
                       "rlt_ms": ref["ms_clip"], "rlt_top1_pct": ref["top1_pct"], "rlt_tokens": ref["tokens"],
                       "full_token_change_pct": 100*(float(data["tokens"])/float(ref["tokens"])-1),
                       "timed_token_change_pct": 100*(float(data["timed_tokens"])/float(ref["timed_tokens"])-1),
                       **{step+"_us_saved": 1000*(float(ref[step+"_ms"])-float(data[step+"_ms"]))
                          for step in ("embed", "selection", "assembly", "transformer")},
                       "faster_rlt": faster, "faster_rlt_saved_pct": data[faster+"_saved_pct"],
                       "faster_rlt_gap_pp": data[faster+"_gap_pp"], "faster_rlt_lo_pp": data[faster+"_lo_pp"],
                       "sensitivity_saved_pct": extra["optimized_rlt_saved_pct"],
                       "sensitivity_passes_rlt": extra["passes_rlt"]}


def main() -> None:
    training_tables()
    resources = list(jobs())
    rows = [row for bs in BATCHES for row in matched(bs)]
    if len(rows) != 144 or sum(int(r["trials"]) for r in resources if str(r["run"]).startswith("matched")) != 6912:
        raise ValueError("Incomplete primary grid")
    write_table(OUT / "jobs.csv", resources)
    write_table(OUT / "matched.csv", rows)
    for bs in BATCHES:
        group = [r for r in rows if r["bs"] == bs and r["family"] == "flux"]
        print(json.dumps({"batch": bs, "targets": len(group), "saved_pct": mean(float(r["saved_pct"]) for r in group),
                          "faster": sum(float(r["saved_pct"]) > 0 for r in group),
                          "passed": sum(r["passes_rlt"] == "True" for r in group)}))


if __name__ == "__main__":
    main()
