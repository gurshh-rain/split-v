"""Development-only figures for the corrected UCF101 runs, generated without loading PyTorch."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean
from typing import Literal, NamedTuple, TypedDict

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .adapt_series import ARMS, STAGE2, STAGE3, choice, initial_policy, selection_hashes
from .benchmark_analysis import FIG, Row, script_minutes, write_table
from .job import ROOT
from .plot_reference import BLUE, GRAY, GREEN, INK, ORANGE, STYLE, TEXT, legend, save, sym
from .reproduction import TAUS, Curve, Gap, bootstrap
from .selection import curve, paired, verify_dev
from .series import ARCH, DEV, RECIPES, SEEDS, completed, read

RECIPE_FILES = [DEV / f"recipes_s{s}" for s in SEEDS]
ARCH_FILES = [STAGE2 / f"arch_s{s}" for s in SEEDS]
SEED_STYLE = (("D", GRAY), ("^", ORANGE), ("s", GREEN))


class Contrast(TypedDict):
    pooled: Gap
    by_seed: list[Gap]
    by_threshold: list[Gap]


class Training(NamedTuple):
    minutes: float
    wall_minutes: float


class Run(NamedTuple):
    accuracy: Curve
    parameters: int
    selector_gflops: float
    tokens: float
    gflops: float
    policy: Training
    backbone: Training


def validate_sources(files: list[Path]) -> None:
    """Only accept group 23–25 observations with identical fit-only targets from the restarted study."""
    verify_dev(files)
    common: dict = read(DEV / "recipes_s0.json")
    with np.load(DEV / "recipes_s0.npz") as z:
        development = {str(i).rsplit("_g", 1)[1][:2] for i in z["ids"]}
    if development != {"23", "24", "25"} or len(set(common["calibration_ids"])) != 512:
        raise ValueError("Unexpected development or calibration sample")
    if any(str(i).rsplit("_g", 1)[1][:2] in development for i in common["calibration_ids"]):
        raise ValueError("Development group in calibration")
    for p in files:
        meta: dict = read(p.with_suffix(".json"))
        if any(meta[k] != common[k] for k in ("protocol", "calibration_ids", "grid")):
            raise ValueError(f"Split or calibration changed in {p}")
        if tuple(t["tau"] for t in meta["grid"]) != TAUS:
            raise ValueError(f"Unrecognized RLT order at {p}")
        if p.parent == STAGE2 and meta["compute_targets"] != [t["gflops"] for t in meta["grid"]]:
            raise ValueError(f"Inconsistent arithmetic targets at {p}")


def training(prefix: Path, inputs: dict[str, str]) -> Training:
    meta: dict = completed(prefix.relative_to(ROOT).as_posix())
    output: str = str(prefix.with_suffix(".pt"))
    if output not in inputs or inputs[output] != meta["outputs"][output] or "--holdout" not in meta["argv"]:
        raise ValueError(f"Unrecognized training source for {prefix}")
    return Training(script_minutes(prefix.with_suffix(".log")), meta["wall_seconds"] / 60)


def read_run(file: Path, model: str, rule: Literal["t", "g"], policy: Path | None, backbone: Path) -> Run:
    meta: dict = read(file.with_suffix(".json"))
    ev: dict = completed(file.relative_to(ROOT).as_posix() + "-eval")
    costs = [meta["settings"][f"{model}/{rule}{i}"] for i in range(len(TAUS))]
    correct: Curve = curve(file, model, rule)
    np.testing.assert_allclose(correct.mean(1), [entry["accuracy"] for entry in costs], rtol=0, atol=1e-12)
    with np.load(file.with_suffix(".npz")) as z:
        for j, cost in enumerate(costs):
            key: str = f"{model}/{rule}{j}"
            np.testing.assert_array_equal(z[key + "__pred"] == z["labels"], correct[j])
            np.testing.assert_allclose(z[key + "__tokens"].mean(), cost["tokens"], rtol=0, atol=1e-10)
    adapted: bool = file.parent == STAGE3
    bb: Training = training(backbone, ev["inputs"]) if adapted else Training(0., 0.)
    fit: Training = training(policy, ev["inputs"]) if policy else Training(0., 0.)
    return Run(correct, meta["parameters"][model] if policy else 0, meta["selection_gflops"][model],
               mean(c["tokens"] for c in costs), mean(c["gflops"] for c in costs), fit, bb)


def verified_gap(delta: Curve, expected: Contrast) -> Contrast:
    """Recompute all paired, seed-specific and per-threshold intervals from individual videos."""
    result: Contrast = paired(delta)
    for a, b in zip([result["pooled"], *result["by_seed"], *result["by_threshold"]],
                    [expected["pooled"], *expected["by_seed"], *expected["by_threshold"]], strict=True):
        np.testing.assert_allclose([a[k] for k in ("mean", "lo", "hi")],
                                   [b[k] for k in ("mean", "lo", "hi")], atol=1e-12, rtol=0)
    return result


def metrics(runs: list[Run]) -> Row:
    if len({(r.parameters, r.selector_gflops) for r in runs}) != 1:
        raise ValueError("Policy architecture changes between seeds")
    z: Curve = np.stack([r.accuracy for r in runs])
    accuracy = bootstrap(100 * z.mean((0, 1)))
    tokens: float = mean(r.tokens for r in runs)
    return {"top1_pct": accuracy["mean"], "lo_pct": accuracy["lo"], "hi_pct": accuracy["hi"],
            "policy_params": runs[0].parameters, "selection_gflops": runs[0].selector_gflops,
            "dev_gflops": mean(r.gflops for r in runs), "tokens": tokens, "reduction_pct": 100 * (1 - tokens / 1568),
            "policy_minutes": mean(r.policy.minutes for r in runs), "policy_wall_minutes": mean(r.policy.wall_minutes for r in runs),
            "adapt_minutes": mean(r.backbone.minutes for r in runs),
            "adapt_wall_minutes": mean(r.backbone.wall_minutes for r in runs)}


def differences(gaps: dict[str, Contrast], method: str, seed: int | None, name: str) -> Row:
    if method not in gaps:
        return {name + "_" + k + "_pp": None for k in ("mean", "lo", "hi")}
    interval = gaps[method]["pooled"] if seed is None else gaps[method]["by_seed"][seed]
    return {name + "_" + k + "_pp": interval[k] for k in ("mean", "lo", "hi")}


def export(folder: Path, runs: dict[str, list[Run]], primary: dict[str, Contrast], second: dict[str, Contrast],
           comparator: str) -> None:
    """Each mean weights the three policy seeds equally. Training minutes are per run, excluding joint setup."""
    rows: list[Row] = []
    for name, entries in runs.items():
        # Stages 1 and 2 reuse one deterministic RLT reference. Stage 3 has three separately tuned backbones.
        seeds = (None,) if name == "rlt" and folder != STAGE3 else (*SEEDS, None)
        for s in seeds:
            data = entries if s is None else [entries[s]]
            rows.append({"method": name, "seed": "mean" if s is None else s, **metrics(data),
                         **differences(primary, name, s, "vs_rlt"), **differences(second, name, s, comparator)})
    write_table(folder / "development_summary.csv", rows)


def accuracy(entries: list[Run]) -> Curve:
    return np.stack([x.accuracy for x in entries])


def policy_data(files: list[Path], sources: dict[str, list[Path]], rule: Literal["t", "g"]) -> dict[str, list[Run]]:
    backbone = DEV / "backbone"
    shared = completed("stage1/backbone")["outputs"][str(backbone.with_suffix(".pt"))]
    runs: dict[str, list[Run]] = {"rlt": [read_run(p, "rlt", "t", None, backbone) for p in files]}
    for name, paths in sources.items():
        runs[name] = []
        for file, path in zip(files, paths, strict=True):
            for run in (read(path.with_suffix(".json")), read(file.parent / f"{file.name}-eval.json")):
                if run["inputs"][str(backbone.with_suffix(".pt"))] != shared:
                    raise ValueError(f"{path} does not use the verified Stage 1 backbone")
            runs[name].append(read_run(file, path.name, rule, path, backbone))
    return runs


def cost_points(files: list[Path], sources: dict[str, list[Path]], rule: Literal["t", "g"]) -> list[Row]:
    """Expose actual development costs separately from the seven training targets and calibration residuals."""
    rows: list[Row] = []
    for s, p in enumerate(files):
        ev = read(p.with_suffix(".json"))
        for name, paths in sources.items():
            model = paths[s].name
            for i, t in enumerate(ev["grid"]):
                op = ev["settings"][f"{model}/{rule}{i}"]
                ref = ev["settings"][f"rlt/t{i}"]
                if name == "frame":
                    fit_tokens = 392 + 24 * t["k"]
                    fit_g = op["gflops"]
                else:
                    fit = ev["knobs"][model][i + (7 if rule == "g" else 0)]
                    fit_tokens, fit_g = 1568 * fit["fraction"], fit["gflops"]
                rows.append({"method": name, "seed": s, "tau": t["tau"], "train_rlt_tokens": t["fraction"] * 1568,
                             "train_tokens": fit_tokens, "train_rlt_gflops": t["gflops"], "train_gflops": fit_g,
                             "dev_rlt_tokens": ref["tokens"], "dev_tokens": op["tokens"],
                             "dev_rlt_gflops": ref["gflops"], "dev_gflops": op["gflops"],
                             "dev_rlt_pct": 100 * ref["accuracy"], "dev_top1_pct": 100 * op["accuracy"]})
    return rows


def panel(left: float, space: float) -> tuple[Figure, Axes, Axes]:
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.12))
    fig.subplots_adjust(left=left, right=.98, bottom=.18, top=.77, wspace=space)
    legend(fig, [Line2D([], [], marker="o", color=BLUE, lw=1.4, ms=5, label="Mean and 95% paired CI"),
                 *[sym(color, mark, f"Seed {s}") for s, (mark, color) in enumerate(SEED_STYLE)]], 4)
    return fig, a, b


def forest(ax: Axes, values: dict[str, Contrast | None], title: str) -> None:
    ax.set_title(title)
    ax.set(yticks=range(len(values)), yticklabels=list(values), ylim=(len(values) - .53, -.52),
           xlabel="Top-1 difference (points)")
    ax.axvline(0, lw=.9, color=TEXT, zorder=1)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for j, score in enumerate(values.values()):
        if j % 2 == 1:
            ax.axhspan(j - .5, j + .5, color="#F3F6FA", zorder=0)
        if score is None:
            ax.text(.53, j, "Reference", transform=ax.get_yaxis_transform(), va="center", ha="center",
                    color=TEXT, fontsize=8, bbox={"color": "white", "pad": 1.2})
            continue
        average: Gap = score["pooled"]
        ax.hlines(j - .17, average["lo"], average["hi"], color=BLUE, lw=1.55, zorder=2)
        ax.plot(average["mean"], j - .17, marker="o", color=BLUE, ms=6.2, mec="white", mew=.55)
        for s, (mark, color) in enumerate(SEED_STYLE):
            ax.plot(score["by_seed"][s]["mean"], j + .185 + (s - 1) * .155, marker=mark, color=color,
                    ms=4.7, mec="white", mew=.5)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.margins(x=.09)


def recipes_figure(scores: dict[str, Contrast]) -> None:
    fig, a, b = panel(.112, .32)
    forest(a, {f"Recipe {k}": scores[k] for k in RECIPES}, "A   Recipe minus RLT")
    b.set_title("B   Difference by budget")
    b.set(xticks=range(7), xticklabels=[f"{t:g}" for t in TAUS], xlabel="RLT threshold τ",
          ylabel="Top-1 difference (points)", ylim=(-.92, 1.05), yticks=[-.5, 0, .5, 1.])
    b.grid(axis="y")
    b.axhline(0, lw=.9, color=TEXT)
    for key, color, marker in (("A", GRAY, "D"), ("B", GREEN, "s"), ("D", BLUE, "o")):
        b.plot([p["mean"] for p in scores[key]["by_threshold"]], color=color, marker=marker, ms=5.4,
               lw=1.5, mec="white", mew=.5, label=key)
    b.legend(ncol=3, loc="lower center", borderaxespad=.1, columnspacing=1.15, handletextpad=.35, handlelength=1.3)
    save(fig, "dev_recipes")


def architecture_figure(primary: dict[str, Contrast], second: dict[str, Contrast]) -> None:
    names = {"base": "Base", "wide": "Width 256", "feat4": "4 blocks", "roll8": "8 rollouts"}
    fig, a, b = panel(.124, .18)
    forest(a, {names[k]: primary[k] for k in ARCH}, "A   Policy minus RLT")
    forest(b, {names[k]: second[k] if k != "base" else None for k in ARCH}, "B   Policy minus base")
    b.set_yticklabels([])
    b.axvline(.3, lw=1., ls="--", color=INK, zorder=1)
    b.text(.3, -.28, " +0.3", color=INK, fontsize=8, ha="left", va="center")
    save(fig, "dev_architecture")


def policies() -> None:
    validate_sources(RECIPE_FILES + ARCH_FILES)
    d1: dict = read(DEV / "decision.json")
    d2: dict = read(STAGE2 / "decision.json")
    recipes = {key: [DEV / f"{key}_s{s}" for s in SEEDS] for key in (*RECIPES, "frame")}
    r1 = policy_data(RECIPE_FILES, recipes, "t")
    top = {k: accuracy(v) for k, v in r1.items()}
    np.testing.assert_allclose(top["rlt"].mean() * 100, d1["full_rlt_pct"])
    for key in recipes:
        np.testing.assert_allclose(top[key].mean() * 100, d1["mean_pct"][key])
    if max(RECIPES, key=lambda k: (top[k].sum(), k == "D")) != d1["recipe"]:
        raise ValueError("The selected recipe differs from the held-out results")
    primary = {k: verified_gap(top[k] - top["rlt"], d1["versus_rlt"][k]) for k in RECIPES}
    versus_d = {k: verified_gap(top[k] - top["D"], d1["versus_D"][k]) for k in ("A", "B")}
    export(DEV, r1, primary, versus_d, "vs_D")
    write_table(DEV / "development_points.csv", cost_points(RECIPE_FILES, recipes, "t"))
    recipes_figure(primary)

    variants = {k: recipes[d1["recipe"]] if k == "base" else [STAGE2 / f"{k}_s{s}" for s in SEEDS] for k in ARCH}
    r2 = policy_data(ARCH_FILES, variants, "g")
    score = {k: accuracy(v) for k, v in r2.items()}
    np.testing.assert_array_equal(score["rlt"], top["rlt"])
    for k in variants:
        np.testing.assert_allclose(score[k].mean() * 100, d2["mean_pct"][k])
    versus_rlt = {k: verified_gap(score[k] - score["rlt"], d2["vs_rlt"][k]) for k in ARCH}
    versus_base = {k: verified_gap(score[k] - score["base"], d2["vs_base"][k]) for k in ARCH}
    passes = [k for k, v in versus_base.items() if v["pooled"]["mean"] >= .3 and all(
        seed["mean"] > 0 for seed in v["by_seed"])]
    winner = max(passes, key=lambda k: versus_base[k]["pooled"]["mean"]) if passes else "base"
    if passes != d2["passed"] or winner != d2["architecture"]:
        raise ValueError("The saved architecture decision differs from the paired result")
    rows = cost_points(ARCH_FILES, variants, "g")
    for k in variants:
        residuals = [float(r["train_gflops"]) - float(r["train_rlt_gflops"]) for r in rows if r["method"] == k]
        np.testing.assert_allclose(residuals, np.ravel(d2["calibration_residual_gflops"][k]), rtol=0, atol=1e-12)
    export(STAGE2, r2, versus_rlt, versus_base, "vs_base")
    write_table(STAGE2 / "development_points.csv", rows)
    architecture_figure(versus_rlt, versus_base)


def adaptation() -> None:
    """Read the frozen Stage 3 decisions. Random placement uses SPLIT-V's original score as its baseline."""
    decision = read(STAGE3 / "decision.json")
    selected = choice()
    if decision["stages_sha256"] != selection_hashes() or any(
            decision[k] != v for k, v in selected._asdict().items()):
        raise ValueError("Stage 3 used different development decisions")
    arms = {k: [STAGE3 / f"dev_{k}_s{s}" for s in SEEDS] for k in ARMS}
    validate_sources(RECIPE_FILES + ARCH_FILES + [p for paths in arms.values() for p in paths])
    before = {
        "rlt": np.stack([curve(p, "rlt", "t") for p in ARCH_FILES]),
        "splitv": np.stack([curve(p, initial_policy(selected, s).stem, "t") for s, p in enumerate(ARCH_FILES)]),
        "perframe": np.stack([curve(p, f"frame_s{s}", "t") for s, p in enumerate(RECIPE_FILES)])}
    runs: dict[str, list[Run]] = {}
    for name, files in arms.items():
        runs[name] = []
        for s, p in enumerate(files):
            model = f"policy_{name}_s{s}" if name != "rlt" else "rlt"
            path = STAGE3 / model if name != "rlt" else None
            runs[name].append(read_run(p, model, "t", path, STAGE3 / f"backbone_{name}_s{s}"))
    after = {k: accuracy(v) for k, v in runs.items()}
    for prefix, scores in (("before_pct", before), ("after_pct", after)):
        for name, z in scores.items():
            np.testing.assert_allclose(z.mean((1, 2)) * 100, decision[prefix][name]["by_seed"], rtol=0, atol=1e-12)
    gains = {k: verified_gap(v - before["splitv" if k == "random" else k], decision["change_pp"][k])
             for k, v in after.items()}
    prev = before["splitv"] - before["rlt"]
    new = after["splitv"] - after["rlt"]
    previous = verified_gap(prev, decision["old_lead_pp"])
    current = verified_gap(new, decision["new_lead_pp"])
    growth = verified_gap(new - prev, decision["lead_growth_pp"])
    shuffled = verified_gap(after["random"] - after["rlt"], decision["shuffled_vs_rlt_pp"])
    control = verified_gap(after["splitv"] - after["random"], decision["splitv_vs_shuffled_pp"])
    if decision["adapt"] != all(r["mean"] >= .3 for r in growth["by_seed"]):
        raise ValueError("The decision does not correspond to the lead-growth criterion")
    export(STAGE3, runs, {"splitv": current, "random": shuffled}, gains, "vs_before")
    fig, a, b = panel(.14, .42)
    forest(a, {"SPLIT-V": gains["splitv"], "RLT": gains["rlt"], "Per-frame": gains["perframe"],
               "Shuffled": gains["random"]}, "A   Adaptation gain")
    forest(b, {"Before": previous, "After": current, "Growth": growth, "vs shuffle": control}, "B   SPLIT-V lead")
    b.vlines(.3, 1.55, 2.45, lw=1, color=INK, ls="--")
    save(fig, "dev_adaptation")


def main() -> None:
    dispatch = {"policies": policies, "adaptation": adaptation}
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=dispatch)
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        dispatch[args.stage]()


if __name__ == "__main__":
    main()
