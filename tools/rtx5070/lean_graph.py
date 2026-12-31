"""Display the frozen budget sweep and timing differences for the three corpora."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from lean_tables import CASES, OUT, load

INK = "#152e48"
SLATE = "#48647c"
POS = "#006c61"
NEG = "#aa3e23"
GRID = "#dce6ec"


def main() -> None:
    pairs = [r for r in load("paired.csv") if r["seed"] == "mean" and r["family"] == "aware"
             and r["baseline"] == "fine_rlt" and r["target"] != "pooled"]
    ticks = {(r["case"], r["target"], r["bs"]): r for r in load("comparison.csv") if r["family"] == "aware"}
    fig = plt.figure(figsize=(13.9, 11.3), facecolor="white")
    fig.text(.05, .958, "SPLIT-V    /    RTX 5070     •     THREE SEEDS     •     PACKED INFERENCE", color=POS,
             size=10, weight="bold")
    fig.text(.05, .91, "Accuracy gains were largest at low token budgets", size=22, color=INK, weight="bold")
    fig.text(.05, .877, "Hardware-aware student compared with fine-only RLT. Positive values favor the student.",
             color=SLATE, size=12.5)
    for x, title in ((.05, "Dataset"), (.24, "Target"), (.344, "Top-1 difference, percentage points"),
                     (.684, "Whole-model time saved")):
        fig.text(x, .827, title, color=INK, size=11.2, weight="bold")
    fig.text(.344, .805, "Point estimate and paired 95% interval", size=9.2, color=SLATE)
    for j, bs in enumerate((1, 8, 32)):
        fig.text(.727 + j * .091, .805, f"Batch {bs}", size=9.5, color=SLATE, ha="center")
    ax = fig.add_axes([.05, .155, .91, .639])
    ax.set(xlim=(0, 100), ylim=(-.5, 18.5))
    ax.invert_yaxis()
    ax.axis("off")

    def project(value: float) -> float:
        return 35.4 + 2.35 * value

    for x in (0, 2, 4, 6, 8, 10):
        ax.plot([project(x)] * 2, [-.5, 18.5], lw=1 if x else 1.5, color=GRID if x else SLATE)
        ax.text(project(x), 18.98, str(x), ha="center", va="center", size=9, color=SLATE)
    i = 0.
    for case, name, note in zip(CASES, ("UCF101", "HMDB51", "Something-\nSomething V2"),
                                ("Split 1 • 3,783 clips", "3 splits • 1,530 per split", "24,777 validation clips"), strict=True):
        ax.text(0, i + .04, name, size=12, weight="bold", color=INK, va="center", linespacing=1.1)
        ax.text(0, i + (1.04 if case == "ssv2" else .69), note, size=9, color=SLATE)
        for r in (x for x in pairs if x["case"] == case):
            t = r["target"]
            a, b, c = [float(r[k]) for k in ("group_lo_pp", "gap_pp", "group_hi_pp")]
            clr = POS if b >= 0 else NEG
            ax.text(25.1, i, f"{100*float(r['fraction']):.1f}%", va="center", ha="right", size=10, color=INK)
            ax.plot([project(a), project(c)], [i, i], color=clr, lw=1.9)
            ax.scatter([project(b)], [i], color=clr, s=32, zorder=5)
            ax.text(66.2, i, f"{b:+.2f}", ha="right", va="center", size=10, color=clr, weight="bold")
            for j, bs in enumerate((1, 8, 32)):
                entry = ticks[case, t, str(bs)]
                saving = float(entry["fine_rlt_saved_pct"])
                x = 69.6 + 10 * j
                ax.add_patch(Rectangle((x, i - .466), 9.78, .932, linewidth=0,
                                       facecolor="#d8f1ec" if saving > 0 else "#fae9e4"))
                ax.text(x + 4.89, i, f"{saving:+.2f}%", va="center", ha="center", size=9.6,
                        color=POS if saving > 0 else NEG, weight="bold")
                if entry["passes"] == "True":
                    ax.add_patch(Rectangle((x + .07, i - .45), 9.64, .9, fill=False, edgecolor=POS, lw=1.65))
            i += 1.
        if case != CASES[-1]:
            ax.plot([0, 99.5], [i - .25] * 2, color=GRID, lw=1)
            i += .5
    fig.text(.05, .087, "Outlined cells were faster on every paired repeat and had a nonnegative lower accuracy bound.",
             size=10.2, color=INK, weight="bold")
    fig.text(.05, .059, "Targets were calibrated on training clips. Actual token counts differ. Accuracy uses full splits and pointwise bootstrap intervals.",
             color=SLATE, size=9.6)
    fig.text(.05, .035, "Timings use 448 clips per split on a shared desktop and exclude decoding, transfer and normalization. Sub-percent gaps warrant caution.",
             color=SLATE, size=9.6)
    fig.savefig(OUT / "sweep.png", dpi=145)
    fig.savefig(OUT / "sweep.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
