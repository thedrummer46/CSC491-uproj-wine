"""The Results histogram: % new code per step, one line per treatment.

    python scripts/histogram.py      # writes results/newcode.png and .pdf

As the spec asks: x = step, y = % new code from the git tags (cloc per
tag, scripts/newcode.py), one line per treatment. A step's % is its lines
as a share of that treatment's whole ladder (steps 1..10), averaged over
repeats, as in the spec's car-yard table. Falling lines mean reuse is
real; flat lines (about 10% a step) mean the rival wins.

Colour is the background (plain, scikit-learn, ezr); dashed = told to
reuse; T7, our own code, is the dark line with markers.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STEPS = list(range(1, 11))
STYLE = {  # treatment: (label, colour, dashes, width, marker)
    "t1": ("T1 plain", "#2a78d6", "-", 1.1, None),
    "t2": ("T2 plain, reuse", "#2a78d6", "--", 1.1, None),
    "t3": ("T3 sklearn", "#eb6834", "-", 1.1, None),
    "t4": ("T4 sklearn, reuse", "#eb6834", "--", 1.1, None),
    "t5": ("T5 ezr", "#1baf7a", "-", 1.1, None),
    "t6": ("T6 ezr, reuse", "#1baf7a", "--", 1.1, None),
    "t7": ("T7 ours (by hand)", "#2b2b29", "-", 1.8, "o"),
}
INK, MUTED, GRID = "#1f1f1e", "#5c5b55", "#e4e3de"


def main():
    pct = {}
    with open(ROOT / "results" / "newcode.csv", newline="") as f:
        for r in csv.DictReader(f):
            pct.setdefault(r["treatment"], {})[int(r["step"])] = float(r["pct_new"])
    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif",
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(5.4, 1.55))
    ax.axhline(10, color=MUTED, linewidth=0.6, linestyle=":")
    ax.text(10.35, 10, "flat\n(rival)", color=MUTED, fontsize=6, va="center")
    for t, (label, colour, dash, width, marker) in STYLE.items():
        ax.plot(STEPS, [pct[t][n] for n in STEPS], color=colour, linestyle=dash,
                linewidth=width, marker=marker, markersize=2.8, label=label,
                zorder=3 if t == "t7" else 2)
    ax.set_xticks(STEPS)
    ax.set_xlim(0.7, 11.3)
    ax.set_ylim(0, None)
    ax.set_xlabel("step")
    ax.set_ylabel("% new code")
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=6, loc="center left",
              bbox_to_anchor=(1.08, 0.5), handlelength=2.4)
    fig.tight_layout(pad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "results" / f"newcode.{ext}", dpi=250)


if __name__ == "__main__":
    main()
