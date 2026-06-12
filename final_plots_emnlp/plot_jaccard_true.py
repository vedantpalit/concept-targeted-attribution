"""
True circuit stability Jaccard J(L, L-1) averaged across 100 prompts.

Reads experiments/predictability_results/{concept}_jaccard_scale.json
(produced by experiments/compute_jaccard_scale.py on Vast).

Outputs (final_plots_emnlp/):
  jaccard_true_combined.pdf/png   — 2x2 panel, all four concepts
  jaccard_true_{concept}.pdf/png  — individual per-concept figures
"""

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")

BASE     = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "experiments" / "predictability_results"
OUT      = Path(__file__).parent

plt.rcParams.update({
    "text.usetex":         True,
    "text.latex.preamble": r"\usepackage{stix2}",
    "font.family":         "serif",
    "font.size":           12,
    "axes.titlesize":      13,
    "axes.labelsize":      12,
    "xtick.labelsize":     11,
    "ytick.labelsize":     11,
    "legend.fontsize":     10,
    "axes.linewidth":      0.8,
})

COLOURS = {
    "toxicity":     "#D7263D",
    "sentiment":    "#1B85B8",
    "reasoning":    "#2CA02C",
    "truthfulness": "#9467BD",
}
BEST_LAYER = {
    "toxicity": 22, "sentiment": 21, "reasoning": 15, "truthfulness": 14,
}


def savefig(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf + .png")


def load_concept(concept):
    fp = DATA_DIR / f"{concept}_jaccard_scale.json"
    return json.loads(fp.read_text())


def plot_single(concept, data):
    col    = COLOURS[concept]
    best_L = BEST_LAYER[concept]
    curve  = data["curve"]
    Ls     = sorted(int(L) for L in curve)
    mus    = np.array([curve[str(L)]["mean"] for L in Ls])
    stds   = np.array([curve[str(L)]["std"]  for L in Ls])
    ns     = curve[str(Ls[0])]["n"] if Ls else 0

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(Ls, mus, color=col, lw=2.0, marker="o", ms=4.0,
            markeredgecolor="white", markeredgewidth=0.5)
    ax.fill_between(Ls, mus - stds, mus + stds, color=col, alpha=0.18)
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"Jaccard$(L,\, L-1)$")
    ax.set_title(f"Circuit Stability : {concept.capitalize()}", fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(0, 26, 2))
    ax.grid(ls="--", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    savefig(fig, f"jaccard_true_{concept}")


def plot_combined(all_data):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    axes = axes.ravel()

    for idx, concept in enumerate(COLOURS):
        ax     = axes[idx]
        col    = COLOURS[concept]
        best_L = BEST_LAYER[concept]
        curve  = all_data[concept]["curve"]
        Ls     = sorted(int(L) for L in curve)
        mus    = np.array([curve[str(L)]["mean"] for L in Ls])
        stds   = np.array([curve[str(L)]["std"]  for L in Ls])
        ns     = curve[str(Ls[0])]["n"] if Ls else 0

        ax.plot(Ls, mus, color=col, lw=1.8, marker="o", ms=3.5,
                markeredgecolor="white", markeredgewidth=0.4)
        ax.fill_between(Ls, mus - stds, mus + stds, color=col, alpha=0.18)
        ax.set_title(f"Circuit Stability : {concept.capitalize()}", fontweight="bold")
        ax.set_ylabel(r"Jaccard$(L,\, L-1)$")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(range(0, 26, 4))
        ax.grid(ls="--", lw=0.4, alpha=0.4)
        ax.set_axisbelow(True)

    for ax in axes[2:]:
        ax.set_xlabel("Layer")

    fig.suptitle("Circuit Stability", fontsize=12, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "jaccard_true_combined")


def main():
    print("Loading data...")
    all_data = {}
    for concept in COLOURS:
        all_data[concept] = load_concept(concept)
        curve = all_data[concept]["curve"]
        best_L = BEST_LAYER[concept]
        j = curve.get(str(best_L), {})
        print(f"  {concept}: J at L{best_L} = {j.get('mean', float('nan')):.3f} "
              f"+/- {j.get('std', float('nan')):.3f}")

    print("\nGenerating figures...")
    for concept in COLOURS:
        plot_single(concept, all_data[concept])
    plot_combined(all_data)
    print(f"\nAll figures saved to {OUT}/")


if __name__ == "__main__":
    main()
