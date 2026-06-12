"""
Probe validation accuracy trajectories across layers — Llama-3.2-1B.
Mirrors the style of final_plots/probe_accuracy_trajectories.png.
Reads from probe_predictability_scale_llama_features.csv.
"""

import csv
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE        = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE / "experiments" / "predictability_results"
OUT         = Path(__file__).parent

plt.rcParams.update({
    "text.usetex":         True,
    "text.latex.preamble": r"\usepackage{stix2}",
    "font.family":         "serif",
    "font.size":           13,
    "axes.titlesize":      14,
    "axes.labelsize":      13,
    "xtick.labelsize":     12,
    "ytick.labelsize":     12,
    "legend.fontsize":     11,
    "axes.linewidth":      0.9,
})

COLOURS = {
    "Toxicity":     "#D7263D",
    "Sentiment":    "#1B85B8",
    "Reasoning":    "#2CA02C",
    "Truthfulness": "#9467BD",
}
MARKERS = {
    "Toxicity":     "o",
    "Sentiment":    "s",
    "Reasoning":    "^",
    "Truthfulness": "D",
}


def load_val_accs():
    data = {}
    with open(RESULTS_DIR / "probe_predictability_scale_llama_features.csv") as f:
        for r in csv.DictReader(f):
            concept = r["concept"].capitalize()
            layer   = int(r["layer"])
            val_acc = float(r["val_acc"]) * 100
            if concept not in data:
                data[concept] = {}
            data[concept][layer] = val_acc
    return data


def main():
    data = load_val_accs()

    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    for concept, col in COLOURS.items():
        layers = sorted(data[concept])
        vals   = [data[concept][l] for l in layers]
        ax.plot(layers, vals, color=col, lw=2.0,
                marker=MARKERS[concept], ms=6,
                markeredgecolor="white", markeredgewidth=0.5,
                label=concept)

    ax.set_xlabel("Model Layer")
    ax.set_ylabel("Validation Accuracy (\%)")
    ax.set_title("Linear Probe Accuracy Across Layers")
    ax.set_ylim(50, 100)
    ax.set_xticks(range(0, 16, 2))
    ax.legend(loc="lower right", framealpha=0.92, edgecolor="0.75",
              borderpad=0.7, handlelength=1.8)
    ax.grid(True, which="major", ls="--", lw=0.5, alpha=0.5, color="grey")
    ax.set_axisbelow(True)
    fig.tight_layout()

    name = "probe_accuracy_trajectories_llama"
    fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {name}.pdf + .png")


if __name__ == "__main__":
    main()
