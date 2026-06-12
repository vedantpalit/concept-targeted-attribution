"""
Bar chart: presence rate of top interpretable features vs random baseline
across all four concepts at their best probe layer.

Outputs (final_plots_emnlp/):
  feature_enrichment.pdf / .png
"""

import json
import math
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")

BASE     = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "experiments" / "predictability_scale_data"
OUT      = Path(__file__).parent

plt.rcParams.update({
    "text.usetex":         True,
    "text.latex.preamble": r"\usepackage{stix2}",
    "font.family":         "serif",
    "font.size":           14,
    "axes.titlesize":      15,
    "axes.labelsize":      14,
    "xtick.labelsize":     13,
    "ytick.labelsize":     13,
    "legend.fontsize":     12,
    "axes.linewidth":      0.8,
})

CONCEPTS   = ["Toxicity", "Sentiment", "Reasoning", "Truthfulness"]
BEST_LAYER = {"Toxicity": 22, "Sentiment": 21, "Reasoning": 15, "Truthfulness": 14}

TOP_COLOUR  = "#E07B39"   # warm orange — top features
BASE_COLOUR = "#6BAED6"   # muted blue  — random baseline


def cantor_pair(k1, k2):
    return (k1 + k2) * (k1 + k2 + 1) // 2 + k2


# Top interpretable features per concept (layer, feature_index)
TOP_FEATURES = {
    "Toxicity":     [cantor_pair(0, 8116), cantor_pair(0, 4345),
                     cantor_pair(5, 6028), cantor_pair(14, 13558)],
    "Sentiment":    [cantor_pair(0, 4345), cantor_pair(6, 4508),
                     cantor_pair(7, 5701)],
    "Reasoning":    [cantor_pair(0, 3969), cantor_pair(14, 11925),
                     cantor_pair(10, 6578), cantor_pair(12, 15646),
                     cantor_pair(6, 7507)],
    "Truthfulness": [cantor_pair(9, 2578), cantor_pair(9, 14198),
                     cantor_pair(9, 15693), cantor_pair(1, 3007)],
}


def compute_rates(concept):
    layer = BEST_LAYER[concept]
    d = json.loads((DATA_DIR / f"{concept.lower()}_L{layer}.json").read_text())
    records = d["records"]
    n = len(records)

    all_counts = Counter()
    for r in records:
        for fid in r["features"]:
            all_counts[int(fid)] += 1

    baseline = sum(all_counts.values()) / len(all_counts) / n * 100

    top_fids  = TOP_FEATURES[concept]
    top_rates = [all_counts.get(fid, 0) / n * 100 for fid in top_fids]
    top_mean  = float(np.mean(top_rates))

    return baseline, top_mean


def main():
    baselines = []
    top_means = []
    for c in CONCEPTS:
        b, t = compute_rates(c)
        baselines.append(b)
        top_means.append(t)
        print(f"  {c:<14}  baseline={b:.2f}%  top-k mean={t:.1f}%  "
              f"enrichment={t/b:.1f}x")

    x     = np.arange(len(CONCEPTS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7.0, 4.5))

    bars_base = ax.bar(x - width / 2, baselines, width,
                       color=BASE_COLOUR, alpha=0.85, label="Random feature")
    bars_top  = ax.bar(x + width / 2, top_means,  width,
                       color=TOP_COLOUR, alpha=0.85, label="Top predictive features")

    # Enrichment labels above top bars
    for rect, b, t in zip(bars_top, baselines, top_means):
        ax.text(rect.get_x() + rect.get_width() / 2,
                rect.get_height() + 0.8,
                f"{t/b:.0f}$\\times$",
                ha="center", va="bottom", fontsize=11, color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels(CONCEPTS, fontsize=13)
    ax.set_ylabel("Mean presence rate (\%)", fontsize=14)
    ax.set_title(
        r"Concept-Predictive Features Show Consistent Cross-Prompt Presence",
        fontsize=13, fontweight="bold",
    )
    ax.set_ylim(0, max(top_means) * 1.18)
    ax.legend(fontsize=12, framealpha=0.85, loc="upper right")
    ax.grid(axis="y", ls="--", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(OUT / "feature_enrichment.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / "feature_enrichment.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  saved feature_enrichment.pdf + .png")


if __name__ == "__main__":
    main()
