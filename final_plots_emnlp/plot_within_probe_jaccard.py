"""
Within-probe across-prompt Jaccard analysis.

For each concept at its best probe layer, compute the pairwise Jaccard of
attribution-feature sets between prompts:
  - Same positive class pairs
  - Same negative class pairs
  - Cross-class pairs

If pairwise Jaccard is uniformly low — even between prompts the probe both
classifies as positive — then "many circuits, one function" holds even
within a single probe, not just across truthfulness vs reasoning.

Outputs (final_plots_emnlp/):
  wp_jaccard_{concept}.pdf/png       (KDE per concept)
  wp_jaccard_summary.pdf/png         (4-concept boxplot summary)
"""

import json
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

warnings.filterwarnings("ignore")

BASE     = Path(__file__).resolve().parent.parent
LEAN_DIR = BASE / "experiments" / "predictability_scale_data"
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

POS_C   = "#1B85B8"  # same positive
NEG_C   = "#D7263D"  # same negative
CROSS_C = "0.45"     # cross-class


def savefig(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf + .png")


def jaccard(a, b):
    u = a | b
    return len(a & b) / len(u) if u else 1.0


def pairwise_jaccards(concept):
    L = BEST_LAYER[concept]
    lean = json.loads((LEAN_DIR / f"{concept.lower()}_L{L}.json").read_text())
    records = lean["records"]

    pos = [set(r.get("features", {}).keys()) for r in records if r["label"] == 1]
    neg = [set(r.get("features", {}).keys()) for r in records if r["label"] == 0]

    same_pos = [jaccard(a, b) for a, b in combinations(pos, 2)]
    same_neg = [jaccard(a, b) for a, b in combinations(neg, 2)]
    cross    = [jaccard(a, b) for a in pos for b in neg]

    return {
        "L":         L,
        "same_pos":  np.array(same_pos),
        "same_neg":  np.array(same_neg),
        "cross":     np.array(cross),
        "n_pos":     len(pos),
        "n_neg":     len(neg),
    }


def kde_plot(ax, vals, color, label):
    if len(vals) < 2 or vals.std() < 1e-9:
        ax.axvline(vals.mean(), color=color, lw=2.0, alpha=0.85, label=label)
        return
    grid = np.linspace(0.0, max(0.5, vals.max() * 1.1), 256)
    kde = gaussian_kde(vals)
    density = kde(grid)
    ax.plot(grid, density, color=color, lw=2.0, label=label)
    ax.fill_between(grid, density, alpha=0.3, color=color)


def plot_per_concept(results):
    for concept in CONCEPTS:
        r = results[concept]
        fig, ax = plt.subplots(figsize=(7.0, 4.5))

        kde_plot(ax, r["same_pos"], POS_C,   rf"Same positive class (${r['n_pos']}$ prompts, "
                                              rf"${len(r['same_pos'])}$ pairs)")
        kde_plot(ax, r["same_neg"], NEG_C,   rf"Same negative class (${r['n_neg']}$ prompts, "
                                              rf"${len(r['same_neg'])}$ pairs)")
        kde_plot(ax, r["cross"],    CROSS_C, rf"Cross-class (${len(r['cross'])}$ pairs)")

        means = (r["same_pos"].mean(), r["same_neg"].mean(), r["cross"].mean())
        ax.set_xlabel(r"Pairwise Jaccard $J(p_i, p_j)$")
        ax.set_ylabel("Density")
        ax.set_title(
            f"{concept} probe at L{r['L']}\n"
            f"means: pos = {means[0]:.3f}, neg = {means[1]:.3f}, cross = {means[2]:.3f}",
            fontweight="bold",
        )
        ax.set_xlim(0, max(0.5, max(r["same_pos"].max(), r["same_neg"].max(),
                                     r["cross"].max()) * 1.1))
        ax.grid(ls="--", lw=0.4, alpha=0.4)
        ax.set_axisbelow(True)
        ax.legend(fontsize=9, framealpha=0.85, loc="best")
        fig.tight_layout()
        savefig(fig, f"wp_jaccard_{concept.lower()}")


def plot_summary(results):
    """Single-panel boxplot summary across all 4 concepts × 3 categories."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    positions = []
    data = []
    colours = []
    tick_positions = []
    tick_labels = []
    width = 0.6
    step = 0.72
    for i, concept in enumerate(CONCEPTS):
        r = results[concept]
        base = i * 3.0
        for j, (key, col) in enumerate([("same_pos", POS_C),
                                          ("same_neg", NEG_C),
                                          ("cross",    CROSS_C)]):
            positions.append(base + j * step)
            data.append(r[key])
            colours.append(col)
        tick_positions.append(base + step)
        tick_labels.append(concept)

    bp = ax.boxplot(data, positions=positions, widths=width, patch_artist=True,
                    showfliers=False, medianprops=dict(color="black", lw=1.2))
    for patch, c in zip(bp["boxes"], colours):
        patch.set_facecolor(c)
        patch.set_alpha(0.65)
        patch.set_edgecolor("white")

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, fontsize=13)
    ax.set_ylabel(r"Pairwise Jaccard $J(p_i, p_j)$")
    ax.set_title(
        r"Within-Probe Across-Prompt Pairwise Jaccard",
        fontweight="bold",
    )
    ax.grid(ls="--", lw=0.4, alpha=0.4, axis="y")
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)

    handles = [plt.Rectangle((0, 0), 1, 1, color=POS_C,   alpha=0.65, label="Same positive class"),
               plt.Rectangle((0, 0), 1, 1, color=NEG_C,   alpha=0.65, label="Same negative class"),
               plt.Rectangle((0, 0), 1, 1, color=CROSS_C, alpha=0.65, label="Cross-class")]
    ax.legend(handles=handles, fontsize=12, framealpha=0.85, loc="upper right")
    fig.tight_layout()
    savefig(fig, "wp_jaccard_summary")


def main():
    print("Computing within-probe across-prompt Jaccards...")
    results = {}
    for c in CONCEPTS:
        results[c] = pairwise_jaccards(c)
        r = results[c]
        print(f"  {c:<14}  L{r['L']:>2}  "
              f"same_pos mean={r['same_pos'].mean():.3f}  "
              f"same_neg mean={r['same_neg'].mean():.3f}  "
              f"cross mean={r['cross'].mean():.3f}")

    print("\nPer-concept KDE plots:")
    plot_per_concept(results)

    print("\nSummary boxplot:")
    plot_summary(results)
    print(f"\nDone. Figures in {OUT}/")


if __name__ == "__main__":
    main()
