"""
Per-probe belief curves: where does each probe earn its belief?

For each concept × layer L:
  - Belief gap:  mean(score | label=1)  -  mean(score | label=0)
  - Cumulative belief: normalised cumulative sum of class-aligned ΔS
      = what fraction of total belief has been acquired by layer L

The first plot is the analog of the val_acc curve but in raw belief units.
The second plot shows *when* belief is acquired: the elbow of each curve
marks the layer where the probe has formed most of its discriminative signal.

Outputs (final_plots_emnlp/):
  belief_gap_curve.pdf/png           one line per concept across layers
  belief_cumulative_curve.pdf/png    normalised cumulative belief (0→1)
"""

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

warnings.filterwarnings("ignore")

BASE     = Path(__file__).resolve().parent.parent
LEAN_DIR = BASE / "experiments" / "predictability_scale_data"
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

CONCEPTS = ["Toxicity", "Sentiment", "Reasoning", "Truthfulness"]
COLOURS = {
    "Toxicity":     "#D7263D",
    "Sentiment":    "#1B85B8",
    "Reasoning":    "#2CA02C",
    "Truthfulness": "#9467BD",
}
BEST_LAYER = {"Toxicity": 22, "Sentiment": 21, "Reasoning": 15, "Truthfulness": 14}
LAYERS = list(range(0, 26))


def savefig(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf + .png")


def load_scores(concept):
    """Returns {prompt_idx: {layer: score}, ...} and {prompt_idx: label}."""
    ckey = concept.lower()
    scores = {}
    labels = {}
    for L in LAYERS:
        fp = LEAN_DIR / f"{ckey}_L{L}.json"
        if not fp.exists():
            continue
        for r in json.loads(fp.read_text())["records"]:
            p = int(r["prompt_idx"])
            scores.setdefault(p, {})[L] = float(r["score"])
            labels[p] = int(r["label"])
    return scores, labels


def compute_cumulative_belief(concept):
    """Normalised cumulative class-aligned ΔS across layers."""
    scores, labels = load_scores(concept)
    dS_by_layer = {}
    for p, s in scores.items():
        sign = 1 if labels[p] == 1 else -1
        Ls_p = sorted(s.keys())
        for i in range(1, len(Ls_p)):
            L0, L1 = Ls_p[i - 1], Ls_p[i]
            dS_by_layer.setdefault(L1, []).append((s[L1] - s[L0]) * sign)

    Ls    = sorted(dS_by_layer.keys())
    means = np.array([np.mean(dS_by_layer[L]) for L in Ls])
    cumul = np.cumsum(means)
    # Normalise by final cumulative value so the curve ends at 1
    total = cumul[-1]
    if abs(total) > 1e-9:
        cumul = cumul / total
    return Ls, cumul


# ============================================================================
# Plot A: Belief-gap curve (mean_pos - mean_neg) across layers
# ============================================================================

def plot_belief_gap():
    fig, ax = plt.subplots(figsize=(7.0, 4.5))

    for concept in CONCEPTS:
        scores, labels = load_scores(concept)
        Ls = sorted({L for s in scores.values() for L in s})
        gap = []
        for L in Ls:
            pos = [s[L] for p, s in scores.items() if labels[p] == 1 and L in s]
            neg = [s[L] for p, s in scores.items() if labels[p] == 0 and L in s]
            gap.append(np.mean(pos) - np.mean(neg))
        ax.plot(Ls, gap, color=COLOURS[concept], lw=2.0, marker="o", ms=4.0,
                markeredgecolor="white", markeredgewidth=0.4, label=concept)

    ax.axhline(0, color="0.4", lw=0.8, ls=":", alpha=0.7)
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"Belief gap: $\bar{S}_{+} - \bar{S}_{-}$")
    ax.set_title("Belief Curves: Class-Discriminative Probe Belief Across Layers",
                 fontweight="bold")
    ax.set_xticks(range(0, 26, 2))
    ax.grid(ls="--", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(fontsize=10, framealpha=0.85, loc="upper left")
    fig.tight_layout()
    savefig(fig, "belief_gap_curve")


# ============================================================================
# Plot B: Normalised cumulative belief curve
# ============================================================================

def plot_cumulative_belief():
    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    concept_data = {}
    for concept in CONCEPTS:
        Ls, cumul = compute_cumulative_belief(concept)
        concept_data[concept] = (Ls, cumul)
        col = COLOURS[concept]
        ax.plot(Ls, cumul, color=col, lw=2.0, marker="o", ms=4.0,
                markeredgecolor="white", markeredgewidth=0.4, label=concept)

    # Vertical lines at decision layers, with markers where they hit each concept's curve
    for concept in CONCEPTS:
        Ls, cumul = concept_data[concept]
        best = BEST_LAYER[concept]
        col  = COLOURS[concept]
        ax.axvline(best, color=col, lw=1.2, ls="--", alpha=0.6)
        if best in Ls:
            idx  = Ls.index(best)
            yval = cumul[idx]
            ax.plot(best, yval, marker="D", ms=7, color=col,
                    markeredgecolor="white", markeredgewidth=0.6, zorder=5)
            # Label at top of the vertical line
            ax.text(best, 1.09, f"L{best}", ha="center", va="bottom",
                    fontsize=8, color=col, fontweight="bold")

    ax.axhline(0.5, color="0.4", lw=0.8, ls=":", alpha=0.6)
    ax.text(0.5, 0.52, r"50\% belief", transform=ax.get_yaxis_transform(),
            fontsize=9, color="0.4", va="bottom")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Fraction of total belief acquired")
    ax.set_title("Cumulative Belief Formation Across Layers",
                 fontweight="bold")
    ax.set_xticks(range(0, 26, 2))
    ax.set_ylim(-0.05, 1.22)
    ax.grid(ls="--", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(fontsize=10, framealpha=0.85, loc="upper left")
    fig.tight_layout()
    savefig(fig, "belief_cumulative_curve")


# ============================================================================
# Plot C: Smoothed class-aligned ΔS — rate of belief accumulation
# ============================================================================

def compute_delta_pos(concept):
    """Δmean_pos[L] = mean(score[L] | label=1) - mean(score[L-1] | label=1).
    Mirrors the decision_layer criterion in belief_transition.py (argmax of this)."""
    scores, labels = load_scores(concept)
    # mean positive-class score per layer
    mean_pos_by_L = {}
    for p, s in scores.items():
        if labels[p] != 1:
            continue
        for L, v in s.items():
            mean_pos_by_L.setdefault(L, []).append(v)
    Ls_all = sorted(mean_pos_by_L.keys())
    means  = {L: np.mean(mean_pos_by_L[L]) for L in Ls_all}
    # consecutive differences
    Ls     = Ls_all[1:]
    deltas = np.array([means[L] - means[Ls_all[i]] for i, L in enumerate(Ls)])
    return Ls, deltas


def plot_delta_s_smoothed():
    SIGMA = 1.5  # Gaussian kernel width in layers

    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    detected_layers = {}
    for concept in CONCEPTS:
        Ls, deltas   = compute_delta_pos(concept)
        smoothed     = gaussian_filter1d(deltas, sigma=SIGMA)
        # Normalise by peak so all concepts share the same y-scale
        peak = smoothed.max()
        if peak > 1e-9:
            smoothed_n = smoothed / peak
            deltas_n   = deltas   / peak
        else:
            smoothed_n = smoothed
            deltas_n   = deltas
        col = COLOURS[concept]

        # Decision layer = argmax of smoothed Δmean_pos
        peak_idx = int(np.argmax(smoothed))
        detected_layers[concept] = Ls[peak_idx]

        # Faint raw points for context
        ax.scatter(Ls, deltas_n, color=col, s=10, alpha=0.25, linewidths=0, zorder=2)
        # Smoothed normalised line
        ax.plot(Ls, smoothed_n, color=col, lw=2.2, label=concept, zorder=3)

        # Decision-layer marker at the smoothed peak
        ax.axvline(Ls[peak_idx], color=col, lw=1.1, ls="--", alpha=0.55, zorder=1)
        ax.plot(Ls[peak_idx], smoothed_n[peak_idx], marker="D", ms=7, color=col,
                markeredgecolor="white", markeredgewidth=0.6, zorder=5)

    ax.axhline(0, color="0.4", lw=0.8, ls=":", alpha=0.7)
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"Normalised $\Delta\bar{S}_{+}$ (positive-class mean, peak $= 1$)")
    ax.set_title(
        r"Decision Layer: Peak Rise in Positive-Class Probe Score ($\sigma\!=\!1.5$ smoothing)",
        fontweight="bold",
    )
    ax.set_xticks(range(0, 26, 2))
    ax.grid(ls="--", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(fontsize=10, framealpha=0.85, loc="upper left")
    fig.tight_layout()

    # Layer labels at top, positioned after tight_layout
    ymax = ax.get_ylim()[1]
    for concept in CONCEPTS:
        L = detected_layers[concept]
        ax.text(L, ymax * 0.98, f"L{L}", ha="center", va="top",
                fontsize=8, color=COLOURS[concept], fontweight="bold")

    savefig(fig, "belief_delta_s_smoothed")
    print(f"  detected decision layers: { {c: f'L{l}' for c, l in detected_layers.items()} }")


def main():
    print("Belief gap curve:")
    plot_belief_gap()
    print("Cumulative belief curve:")
    plot_cumulative_belief()
    print("Smoothed delta-S curve:")
    plot_delta_s_smoothed()
    print(f"\nDone. Figures in {OUT}/")


if __name__ == "__main__":
    main()
