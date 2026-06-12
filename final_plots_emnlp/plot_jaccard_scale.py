"""
Circuit stability Jaccard J(L, L-1) averaged across 100 prompts.

Same metric as probe_layer_jaccard figures but with mean ± std bands
derived from the 100-prompt scale data instead of a single representative
prompt.

Outputs (final_plots_emnlp/):
  jaccard_scale_combined.pdf/png   — 2×2 panel, all four concepts
  jaccard_scale_{concept}.pdf/png  — individual per-concept figures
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
DATA_DIR = BASE / "experiments" / "predictability_scale_data"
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
    "Toxicity":     "#D7263D",
    "Sentiment":    "#1B85B8",
    "Reasoning":    "#2CA02C",
    "Truthfulness": "#9467BD",
}
BEST_LAYER = {
    "Toxicity": 22, "Sentiment": 21, "Reasoning": 15, "Truthfulness": 14,
}
LAYERS = list(range(0, 26))


def savefig(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf + .png")


def load_concept(concept):
    out = {}
    for L in LAYERS:
        fp = DATA_DIR / f"{concept.lower()}_L{L}.json"
        if fp.exists():
            out[L] = json.loads(fp.read_text())
    return out


def jaccard_curve(by_L):
    """Per-prompt J(L, L-1) averaged across prompts → {L: (mean, std)}."""
    layers = sorted(by_L.keys())
    curve  = {}
    for i in range(1, len(layers)):
        L0, L1 = layers[i - 1], layers[i]
        p0 = {int(r["prompt_idx"]): set(r.get("features", {}).keys())
              for r in by_L[L0]["records"]}
        p1 = {int(r["prompt_idx"]): set(r.get("features", {}).keys())
              for r in by_L[L1]["records"]}
        jvals = []
        for p in set(p0) & set(p1):
            a, b = p0[p], p1[p]
            u = len(a | b)
            jvals.append(len(a & b) / u if u else 1.0)
        if jvals:
            mu  = sum(jvals) / len(jvals)
            std = (sum((v - mu) ** 2 for v in jvals) / len(jvals)) ** 0.5
            curve[L1] = (mu, std)
    return curve


# ── Individual per-concept figure ────────────────────────────────────────────

def plot_single(concept, curve, col, best_L):
    Ls   = sorted(curve)
    mus  = np.array([curve[L][0] for L in Ls])
    stds = np.array([curve[L][1] for L in Ls])

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(Ls, mus, color=col, lw=2.0, marker="o", ms=4.0,
            markeredgecolor="white", markeredgewidth=0.5, label=r"Mean $J$")
    ax.fill_between(Ls, mus - stds, mus + stds, color=col, alpha=0.18,
                    label=r"$\pm$1 std (100 prompts)")
    ax.axvline(best_L, color=col, lw=1.5, ls="--", alpha=0.85,
               label=f"$L_{{{best_L}}}$ (best layer)")
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"Jaccard$(L,\, L-1)$")
    ax.set_title(f"{concept} --- Circuit Stability $J(L,\\, L-1)$",
                 color=col, fontweight="bold")
    ax.set_ylim(0, 0.85)
    ax.set_xticks(range(0, 26, 2))
    ax.legend(fontsize=9, framealpha=0.85)
    ax.grid(ls="--", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    savefig(fig, f"jaccard_scale_{concept.lower()}")


def plot_probe_layer_jaccard(concept, curve, col):
    Ls   = sorted(curve)
    mus  = np.array([curve[L][0] for L in Ls])
    stds = np.array([curve[L][1] for L in Ls])

    with plt.rc_context({
        "font.size":       18,
        "axes.titlesize":  18,
        "axes.labelsize":  17,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
    }):
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.plot(Ls, mus, color=col, lw=2.0, marker="o", ms=4.0,
                markeredgecolor="white", markeredgewidth=0.5)
        ax.fill_between(Ls, mus - stds, mus + stds, color=col, alpha=0.18)
        ax.set_xlabel("Layer")
        ax.set_ylabel(r"Jaccard$(L,\, L-1)$")
        ax.set_title(f"{concept} --- Circuit Stability $J(L,\\, L-1)$",
                     fontweight="bold")
        ax.set_ylim(0, 0.85)
        ax.set_xticks(range(0, 26, 2))
        ax.grid(ls="--", lw=0.4, alpha=0.4)
        ax.set_axisbelow(True)
        fig.tight_layout()
        savefig(fig, f"probe_layer_jaccard_{concept.lower()}")


# ── Combined 2×2 panel ───────────────────────────────────────────────────────

def plot_combined(all_curves):
    concepts = list(COLOURS.keys())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    axes = axes.ravel()

    for idx, concept in enumerate(concepts):
        ax     = axes[idx]
        col    = COLOURS[concept]
        best_L = BEST_LAYER[concept]
        curve  = all_curves[concept]
        Ls     = sorted(curve)
        mus    = np.array([curve[L][0] for L in Ls])
        stds   = np.array([curve[L][1] for L in Ls])

        ax.plot(Ls, mus, color=col, lw=1.8, marker="o", ms=3.5,
                markeredgecolor="white", markeredgewidth=0.4,
                label=r"Mean $J$")
        ax.fill_between(Ls, mus - stds, mus + stds, color=col, alpha=0.18,
                        label=r"$\pm$1 std")
        ax.axvline(best_L, color=col, lw=1.3, ls="--", alpha=0.85,
                   label=f"$L_{{{best_L}}}$")
        ax.set_title(concept, color=col, fontweight="bold")
        ax.set_ylabel(r"Jaccard$(L,\, L-1)$")
        ax.set_ylim(0, 0.85)
        ax.set_xticks(range(0, 26, 4))
        ax.legend(fontsize=8, framealpha=0.85)
        ax.grid(ls="--", lw=0.4, alpha=0.4)
        ax.set_axisbelow(True)

    for ax in axes[2:]:
        ax.set_xlabel("Layer")

    fig.suptitle(
        r"Circuit Stability $J(L,\, L-1)$ --- Mean $\pm$ Std across 100 Prompts",
        fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "jaccard_scale_combined")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Loading data...")
    all_curves = {}
    for concept in COLOURS:
        by_L = load_concept(concept)
        print(f"  {concept}: {len(by_L)} layers")
        all_curves[concept] = jaccard_curve(by_L)

    print("\nGenerating figures...")
    for concept, col in COLOURS.items():
        plot_single(concept, all_curves[concept], col, BEST_LAYER[concept])
        plot_probe_layer_jaccard(concept, all_curves[concept], col)
    plot_combined(all_curves)
    print(f"\nAll figures saved to {OUT}/")


if __name__ == "__main__":
    main()
