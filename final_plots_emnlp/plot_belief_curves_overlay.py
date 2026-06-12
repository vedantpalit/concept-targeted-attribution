"""
Overlaid belief curve for all 4 concepts — style matched to probe_accuracy_trajectories.

Data: belief_curve.json per concept (produced by belief_transition.py).
  - Recover raw per-layer mean score: raw[L] = mean_true_score[L] + threshold[L]
  - Center on L0 so all curves start at 0
  - Normalise each by max(|mt|) so all lie in [-1, 1]

Decision layer = argmax of single-step rise (stored in json as "decision_layer").
The steepest-step region [dl-1, dl] is shaded per concept.

Output: final_plots_emnlp/belief_curves_overlay.pdf / .png
"""

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
OUT  = Path(__file__).parent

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
    "xtick.direction":     "out",
    "ytick.direction":     "out",
})

CONCEPTS = ["Toxicity", "Sentiment", "Reasoning", "Truthfulness"]
COLOURS  = {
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
JSON_PATHS = {
    "Toxicity":     BASE / "vis_graph_tox"      / "belief_curve.json",
    "Sentiment":    BASE / "vis_graph_sentiment" / "belief_curve.json",
    "Reasoning":    BASE / "vis_graph_mem"       / "belief_curve.json",
    "Truthfulness": BASE / "vis_graph_truth"     / "belief_curve.json",
}
# Stagger top labels so adjacent decision layers don't collide
LABEL_Y = {
    "Truthfulness": 1.08,
    "Reasoning":    1.18,
    "Sentiment":    1.08,
    "Toxicity":     1.18,
}


def load_curve(concept):
    d          = json.loads(JSON_PATHS[concept].read_text())
    layers     = np.array(d["layers"])
    thresholds = np.array([d["thresholds"][str(l)] for l in d["layers"]])
    mt_raw     = np.array(d["mean_true_score"]) + thresholds   # recover raw scores
    mt         = mt_raw - mt_raw[0]                            # center on L0
    dl         = int(d["decision_layer"])
    return layers, mt, dl


fig, ax = plt.subplots(figsize=(7.5, 4.8))

for concept in CONCEPTS:
    layers, mt, dl = load_curve(concept)
    col = COLOURS[concept]
    mk  = MARKERS[concept]

    # Normalise to [-1, 1]
    peak = np.abs(mt).max()
    if peak > 1e-9:
        mt = mt / peak

    # Steepest-step highlight: shade [dl-1, dl]
    ax.axvspan(dl - 1, dl, color=col, alpha=0.15, linewidth=0, zorder=1)
    # Vertical dashed line at decision layer
    ax.axvline(dl, color=col, lw=1.0, ls="--", alpha=0.65, zorder=2)

    # Curve + markers
    ax.plot(layers, mt, color=col, lw=2.0, marker=mk, ms=6,
            label=concept, zorder=3)

    # Staggered layer label above the band
    ax.text(dl, LABEL_Y[concept], rf"$L_{{{dl}}}$",
            ha="center", va="bottom", fontsize=10,
            color=col, fontweight="bold")

ax.axhline(0, color="0.55", lw=0.75, ls=":", zorder=0)
ax.set_xlabel("Layer", labelpad=6)
ax.set_ylabel("Probe score", labelpad=6)
ax.set_title("Probe Belief Curves Across Layers", pad=10)
ax.set_xticks(range(0, 26, 2))
ax.set_xlim(-0.5, 25.5)
ax.set_ylim(-1.2, 1.32)
ax.grid(True, which="major", ls="--", lw=0.5, alpha=0.5, color="grey")
ax.set_axisbelow(True)
ax.legend(loc="upper left", framealpha=0.92, edgecolor="0.75",
          borderpad=0.7, handlelength=1.8, fontsize=11)
fig.tight_layout()

name = "belief_curves_overlay"
fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"saved {name}.pdf + .png")
