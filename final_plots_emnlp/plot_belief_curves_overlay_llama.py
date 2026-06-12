"""
Overlaid belief curve for all 4 concepts — Llama-3.2-1B.
Style identical to plot_belief_curves_overlay.py (Gemma).
Titles and labels make no mention of the model.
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
    "Toxicity":     BASE / "experiments/llama_probes/toxicity"     / "belief_curve.json",
    "Sentiment":    BASE / "experiments/llama_probes/sentiment"    / "belief_curve.json",
    "Reasoning":    BASE / "experiments/llama_probes/reasoning"    / "belief_curve.json",
    "Truthfulness": BASE / "experiments/llama_probes/truthfulness" / "belief_curve.json",
}
# Stagger labels: Toxicity=L14 and Sentiment=L15 are adjacent
LABEL_Y = {
    "Truthfulness": 1.08,
    "Reasoning":    1.08,
    "Toxicity":     1.18,
    "Sentiment":    1.08,
}


def load_curve(concept):
    d          = json.loads(JSON_PATHS[concept].read_text())
    layers     = np.array(d["layers"])
    thresholds = np.array([d["thresholds"][str(l)] for l in d["layers"]])
    mt_raw     = np.array(d["mean_true_score"]) + thresholds
    mt         = mt_raw - mt_raw[0]
    dl         = int(d["decision_layer"])
    return layers, mt, dl


fig, ax = plt.subplots(figsize=(7.5, 4.8))

for concept in CONCEPTS:
    layers, mt, dl = load_curve(concept)
    col = COLOURS[concept]
    mk  = MARKERS[concept]

    peak = np.abs(mt).max()
    if peak > 1e-9:
        mt = mt / peak

    ax.axvspan(dl - 1, dl, color=col, alpha=0.15, linewidth=0, zorder=1)
    ax.axvline(dl, color=col, lw=1.0, ls="--", alpha=0.65, zorder=2)
    ax.plot(layers, mt, color=col, lw=2.0, marker=mk, ms=6,
            label=concept, zorder=3)
    ax.text(dl, LABEL_Y[concept], rf"$L_{{{dl}}}$",
            ha="center", va="bottom", fontsize=10,
            color=col, fontweight="bold")

ax.axhline(0, color="0.55", lw=0.75, ls=":", zorder=0)
ax.set_xlabel("Layer", labelpad=6)
ax.set_ylabel("Probe score", labelpad=6)
ax.set_title("Probe Belief Curves Across Layers", pad=10)
ax.set_xticks(range(0, 16, 2))
ax.set_xlim(-0.5, 15.5)
ax.set_ylim(-1.2, 1.32)
ax.grid(True, which="major", ls="--", lw=0.5, alpha=0.5, color="grey")
ax.set_axisbelow(True)
ax.legend(loc="lower left", framealpha=0.92, edgecolor="0.75",
          borderpad=0.7, handlelength=1.8, fontsize=11)
fig.tight_layout()

name = "belief_curves_overlay_llama"
fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"saved {name}.pdf + .png")
