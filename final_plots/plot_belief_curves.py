"""
Four separate belief curve plots — one per concept.

Style:
  - True-class and False-class lines shown separately, both centered on L0
    so both start at zero and the divergence is immediately visible.
  - ±1 std shaded band on each line.
  - Decision layer: light-green shaded column + dashed vertical line.
  - Δ annotation (gap between true and false at the decision layer).
  - Zero-reference dotted line.

Colours for true-class line match the accuracy-trajectory plot.
False-class line uses a neutral dark-grey.

Output: final_plots/belief_curve_{concept}.pdf + .png  (dpi=200)
"""

import json
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from pathlib import Path

# ── Data ─────────────────────────────────────────────────────────────────────
base = Path(__file__).resolve().parent.parent
concepts = {
    "Toxicity":     base / "vis_graph_tox/belief_curve.json",
    "Sentiment":    base / "vis_graph_sentiment/belief_curve.json",
    "Reasoning":    base / "vis_graph_mem/belief_curve.json",
    "Truthfulness": base / "vis_graph_truth/belief_curve.json",
}

# Colours matching the accuracy-trajectory plot (true-class line)
colours = {
    "Toxicity":     "#D7263D",
    "Sentiment":    "#1B85B8",
    "Reasoning":    "#2CA02C",
    "Truthfulness": "#9467BD",
}

FALSE_COL  = "#555555"   # neutral grey for false-class line
DL_COL     = "#2ca02c"   # green for decision-layer marker (matches reference)
DL_BAND    = "#d4edda"   # light green fill

# ── LaTeX / STIX Two font setup ───────────────────────────────────────────────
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

out_dir = Path(__file__).parent

# ── Plot each concept ─────────────────────────────────────────────────────────
for concept, json_path in concepts.items():
    d = json.loads(json_path.read_text())

    layers_list = d["layers"]
    layers  = np.array(layers_list)
    dl      = d["decision_layer"]   # argmax of single-step raw probe-score rise

    # Recover raw true-class scores: raw[L] = centered[L] + threshold[L]
    thresholds = np.array([d["thresholds"][str(l)] for l in layers_list])
    mt_raw = np.array(d["mean_true_score"]) + thresholds

    per_t  = d["per_prompt_true"]
    std_raw = np.array([
        statistics.stdev([s + thresholds[i] for s in per_t[str(l)]])
        for i, l in enumerate(layers_list)
    ])

    # Center on L0 so the curve starts at zero
    mt  = mt_raw - mt_raw[0]
    std = std_raw   # std is shift-invariant

    col = colours[concept]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))

    # Decision-layer shaded band
    ax.axvspan(dl - 0.45, dl + 0.45, color=DL_BAND, alpha=0.85, zorder=0)
    ax.axvline(dl, color=DL_COL, linewidth=1.8, linestyle="--", zorder=2)

    # ±1 std band
    ax.fill_between(layers, mt - std, mt + std,
                    color=col, alpha=0.18, linewidth=0, zorder=1)

    # Mean line
    ax.plot(layers, mt, color=col, linewidth=2.0, zorder=3,
            label=rf"True statements ($n=50$)")

    # Zero reference
    ax.axhline(0, color="0.55", linewidth=0.75, linestyle=":", zorder=1)

    # Dot + layer label at decision layer
    ax.scatter([dl], [mt[dl]], color=DL_COL, s=55, zorder=6)
    ax.text(dl + 0.6, mt[dl], rf"$L_{{{dl}}}$",
            color=DL_COL, fontsize=10, va="center", zorder=5)

    # Legend entry for decision layer band
    from matplotlib.patches import Patch
    dl_patch = Patch(facecolor=DL_BAND, edgecolor=DL_COL,
                     label=rf"Encoding layer ($L_{{{dl}}}$)")

    ax.set_xlabel("Layer", labelpad=6)
    ax.set_ylabel("Probe score (centered)", labelpad=6)
    ax.set_title(rf"{concept} Probe Belief Curve", pad=10)

    ax.set_xlim(-0.5, 25.5)
    ax.set_xticks(range(0, 26, 2))
    ax.grid(True, which="major", linestyle="--", linewidth=0.5,
            alpha=0.5, color="grey")
    ax.set_axisbelow(True)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [dl_patch], labels + [dl_patch.get_label()],
              loc="upper left", framealpha=0.92, edgecolor="0.75",
              borderpad=0.7, handlelength=1.8, fontsize=10)

    fig.tight_layout()

    slug = concept.lower()
    fig.savefig(out_dir / f"belief_curve_{slug}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(out_dir / f"belief_curve_{slug}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved belief_curve_{slug}.pdf + .png")
