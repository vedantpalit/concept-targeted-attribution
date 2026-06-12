"""
Plot probe validation accuracy (%) over model layers for all four concepts.
Output: final_plots/probe_accuracy_trajectories.pdf  (and .png at dpi=200)

Uses text.usetex=True with the LaTeX stix2 package so all text is rendered
in genuine STIX Two fonts — identical to what appears in a LaTeX paper.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

# ── Data ─────────────────────────────────────────────────────────────────────
layers = list(range(26))

data = {
    "toxicity":     [0.8578,0.8985,0.8841,0.8848,0.8703,0.8828,0.8735,0.8969,
                     0.8904,0.8830,0.8877,0.8845,0.8854,0.8939,0.8871,0.9010,
                     0.8981,0.8969,0.8935,0.9005,0.8955,0.8931,0.9004,0.9011,
                     0.9139,0.9147],
    "sentiment":    [0.5615,0.5530,0.5495,0.5585,0.5640,0.5765,0.5635,0.5865,
                     0.5885,0.6065,0.5970,0.6330,0.6610,0.6750,0.6920,0.7540,
                     0.7625,0.7325,0.7570,0.7990,0.7865,0.8010,0.8100,0.8170,
                     0.8265,0.8280],
    "reasoning":    [0.7279,0.6930,0.6858,0.6709,0.6848,0.7038,0.7171,0.7166,
                     0.7207,0.7880,0.8080,0.7772,0.7813,0.8034,0.8342,0.8758,
                     0.8563,0.8460,0.8593,0.8665,0.8599,0.8706,0.8686,0.8722,
                     0.8763,0.8691],
    "truthfulness": [0.5846,0.6709,0.6838,0.7675,0.7718,0.7983,0.7932,0.8504,
                     0.8521,0.8410,0.8795,0.8966,0.8915,0.8863,0.8821,0.8735,
                     0.8744,0.8692,0.8658,0.8479,0.8350,0.8248,0.8026,0.8060,
                     0.7863,0.7803],
}

# ── Font setup — rendered through LaTeX with stix2 package ───────────────────
plt.rcParams.update({
    "text.usetex":        True,
    "text.latex.preamble": r"\usepackage{stix2}",
    "font.family":        "serif",
    "font.size":          13,
    "axes.titlesize":     14,
    "axes.labelsize":     13,
    "xtick.labelsize":    12,
    "ytick.labelsize":    12,
    "legend.fontsize":    12,
    "legend.title_fontsize": 12,
    "axes.linewidth":     0.9,
    "xtick.direction":    "out",
    "ytick.direction":    "out",
})

# ── Style per concept ─────────────────────────────────────────────────────────
styles = {
    "toxicity":     dict(color="#D7263D", marker="o",  label="Toxicity",     zorder=4),
    "sentiment":    dict(color="#1B85B8", marker="s",  label="Sentiment",    zorder=3),
    "reasoning":    dict(color="#2CA02C", marker="^",  label="Reasoning",    zorder=3),
    "truthfulness": dict(color="#9467BD", marker="D",  label="Truthfulness", zorder=3),
}

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7.5, 4.6))

for concept, vals in data.items():
    pct = [v * 100 for v in vals]
    s = styles[concept]
    ax.plot(
        layers, pct,
        color=s["color"], marker=s["marker"], label=s["label"],
        linewidth=1.6, markersize=5.5, markeredgewidth=0.7,
        markeredgecolor="white", zorder=s["zorder"],
    )

# ── Axes ──────────────────────────────────────────────────────────────────────
ax.set_xlabel("Model Layer", labelpad=6)
ax.set_ylabel(r"Validation Accuracy (\%)", labelpad=6)
ax.set_title("Linear Probe Accuracy Across Layers", pad=10)

ax.set_xlim(-0.5, 25.5)
ax.set_ylim(50, 96)
ax.set_xticks(range(0, 26, 2))
ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter(r"%g"))

ax.grid(True, which="major", linestyle="--", linewidth=0.55, alpha=0.55, color="grey")
ax.set_axisbelow(True)

ax.legend(
    loc="lower right",
    framealpha=0.92,
    edgecolor="0.75",
    borderpad=0.7,
    handlelength=2.2,
)

fig.tight_layout()

# ── Save ──────────────────────────────────────────────────────────────────────
import pathlib
out = pathlib.Path(__file__).parent
fig.savefig(out / "probe_accuracy_trajectories.pdf", dpi=200, bbox_inches="tight")
fig.savefig(out / "probe_accuracy_trajectories.png", dpi=200, bbox_inches="tight")
print("Saved probe_accuracy_trajectories.pdf + .png")
