"""
Single-prompt consecutive-layer Jaccard J(L, L-1) per concept.

Reads from vis_graph_* graph_files directories (one representative prompt).
Outputs probe_layer_jaccard_{concept}.pdf/png with larger fonts,
no legend, no belief-layer marker, plain title.
"""

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
OUT  = Path(__file__).parent

plt.rcParams.update({
    "text.usetex":         True,
    "text.latex.preamble": r"\usepackage{stix2}",
    "font.family":         "serif",
    "font.size":           18,
    "axes.titlesize":      18,
    "axes.labelsize":      17,
    "xtick.labelsize":     15,
    "ytick.labelsize":     15,
    "axes.linewidth":      0.8,
})

COLOURS = {
    "Toxicity":     "#D7263D",
    "Sentiment":    "#1B85B8",
    "Reasoning":    "#2CA02C",
    "Truthfulness": "#9467BD",
}

VIS_DIRS = {
    "Toxicity":     (BASE / "vis_graph_tox",      "toxic"),
    "Sentiment":    (BASE / "vis_graph_sentiment", "positive"),
    "Reasoning":    (BASE / "vis_graph_mem",       "reasoning"),
    "Truthfulness": (BASE / "vis_graph_truth",     "true"),
}

CNAME = {
    "vis_graph_tox":       "toxicity",
    "vis_graph_sentiment": "sentiment",
    "vis_graph_mem":       "reasoning",
    "vis_graph_truth":     "truthfulness",
}

LAYERS = list(range(0, 26))


def load_feat(vis_dir, pos_label, layer):
    c = CNAME[vis_dir.name]
    f = vis_dir / "graph_files" / f"{c}_probe_L{layer}_{pos_label}.json"
    if not f.exists():
        return None
    nodes = json.loads(f.read_text())["nodes"]
    return {(str(n["layer"]), int(n["feature"])) for n in nodes}


def jaccard(a, b):
    u = a | b
    return len(a & b) / len(u) if u else 1.0


def savefig(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf + .png")


def main():
    for concept, (vis_dir, pos_label) in VIS_DIRS.items():
        col = COLOURS[concept]

        jac_layers, jac_vals = [], []
        prev_fs = None
        for l in LAYERS:
            fs = load_feat(vis_dir, pos_label, l)
            if fs is not None and prev_fs is not None:
                jac_layers.append(l)
                jac_vals.append(jaccard(fs, prev_fs))
            if fs is not None:
                prev_fs = fs

        if not jac_layers:
            print(f"  {concept}: no data found, skipping")
            continue

        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.plot(jac_layers, jac_vals, color=col, lw=2.0, marker="o", ms=4.0,
                markeredgecolor="white", markeredgewidth=0.5)
        ax.set_xlabel("Layer")
        ax.set_ylabel(r"Jaccard$(L,\, L-1)$")
        ax.set_title(f"{concept} --- Circuit Stability $J(L,\\, L-1)$",
                     fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(range(0, 26, 2))
        ax.grid(ls="--", lw=0.4, alpha=0.4)
        ax.set_axisbelow(True)
        fig.tight_layout()
        savefig(fig, f"probe_layer_jaccard_{concept.lower()}")
        print(f"  {concept}: {len(jac_layers)} layers, J range [{min(jac_vals):.3f}, {max(jac_vals):.3f}]")


if __name__ == "__main__":
    main()
