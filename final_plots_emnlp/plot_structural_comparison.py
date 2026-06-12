"""
Structural comparison figures: Truthfulness vs. Reasoning across layers.

Outputs (final_plots_emnlp/):
  struct_node_count.pdf/png       — mean node count ± std
  struct_spearman.pdf/png         — Spearman r (node count vs score margin)
  struct_cross_probe_jaccard.pdf  — cross-probe J(L,L-1) mean ± std
  struct_combined.pdf/png         — 1×3 combined panel
"""

import json
import math
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")

BASE     = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "experiments" / "predictability_scale_data"
OUT      = Path(__file__).parent

# ── Style (matches final_plots/plot_all_experiments.py) ───────────────────────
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
    "Reasoning":    "#2CA02C",
    "Truthfulness": "#9467BD",
}
BEST_LAYER = {"Reasoning": 15, "Truthfulness": 14}
LAYERS     = list(range(0, 26))


def savefig(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf + .png")


# ── Data loading ──────────────────────────────────────────────────────────────

def invert_cantor(z):
    w = int((math.sqrt(8 * z + 1) - 1) / 2)
    t = (w * w + w) // 2
    y = z - t
    return w - y, y


def load_concept(concept):
    out = {}
    for L in LAYERS:
        fp = DATA_DIR / f"{concept.lower()}_L{L}.json"
        if fp.exists():
            out[L] = json.loads(fp.read_text())
    return out


def spearman_r(x, y):
    n = len(x)
    if n < 3:
        return float("nan")
    def rank(v):
        sv = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        for ri, oi in enumerate(sv):
            r[oi] = ri + 1
        return r
    rx, ry = rank(x), rank(y)
    mx = sum(rx) / n; my = sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den = (sum((v - mx)**2 for v in rx) * sum((v - my)**2 for v in ry))**0.5
    return num / den if den > 1e-12 else float("nan")


def compute_metrics(by_L):
    """Per-layer: mean/std node count, Spearman r, accuracy, cross-probe J."""
    layers = sorted(by_L.keys())
    nn_mean, nn_std, sp_vals, acc_vals = {}, {}, {}, {}

    for L in layers:
        records   = by_L[L]["records"]
        threshold = float(by_L[L]["threshold"])
        nodes, margins = [], []
        for r in records:
            feats = r.get("features", {})
            if not feats:
                continue
            nodes.append(len(feats))
            margins.append(float(r["score"]) - threshold)
        if not nodes:
            continue
        mu  = sum(nodes) / len(nodes)
        std = (sum((v - mu)**2 for v in nodes) / len(nodes))**0.5
        nn_mean[L] = mu
        nn_std[L]  = std
        sp_vals[L] = spearman_r(nodes, margins)
        acc_vals[L] = float(by_L[L].get("layer_acc", float("nan")))

    # Cross-probe J(L, L-1): per-prompt Jaccard between adjacent probe layers
    j_mean, j_std = {}, {}
    for i in range(1, len(layers)):
        L0, L1 = layers[i - 1], layers[i]
        p0 = {int(r["prompt_idx"]): set(r.get("features", {}).keys())
              for r in by_L[L0]["records"]}
        p1 = {int(r["prompt_idx"]): set(r.get("features", {}).keys())
              for r in by_L[L1]["records"]}
        common = set(p0) & set(p1)
        jvals = []
        for p in common:
            a, b = p0[p], p1[p]
            u = len(a | b)
            jvals.append(len(a & b) / u if u else 1.0)
        if jvals:
            mu  = sum(jvals) / len(jvals)
            std = (sum((v - mu)**2 for v in jvals) / len(jvals))**0.5
            j_mean[L1] = mu
            j_std[L1]  = std

    return dict(nn_mean=nn_mean, nn_std=nn_std,
                sp=sp_vals, acc=acc_vals,
                j_mean=j_mean, j_std=j_std)


# ── Plot helpers ──────────────────────────────────────────────────────────────

def _plot_line_with_band(ax, layers, means, stds, color, label, lw=1.8):
    vals = np.array([means[L] for L in layers])
    errs = np.array([stds[L]  for L in layers])
    ax.plot(layers, vals, color=color, lw=lw, marker="o", ms=3.5,
            markeredgecolor="white", markeredgewidth=0.4, label=label)
    ax.fill_between(layers, vals - errs, vals + errs, color=color, alpha=0.15)


def _vlines(ax, color, best_L):
    ax.axvline(best_L, color=color, lw=1.3, ls="--", alpha=0.75)


def _finish(ax, ylabel, title=None, ylim=None):
    ax.set_xlabel("Layer")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(0, 26, 2))
    ax.grid(ls="--", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if title:
        ax.set_title(title)
    ax.legend(fontsize=9, framealpha=0.85)


# ── Figure 1: Node count ──────────────────────────────────────────────────────

def plot_node_count(data):
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for concept, col in COLOURS.items():
        m    = data[concept]
        Ls   = sorted(m["nn_mean"])
        _plot_line_with_band(ax, Ls, m["nn_mean"], m["nn_std"], col,
                             label=concept)
        _vlines(ax, col, BEST_LAYER[concept])

    # Ratio annotation at best layers
    t14 = data["Truthfulness"]["nn_mean"].get(14, float("nan"))
    r15 = data["Reasoning"]["nn_mean"].get(15, float("nan"))
    ratio = r15 / t14 if t14 > 0 else float("nan")
    ax.annotate(rf"$\times${ratio:.1f}",
                xy=(15, r15), xytext=(17, r15 + 20),
                arrowprops=dict(arrowstyle="-", color="0.4", lw=0.8),
                fontsize=9, color="0.3")

    _finish(ax, "Mean node count", ylim=(0, None))
    ax.set_title(r"Circuit Size Across Layers")
    fig.tight_layout()
    savefig(fig, "struct_node_count")


# ── Figure 2: Spearman r ──────────────────────────────────────────────────────

def plot_spearman(data):
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for concept, col in COLOURS.items():
        m  = data[concept]
        Ls = sorted(m["sp"])
        vals = [m["sp"][L] for L in Ls]
        ax.plot(Ls, vals, color=col, lw=1.8, marker="o", ms=3.5,
                markeredgecolor="white", markeredgewidth=0.4, label=concept)
        _vlines(ax, col, BEST_LAYER[concept])

    ax.axhline(0, color="0.4", lw=0.9, ls=":", alpha=0.8)
    _finish(ax, r"Spearman $r$ (nodes, score margin)")
    ax.set_title(r"Node Count vs.\ Probe Score: Spearman $r$")
    fig.tight_layout()
    savefig(fig, "struct_spearman")


# ── Figure 3: Cross-probe J(L, L-1) ──────────────────────────────────────────

def plot_jaccard(data):
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for concept, col in COLOURS.items():
        m  = data[concept]
        Ls = sorted(m["j_mean"])
        _plot_line_with_band(ax, Ls, m["j_mean"], m["j_std"], col,
                             label=concept)
        _vlines(ax, col, BEST_LAYER[concept])

    _finish(ax, r"Mean $J(L,\, L-1)$", ylim=(0, 0.85))
    ax.set_title(r"Cross-Probe Jaccard $J(L,\, L-1)$")
    fig.tight_layout()
    savefig(fig, "struct_cross_probe_jaccard")


# ── Figure 4: Probe accuracy ──────────────────────────────────────────────────

def plot_accuracy(data):
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for concept, col in COLOURS.items():
        m  = data[concept]
        Ls = sorted(m["acc"])
        vals = [m["acc"][L] for L in Ls]
        ax.plot(Ls, vals, color=col, lw=1.8, marker="o", ms=3.5,
                markeredgecolor="white", markeredgewidth=0.4, label=concept)
        _vlines(ax, col, BEST_LAYER[concept])

    _finish(ax, "Probe accuracy", ylim=(0.5, 0.95))
    ax.set_title(r"Probe Accuracy Across Layers")
    fig.tight_layout()
    savefig(fig, "struct_accuracy")


# ── Figure 5: Combined 1×3 panel ─────────────────────────────────────────────

def plot_combined(data):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))

    # Panel A: node count
    ax = axes[0]
    for concept, col in COLOURS.items():
        m  = data[concept]
        Ls = sorted(m["nn_mean"])
        _plot_line_with_band(ax, Ls, m["nn_mean"], m["nn_std"], col, label=concept)
        _vlines(ax, col, BEST_LAYER[concept])
    ax.set_xlabel("Layer"); ax.set_ylabel("Mean node count")
    ax.set_title(r"\textbf{(a)}\ Circuit Size")
    ax.set_xticks(range(0, 26, 4))
    ax.grid(ls="--", lw=0.4, alpha=0.4); ax.set_axisbelow(True)
    ax.legend(fontsize=9, framealpha=0.85)

    # Panel B: Spearman r
    ax = axes[1]
    for concept, col in COLOURS.items():
        m  = data[concept]
        Ls = sorted(m["sp"])
        vals = [m["sp"][L] for L in Ls]
        ax.plot(Ls, vals, color=col, lw=1.8, marker="o", ms=3.5,
                markeredgecolor="white", markeredgewidth=0.4, label=concept)
        _vlines(ax, col, BEST_LAYER[concept])
    ax.axhline(0, color="0.4", lw=0.9, ls=":", alpha=0.8)
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"Spearman $r$")
    ax.set_title(r"\textbf{(b)}\ Nodes $\leftrightarrow$ Score")
    ax.set_xticks(range(0, 26, 4))
    ax.grid(ls="--", lw=0.4, alpha=0.4); ax.set_axisbelow(True)
    ax.legend(fontsize=9, framealpha=0.85)

    # Panel C: probe accuracy
    ax = axes[2]
    for concept, col in COLOURS.items():
        m  = data[concept]
        Ls = sorted(m["acc"])
        vals = [m["acc"][L] for L in Ls]
        ax.plot(Ls, vals, color=col, lw=1.8, marker="o", ms=3.5,
                markeredgecolor="white", markeredgewidth=0.4, label=concept)
        _vlines(ax, col, BEST_LAYER[concept])
    ax.set_xlabel("Layer"); ax.set_ylabel("Probe accuracy")
    ax.set_title(r"\textbf{(c)}\ Probe Accuracy")
    ax.set_xticks(range(0, 26, 4))
    ax.set_ylim(0.5, 0.95)
    ax.grid(ls="--", lw=0.4, alpha=0.4); ax.set_axisbelow(True)
    ax.legend(fontsize=9, framealpha=0.85)

    fig.suptitle(
        r"Structural Comparison: Truthfulness vs.\ Reasoning"
        r" \quad (dashed = best probe layer)",
        fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "struct_combined")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Loading data...")
    raw   = {c: load_concept(c) for c in COLOURS}
    data  = {c: compute_metrics(raw[c]) for c in COLOURS}
    for c, by_L in raw.items():
        print(f"  {c}: {len(by_L)} layers loaded")

    print("\nGenerating figures...")
    plot_node_count(data)
    plot_spearman(data)
    plot_jaccard(data)
    plot_accuracy(data)
    plot_combined(data)
    print(f"\nAll figures saved to {OUT}/")


if __name__ == "__main__":
    main()
