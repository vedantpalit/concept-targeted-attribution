"""
Feature-Node Predictability — Follow-up Analyses
=================================================
A1. Ridge back-projection: which CLT features predict high probe accuracy?
    Fit binary|SVD-100|Ridge on all 380 samples, project coef_ back through
    SVD components to get a per-CLT-feature importance score.

A2. Feature stability across prompts vs probe accuracy.
    For each (concept, layer) group, compute mean pairwise Jaccard of CLT
    feature sets across prompts. Correlate with probe accuracy (Spearman ρ).

A4. UMAP of SVD-100 embeddings.
    Reduce the 380×100 SVD matrix to 2-D with UMAP. Scatter plot coloured
    by concept and sized/shaded by probe accuracy.

Outputs
-------
  experiments/predictability_results/feature_analysis.json  — A1 + A2 data
  final_plots/feature_analysis_ridge_importance.pdf/.png     — A1 plot
  final_plots/feature_analysis_stability.pdf/.png            — A2 plot
  final_plots/feature_analysis_umap.pdf/.png                 — A4 plot
"""

import json
import sys
import warnings
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import umap

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent))
from run_feature_node_predictability import collect_samples, build_sparse

BASE    = Path(__file__).resolve().parent.parent
OUT     = BASE / "final_plots"
RESULTS = BASE / "experiments/predictability_results"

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
    "toxicity":     "#D7263D",
    "sentiment":    "#1B85B8",
    "reasoning":    "#2CA02C",
    "truthfulness": "#9467BD",
}

def savefig(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}.pdf + .png")


# ─────────────────────────────────────────────────────────────────────────────
# A1 — Ridge back-projection
# ─────────────────────────────────────────────────────────────────────────────

def analysis_ridge_backprojection(X_bin, Y, vocab):
    """Fit binary|SVD-100|Ridge on all data; project coef back to feature space."""
    print("A1: Ridge back-projection ...")
    svd = TruncatedSVD(n_components=100, random_state=42)
    X_r = svd.fit_transform(X_bin)
    sc  = StandardScaler()
    X_s = sc.fit_transform(X_r)
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_s, Y)

    # coef_ is (100,) in scaled SVD space; unscale then project back
    coef_svd = ridge.coef_ / sc.scale_          # (100,)
    coef_fid = coef_svd @ svd.components_        # (45040,)

    # top-30 by absolute value
    top_idx = np.argsort(np.abs(coef_fid))[-30:][::-1]
    top_fids   = [vocab[i] for i in top_idx]
    top_coefs  = [float(coef_fid[i]) for i in top_idx]

    print(f"  Explained variance (SVD-100): {svd.explained_variance_ratio_.sum():.3f}")
    print(f"  Top feature: fid={top_fids[0]}, coef={top_coefs[0]:+.4f}")

    return {
        "explained_variance_svd100": float(svd.explained_variance_ratio_.sum()),
        "top_features": [
            {"fid": int(f), "coef": c} for f, c in zip(top_fids, top_coefs)
        ],
    }, coef_fid, svd, sc, ridge


def plot_ridge_importance(a1):
    top = a1["top_features"][:20]
    fids  = [str(t["fid"]) for t in top]
    coefs = [t["coef"] for t in top]
    colors = ["#D7263D" if c > 0 else "#1B85B8" for c in coefs]

    fig, ax = plt.subplots(figsize=(7, 6))
    y = np.arange(len(fids))
    ax.barh(y[::-1], coefs, color=colors, alpha=0.85, edgecolor="white")
    ax.set_yticks(y[::-1])
    ax.set_yticklabels(fids, fontsize=9)
    ax.axvline(0, color="0.4", lw=0.8)
    ax.set_xlabel(r"Back-projected Ridge coefficient")
    ax.set_title(r"Top-20 CLT Features by Ridge Importance"
                 "\n" r"(binary $|$ SVD-100, fit on all 380 samples)")
    ax.set_ylabel("CLT feature ID")
    ax.grid(axis="x", ls="--", lw=0.5, alpha=0.5)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#D7263D", label="Positive (high acc.)"),
        Patch(facecolor="#1B85B8", label="Negative (low acc.)"),
    ]
    ax.legend(handles=legend_elements, fontsize=9)
    fig.tight_layout()
    savefig(fig, "feature_analysis_ridge_importance")


# ─────────────────────────────────────────────────────────────────────────────
# A2 — Feature stability across prompts
# ─────────────────────────────────────────────────────────────────────────────

def jaccard(set_a, set_b):
    if not set_a and not set_b:
        return 1.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union > 0 else 0.0


def analysis_stability(samples):
    print("A2: Feature stability across prompts ...")
    # Group by (concept, layer)
    groups = defaultdict(list)
    for s in samples:
        groups[(s["concept"], s["layer"])].append(s)

    stability_records = []
    for (concept, layer), group in sorted(groups.items()):
        if len(group) < 2:
            continue
        feature_sets = [set(s["binary"].keys()) for s in group]
        pairs = list(combinations(range(len(feature_sets)), 2))
        mean_j = np.mean([jaccard(feature_sets[a], feature_sets[b]) for a, b in pairs])
        stability_records.append({
            "concept":   concept,
            "layer":     layer,
            "val_acc":   group[0]["val_acc"],
            "n_prompts": len(group),
            "mean_jaccard": float(mean_j),
        })

    jacc  = np.array([r["mean_jaccard"] for r in stability_records])
    accs  = np.array([r["val_acc"]      for r in stability_records])
    rho, pval = spearmanr(jacc, accs)
    print(f"  Stability vs accuracy: ρ={rho:+.3f}, p={pval:.4f}")

    per_concept = {}
    for concept in COLOURS:
        mask = [r["concept"] == concept for r in stability_records]
        vals = jacc[[i for i, m in enumerate(mask) if m]]
        per_concept[concept] = float(np.mean(vals)) if len(vals) else float("nan")
        print(f"  {concept:12s}: mean Jaccard={per_concept[concept]:.3f}")

    return {
        "spearman_rho":  float(rho),
        "spearman_pval": float(pval),
        "per_concept_mean_jaccard": per_concept,
        "records": stability_records,
    }


def plot_stability(a2):
    records = a2["records"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # ── Left: scatter stability vs accuracy ──────────────────────────────────
    ax = axes[0]
    for concept, color in COLOURS.items():
        rs = [r for r in records if r["concept"] == concept]
        ax.scatter([r["mean_jaccard"] for r in rs],
                   [r["val_acc"]      for r in rs],
                   color=color, label=concept.capitalize(),
                   s=50, alpha=0.75, edgecolors="white", linewidths=0.4)
    rho = a2["spearman_rho"]
    pval = a2["spearman_pval"]
    ax.set_xlabel(r"Mean pairwise Jaccard (prompt stability)")
    ax.set_ylabel(r"Probe val\_acc")
    ax.set_title(r"Circuit Stability vs Probe Accuracy"
                 f"\n" r"Spearman $\rho$=" + f"{rho:+.3f}, p={pval:.3f}")
    ax.legend(fontsize=9)
    ax.grid(ls="--", lw=0.5, alpha=0.4)
    ax.set_axisbelow(True)

    # ── Right: mean stability per concept (bar) ───────────────────────────────
    ax = axes[1]
    concepts = list(COLOURS.keys())
    vals = [a2["per_concept_mean_jaccard"][c] for c in concepts]
    colors = [COLOURS[c] for c in concepts]
    bars = ax.bar(range(len(concepts)), vals, color=colors, alpha=0.85,
                  edgecolor="white")
    ax.set_xticks(range(len(concepts)))
    ax.set_xticklabels([c.capitalize() for c in concepts])
    ax.set_ylabel(r"Mean pairwise Jaccard")
    ax.set_title(r"Mean Prompt-Level Feature Stability per Concept")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", ls="--", lw=0.5, alpha=0.5)
    ax.set_axisbelow(True)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                f"{v:.3f}", ha="center", va="bottom", fontsize=10)

    fig.tight_layout()
    savefig(fig, "feature_analysis_stability")


# ─────────────────────────────────────────────────────────────────────────────
# A4 — UMAP of SVD-100 embeddings
# ─────────────────────────────────────────────────────────────────────────────

def analysis_umap(X_bin, samples):
    print("A4: UMAP of SVD-100 embeddings ...")
    svd = TruncatedSVD(n_components=100, random_state=42)
    X_r = svd.fit_transform(X_bin)
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                        metric="euclidean", random_state=42)
    X_2d = reducer.fit_transform(X_r)
    print("  UMAP done.")
    return X_2d


def plot_umap(X_2d, samples):
    concepts   = [s["concept"] for s in samples]
    val_accs   = np.array([s["val_acc"] for s in samples])
    layers     = np.array([s["layer"]   for s in samples])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ── Left: coloured by concept ─────────────────────────────────────────────
    ax = axes[0]
    for concept, color in COLOURS.items():
        mask = np.array([c == concept for c in concepts])
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   color=color, label=concept.capitalize(),
                   s=30, alpha=0.8, edgecolors="white", linewidths=0.3)
    ax.set_title(r"UMAP of SVD-100 Embeddings (by concept)")
    ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
    ax.legend(fontsize=9, markerscale=1.4)
    ax.grid(ls="--", lw=0.4, alpha=0.3); ax.set_axisbelow(True)

    # ── Right: coloured by probe accuracy ─────────────────────────────────────
    ax = axes[1]
    sc = ax.scatter(X_2d[:, 0], X_2d[:, 1],
                    c=val_accs, cmap="plasma",
                    s=30, alpha=0.85, edgecolors="white", linewidths=0.3)
    fig.colorbar(sc, ax=ax, label=r"Probe val\_acc", fraction=0.046, pad=0.04)
    ax.set_title(r"UMAP of SVD-100 Embeddings (by probe accuracy)")
    ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
    ax.grid(ls="--", lw=0.4, alpha=0.3); ax.set_axisbelow(True)

    fig.tight_layout()
    savefig(fig, "feature_analysis_umap")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Loading data ===")
    samples, all_fids = collect_samples()
    vocab   = sorted(all_fids)
    fid2col = {fid: col for col, fid in enumerate(vocab)}
    X_bin   = build_sparse(samples, fid2col, "binary")
    Y       = np.array([s["val_acc"] for s in samples])
    print(f"  {len(samples)} samples, {len(vocab):,} features\n")

    print("=== A1: Ridge back-projection ===")
    a1, coef_fid, svd, sc, ridge = analysis_ridge_backprojection(X_bin, Y, vocab)
    plot_ridge_importance(a1)

    print("\n=== A2: Feature stability ===")
    a2 = analysis_stability(samples)
    plot_stability(a2)

    print("\n=== A4: UMAP ===")
    X_2d = analysis_umap(X_bin, samples)
    plot_umap(X_2d, samples)

    out_path = RESULTS / "feature_analysis.json"
    out_path.write_text(json.dumps({"A1": a1, "A2": a2}, indent=2))
    print(f"\nSaved results → {out_path}")
    print("Done.")
