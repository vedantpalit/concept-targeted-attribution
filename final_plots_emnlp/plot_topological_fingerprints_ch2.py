"""
Paper-style "topological fingerprints" plots, adapted to Channel 2 data.

Each (concept, layer) row from probe_predictability_scale_features.csv is one
data sample with 35 averaged graph-structural features. We binarise each
concept's layers into HIGH val_acc (above within-concept median) and LOW
val_acc (below) — analogous to "correct" vs "incorrect" reasoning steps in
the original figure.

Outputs (final_plots_emnlp/):
  ch2_fingerprints_distributions.pdf/png  — 4 concepts x 5 top features, KDE + stats
  ch2_fingerprints_pca.pdf/png            — 4 concepts, PCA 2D coloured by tier

This is the local-only version (uses numpy SVD for PCA, no sklearn needed).
"""

import csv
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde, ttest_ind

warnings.filterwarnings("ignore")

BASE        = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE / "experiments" / "predictability_results"
OUT         = Path(__file__).parent

plt.rcParams.update({
    "text.usetex":         True,
    "text.latex.preamble": r"\usepackage{stix2}",
    "font.family":         "serif",
    "font.size":           14,
    "axes.titlesize":      14,
    "axes.labelsize":      13,
    "xtick.labelsize":     12,
    "ytick.labelsize":     12,
    "legend.fontsize":     12,
    "axes.linewidth":      0.8,
})

COLOURS = {
    "Toxicity":     "#D7263D",
    "Sentiment":    "#1B85B8",
    "Reasoning":    "#2CA02C",
    "Truthfulness": "#9467BD",
}
# Tier colours (paper-style: blue=correct/high, red=incorrect/low)
TIER_COLOURS = {"high": "#1B85B8", "low": "#D7263D"}
CONCEPTS = list(COLOURS.keys())


def savefig(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf + .png")


# ===========================================================================
# Data
# ===========================================================================

NON_FEATURE_COLS = {"concept", "layer", "n_prompts", "val_acc", "val_acc_demeaned"}

def load_rows():
    rows = []
    with open(RESULTS_DIR / "probe_predictability_scale_features.csv") as fh:
        for r in csv.DictReader(fh):
            row = {"concept": r["concept"],
                   "layer":   int(r["layer"]),
                   "val_acc": float(r["val_acc"])}
            for k, v in r.items():
                if k in NON_FEATURE_COLS:
                    continue
                try:
                    row[k] = float(v) if v != "" else 0.0
                except ValueError:
                    row[k] = 0.0
            rows.append(row)
    return rows


def get_feature_names(rows):
    return [k for k in rows[0] if k not in {"concept", "layer", "val_acc"}]


def tier_split(rows_concept):
    """Median-split layers within a concept into high/low val_acc tiers."""
    accs = [r["val_acc"] for r in rows_concept]
    median = float(np.median(accs))
    high = [r for r in rows_concept if r["val_acc"] >  median]
    low  = [r for r in rows_concept if r["val_acc"] <= median]
    return high, low, median


def cohens_d(a, b):
    a, b = np.array(a), np.array(b)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled = np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))
    return float((a.mean() - b.mean()) / pooled) if pooled > 1e-12 else float("nan")


def manual_pca_2d(X):
    """Standardise X (mean=0, std=1 per feature), then SVD -> 2D scores + explained variance."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Xs = (X - mu) / sd
    U, S, Vt = np.linalg.svd(Xs, full_matrices=False)
    scores = U[:, :2] * S[:2]
    var_explained = (S ** 2) / (S ** 2).sum()
    return scores, var_explained[:2]


# ===========================================================================
# Figure A — KDE distributions of top discriminative features
# ===========================================================================

def fig_a_distributions(rows, feature_names):
    fig, axes = plt.subplots(4, 5, figsize=(15, 11))

    for row_idx, concept in enumerate(CONCEPTS):
        ckey = concept.lower()
        crows = [r for r in rows if r["concept"] == ckey]
        high, low, median = tier_split(crows)

        # Rank features by absolute Cohen's d between high and low tiers
        ranked = []
        for f in feature_names:
            h_vals = [r[f] for r in high]
            l_vals = [r[f] for r in low]
            d = cohens_d(h_vals, l_vals)
            ranked.append((f, d))
        ranked = [r for r in ranked if not np.isnan(r[1])]
        ranked.sort(key=lambda x: -abs(x[1]))
        top5 = ranked[:5]

        for col_idx, (feat, d) in enumerate(top5):
            ax = axes[row_idx, col_idx]
            h_vals = np.array([r[feat] for r in high])
            l_vals = np.array([r[feat] for r in low])

            # t-test
            t, p = ttest_ind(h_vals, l_vals, equal_var=False)

            # KDE for each tier
            grid_lo = min(h_vals.min(), l_vals.min())
            grid_hi = max(h_vals.max(), l_vals.max())
            pad = 0.05 * (grid_hi - grid_lo + 1e-9)
            grid = np.linspace(grid_lo - pad, grid_hi + pad, 256)

            for vals, key in [(h_vals, "high"), (l_vals, "low")]:
                if vals.std() < 1e-9 or len(vals) < 2:
                    ax.axvline(vals.mean(), color=TIER_COLOURS[key], lw=1.5, alpha=0.7)
                    continue
                kde = gaussian_kde(vals)
                density = kde(grid)
                ax.plot(grid, density, color=TIER_COLOURS[key], lw=1.6)
                ax.fill_between(grid, density, alpha=0.25, color=TIER_COLOURS[key],
                                label=f"{'High' if key=='high' else 'Low'} val\\_acc")

            feat_label = feat.replace("_", r"\_")
            p_str = f"$p<$0.001" if p < 0.001 else f"$p$={p:.3f}"
            ax.set_title(f"{feat_label}\n{p_str}, $d$={d:+.2f}", fontsize=13)
            ax.grid(ls="--", lw=0.4, alpha=0.4)
            ax.set_axisbelow(True)
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(f"\\textbf{{{concept}}}\n(med val\\_acc={median:.3f})",
                              fontsize=12)
            if row_idx == 0 and col_idx == 0:
                ax.legend(loc="upper right", fontsize=11, framealpha=0.85)

    fig.suptitle(
        r"Channel 2: Topological Fingerprints of Probe Quality "
        r"(top-5 features per concept by $|$Cohen's d$|$, high vs low val\_acc layers)",
        fontsize=14, y=1.00,
    )
    fig.tight_layout()
    savefig(fig, "ch2_fingerprints_distributions")


# ===========================================================================
# Figure B — PCA 2D scatter per concept, coloured by val_acc tier
# ===========================================================================

def fig_b_pca(rows, feature_names):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))

    for ax, concept in zip(axes, CONCEPTS):
        ckey = concept.lower()
        crows = [r for r in rows if r["concept"] == ckey]
        crows_sorted = sorted(crows, key=lambda r: r["layer"])

        X = np.array([[r[f] for f in feature_names] for r in crows_sorted])
        scores, var_exp = manual_pca_2d(X)

        accs    = np.array([r["val_acc"] for r in crows_sorted])
        layers  = np.array([r["layer"]   for r in crows_sorted])
        median  = float(np.median(accs))
        tier    = np.where(accs > median, "high", "low")

        for key, col in TIER_COLOURS.items():
            mask = tier == key
            ax.scatter(scores[mask, 0], scores[mask, 1], s=60, color=col,
                       edgecolor="white", lw=0.5, alpha=0.85,
                       label=f"{'High' if key=='high' else 'Low'} val\\_acc")
            # annotate layer numbers
            for i in np.where(mask)[0]:
                ax.annotate(str(layers[i]), (scores[i, 0], scores[i, 1]),
                            fontsize=7, color="0.2",
                            xytext=(3, 3), textcoords="offset points")

        ax.axhline(0, color="0.5", lw=0.6, ls=":", alpha=0.6)
        ax.axvline(0, color="0.5", lw=0.6, ls=":", alpha=0.6)
        ax.set_xlabel(f"PC1 ({var_exp[0]*100:.1f}\\%)")
        ax.set_ylabel(f"PC2 ({var_exp[1]*100:.1f}\\%)")
        ax.set_title(concept, fontweight="bold", color=COLOURS[concept])
        ax.grid(ls="--", lw=0.4, alpha=0.4)
        ax.set_axisbelow(True)
        ax.legend(fontsize=11, framealpha=0.85, loc="best")

    fig.suptitle(
        r"Channel 2: PCA 2D Projection of Graph-Structural Features "
        r"(per concept; labels = layer index)",
        fontsize=14,
    )
    fig.tight_layout()
    savefig(fig, "ch2_fingerprints_pca")


# ===========================================================================
# Main
# ===========================================================================

def main():
    rows = load_rows()
    feature_names = get_feature_names(rows)
    print(f"Loaded {len(rows)} rows, {len(feature_names)} features")
    fig_a_distributions(rows, feature_names)
    fig_b_pca(rows, feature_names)
    print(f"\nDone. Figures in {OUT}/")


if __name__ == "__main__":
    main()
