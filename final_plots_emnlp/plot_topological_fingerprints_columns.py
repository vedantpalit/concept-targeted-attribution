"""
Paper-style topological fingerprint distributions, one PER concept x feature.

Selects 6 features (2 node + 2 topological + 2 global) and saves each
(concept, feature) KDE as its own standalone, column-oriented plot file in
final_plots_emnlp/topological_fingerprints/.

24 plots total: 4 concepts x 6 features.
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
OUT         = Path(__file__).parent / "topological_fingerprints"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "text.usetex":         True,
    "text.latex.preamble": r"\usepackage{stix2}",
    "font.family":         "serif",
    "font.size":           20,
    "axes.titlesize":      21,
    "axes.labelsize":      20,
    "xtick.labelsize":     18,
    "ytick.labelsize":     18,
    "legend.fontsize":     18,
    "axes.linewidth":      0.8,
})

CONCEPT_COLOURS = {
    "Toxicity":     "#D7263D",
    "Sentiment":    "#1B85B8",
    "Reasoning":    "#2CA02C",
    "Truthfulness": "#9467BD",
}
TIER_COLOURS = {"high": "#1B85B8", "low": "#D7263D"}
CONCEPTS = list(CONCEPT_COLOURS.keys())

# 2 node + 2 topological + 2 "global" — depth-invariant or weakly confounded only.
# The "global" slot uses graph_density and mean_indegree: both are ratios that
# are not mechanically bounded by probe layer L (technically weakly confounded
# since later layers tend to have denser graphs, but they are NOT counts that
# scale linearly with L).
FEATURES = [
    ("gini_influence", "node",   "Influence Concentration (Gini)"),
    ("max_activation", "node",   "Maximum CLT Activation"),
    ("max_edge_weight","topo",   "Maximum Edge Weight"),
    ("max_logit_edge", "topo",   "Maximum Logit Edge"),
    ("graph_density",  "global", "Graph Density"),
    ("mean_indegree",  "global", "Mean Indegree"),
]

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


def tier_split(rows_concept):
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


def plot_one(concept, feature_key, family, feature_label, rows, show_legend=False):
    ckey  = concept.lower()
    crows = [r for r in rows if r["concept"] == ckey]
    high, low, median = tier_split(crows)
    h_vals = np.array([r[feature_key] for r in high])
    l_vals = np.array([r[feature_key] for r in low])

    t, p = ttest_ind(h_vals, l_vals, equal_var=False)
    d = cohens_d(h_vals, l_vals)

    combined = np.concatenate([h_vals, l_vals])
    grid_lo, grid_hi = float(combined.min()), float(combined.max())
    pad = 0.05 * (grid_hi - grid_lo + 1e-9)
    grid = np.linspace(grid_lo - pad, grid_hi + pad, 256)

    fig, ax = plt.subplots(figsize=(6.0, 4.2))

    for vals, key, label in [(h_vals, "high", r"High $\mathrm{val\_acc}$"),
                              (l_vals, "low",  r"Low $\mathrm{val\_acc}$")]:
        if vals.std() < 1e-9 or len(vals) < 2:
            ax.axvline(vals.mean(), color=TIER_COLOURS[key], lw=2.0,
                       alpha=0.9, label=label)
            continue
        kde = gaussian_kde(vals)
        density = kde(grid)
        ax.plot(grid, density, color=TIER_COLOURS[key], lw=2.0)
        ax.fill_between(grid, density, alpha=0.3, color=TIER_COLOURS[key],
                        label=label)

    p_str = r"$p<0.001$" if p < 0.001 else (
        r"$p<0.01$" if p < 0.01 else (
        r"$p<0.05$" if p < 0.05 else f"$p={p:.3f}$"))
    ax.set_xlabel("Feature Value")
    ax.set_ylabel("Density")
    ax.set_title(
        f"{feature_label}\n{p_str}, \\quad $d={d:+.2f}$",
        fontsize=18, fontweight="bold",
    )
    ax.grid(ls="--", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    if show_legend:
        ax.legend(fontsize=16, framealpha=0.85, loc="best")
    else:
        ax.set_ylabel("")
        ax.yaxis.set_ticklabels([])
    fig.tight_layout()

    name = f"{ckey}_{feature_key}"
    fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return name, p, d


def main():
    rows = load_rows()
    print(f"Loaded {len(rows)} rows")
    summary = []
    for concept in CONCEPTS:
        for feat_key, family, feat_label in FEATURES:
            show_legend = (feat_key == "max_activation")
            name, p, d = plot_one(concept, feat_key, family, feat_label, rows,
                                  show_legend=show_legend)
            summary.append((concept, feat_key, family, p, d))
            print(f"  saved {name}.pdf/png    p={p:.4f}  d={d:+.2f}")

    print(f"\nAll {len(summary)} plots written to {OUT}/")
    print("\nSummary (Cohen's d per concept x feature):")
    print(f"{'concept':<14}  {'feature':<22}  {'family':<8}  {'p':>9}  {'d':>7}")
    for concept, feat, family, p, d in summary:
        print(f"{concept:<14}  {feat:<22}  {family:<8}  {p:>9.4f}  {d:>+7.2f}")


if __name__ == "__main__":
    main()
