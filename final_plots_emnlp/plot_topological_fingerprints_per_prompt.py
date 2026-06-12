"""
Paper-style topological fingerprint plots, per-prompt CORRECT vs INCORRECT.

Replicates the structure of CRV Fig 3/4 with our data:
  - One sample = one (concept, layer, prompt) prediction
  - n_samples per concept = 100 prompts x 26 layers = 2600
  - Binary outcome: r["correct"] in {0, 1} from the lean data

We DON'T have per-prompt edge-level metrics locally (graph_density, mean_indegree,
edge weights — those need the full graph JSONs on Vast). What we CAN compute per
prompt from the lean `features: {fid: activation}` dict:
  - Counts:        n_features
  - Activation:    mean_activation, max_activation, std_activation, gini_activation
  - CLT layers:    n_clt_early, n_clt_mid, n_clt_late, mean_clt_layer, frac_clt_late

That's ~10 features per prompt across 10,400 prompt-layer rows. Enough to pick a
top-5 by Cohen's d (Figure A) and to PCA-project to 2D (Figure B).

Outputs:
  final_plots_emnlp/topo_fp_pp_fig_a_distributions.pdf/png
  final_plots_emnlp/topo_fp_pp_fig_b_pca_contours.pdf/png
"""

import json
import math
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde, ttest_ind

warnings.filterwarnings("ignore")

BASE     = Path(__file__).resolve().parent.parent
LEAN_DIR = BASE / "experiments" / "predictability_scale_data"
OUT      = Path(__file__).parent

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

CONCEPTS = ["Toxicity", "Sentiment", "Reasoning", "Truthfulness"]
CONCEPT_COLOURS = {
    "Toxicity":     "#D7263D",
    "Sentiment":    "#1B85B8",
    "Reasoning":    "#2CA02C",
    "Truthfulness": "#9467BD",
}
# Paper-style tier colours: blue = correct, red = incorrect
CORRECT_C   = "#1B85B8"
INCORRECT_C = "#D7263D"
LAYERS      = list(range(0, 26))
BEST_LAYER  = {"Toxicity": 22, "Sentiment": 21, "Reasoning": 15, "Truthfulness": 14}


def savefig(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf + .png")


# ============================================================================
# Feature extraction from lean per-prompt records
# ============================================================================

def invert_cantor(z):
    w = int((math.sqrt(8 * z + 1) - 1) / 2)
    t = (w * w + w) // 2
    y = z - t
    return w - y, y


def gini_list(values):
    arr = sorted(abs(v) for v in values if v == v)
    n = len(arr)
    if n == 0:
        return 0.0
    total = sum(arr)
    if total == 0:
        return 0.0
    weighted = sum((i + 1) * v for i, v in enumerate(arr))
    return (2 * weighted) / (n * total) - (n + 1) / n


FEATURE_NAMES = [
    "n_features",
    "mean_activation",
    "max_activation",
    "std_activation",
    "gini_activation",
    "n_clt_early",
    "n_clt_mid",
    "n_clt_late",
    "mean_clt_layer",
    "frac_clt_late",
]

FEATURE_LABELS = {
    "n_features":      "Feature Count",
    "mean_activation": "Mean Activation",
    "max_activation":  "Maximum Activation",
    "std_activation":  "Activation Spread",
    "gini_activation": "Activation Concentration (Gini)",
    "n_clt_early":     "Early-Stack CLT Nodes",
    "n_clt_mid":       "Mid-Stack CLT Nodes",
    "n_clt_late":      "Late-Stack CLT Nodes",
    "mean_clt_layer":  "Mean CLT Encoder Layer",
    "frac_clt_late":   "Fraction Late-Stack CLT Nodes",
}


def compute_prompt_features(record):
    feats = record.get("features", {})
    vals = [float(v) for v in feats.values()]
    clt_layers = []
    for fid in feats:
        enc_L, _ = invert_cantor(int(fid))
        if 0 <= enc_L <= 25:
            clt_layers.append(enc_L)
    n_clt = max(len(clt_layers), 1)
    n_early = sum(1 for L in clt_layers if 0 <= L <= 8)
    n_mid   = sum(1 for L in clt_layers if 9 <= L <= 17)
    n_late  = sum(1 for L in clt_layers if 18 <= L <= 25)
    return {
        "n_features":      len(vals),
        "mean_activation": float(np.mean(vals)) if vals else 0.0,
        "max_activation":  float(np.max(vals))  if vals else 0.0,
        "std_activation":  float(np.std(vals))  if vals else 0.0,
        "gini_activation": gini_list(vals),
        "n_clt_early":     n_early,
        "n_clt_mid":       n_mid,
        "n_clt_late":      n_late,
        "mean_clt_layer":  float(np.mean(clt_layers)) if clt_layers else 0.0,
        "frac_clt_late":   n_late / n_clt,
    }


def load_concept_pooled(concept):
    """One row per (prompt, layer): 100 prompts x 26 layers = 2600 rows.
    Correctness label is the probe's prediction at that specific layer.
    Mirrors the paper's per-reasoning-step framing.

    Note: depth-confounded — late layers tend to have larger graphs AND
    higher accuracy, so feature counts will correlate with correctness via
    layer position."""
    ckey = concept.lower()
    rows = []
    for L in LAYERS:
        fp = LEAN_DIR / f"{ckey}_L{L}.json"
        if not fp.exists():
            continue
        for r in json.loads(fp.read_text())["records"]:
            feats = compute_prompt_features(r)
            feats["concept"] = ckey
            feats["layer"]   = L
            feats["correct"] = int(r["correct"])
            rows.append(feats)
    return rows


def load_concept_per_prompt(concept):
    """One row per prompt (100 rows): features averaged across all 26 layers,
    correctness label from the best probe layer.

    Removes the layer-position confound; lower statistical power (n_incorrect
    is 9-20 per concept)."""
    ckey = concept.lower()
    L_best = BEST_LAYER[concept]

    by_prompt        = {}
    correct_at_best  = {}

    for L in LAYERS:
        fp = LEAN_DIR / f"{ckey}_L{L}.json"
        if not fp.exists():
            continue
        for r in json.loads(fp.read_text())["records"]:
            p = int(r["prompt_idx"])
            by_prompt.setdefault(p, []).append(compute_prompt_features(r))
            if L == L_best:
                correct_at_best[p] = int(r["correct"])

    rows = []
    for p, feat_list in by_prompt.items():
        if p not in correct_at_best:
            continue
        avg = {fname: float(np.mean([f[fname] for f in feat_list]))
               for fname in FEATURE_NAMES}
        avg["concept"]    = ckey
        avg["prompt_idx"] = p
        avg["correct"]    = correct_at_best[p]
        rows.append(avg)
    return rows


# ============================================================================
# Statistics
# ============================================================================

def cohens_d(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled = math.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))
    return float((a.mean() - b.mean()) / pooled) if pooled > 1e-12 else float("nan")


# ============================================================================
# Figure A — 4 concepts x 5 top features, KDE per correct vs incorrect
# ============================================================================

def fig_a(data_by_concept, top5_by_concept, out_name, title_suffix=""):
    fig, axes = plt.subplots(4, 5, figsize=(15.5, 11))
    for row_idx, concept in enumerate(CONCEPTS):
        rows = data_by_concept[concept]
        correct   = [r for r in rows if r["correct"] == 1]
        incorrect = [r for r in rows if r["correct"] == 0]
        n_c, n_i = len(correct), len(incorrect)

        for col_idx, (feat, d) in enumerate(top5_by_concept[concept]):
            ax = axes[row_idx, col_idx]
            c_vals = np.array([r[feat] for r in correct])
            i_vals = np.array([r[feat] for r in incorrect])
            _, p = ttest_ind(c_vals, i_vals, equal_var=False)

            lo = float(min(c_vals.min(), i_vals.min()))
            hi = float(max(c_vals.max(), i_vals.max()))
            pad = 0.05 * (hi - lo + 1e-9)
            grid = np.linspace(lo - pad, hi + pad, 256)

            for vals, col in [(c_vals, CORRECT_C), (i_vals, INCORRECT_C)]:
                if vals.std() < 1e-9 or len(vals) < 2:
                    ax.axvline(vals.mean(), color=col, lw=1.8, alpha=0.85)
                    continue
                kde = gaussian_kde(vals)
                density = kde(grid)
                ax.plot(grid, density, color=col, lw=1.6)
                ax.fill_between(grid, density, alpha=0.3, color=col)

            p_str = (r"$p<0.001$" if p < 0.001 else
                     r"$p<0.01$"  if p < 0.01  else
                     r"$p<0.05$"  if p < 0.05  else
                     f"$p={p:.3f}$")
            ax.set_title(f"{FEATURE_LABELS[feat]}\n{p_str}, $d={d:+.2f}$",
                         fontsize=13)
            ax.grid(ls="--", lw=0.4, alpha=0.4)
            ax.set_axisbelow(True)
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(
                    f"\\textbf{{{concept}}}\n"
                    f"$n_{{\\mathrm{{correct}}}}={n_c}$, "
                    f"$n_{{\\mathrm{{incorrect}}}}={n_i}$",
                    fontsize=12,
                )

    # Build a single legend at the top
    handles = [plt.Line2D([0], [0], color=CORRECT_C,   lw=3, label="Correct"),
               plt.Line2D([0], [0], color=INCORRECT_C, lw=3, label="Incorrect")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.995), fontsize=13)

    fig.suptitle(
        rf"Topological Fingerprints of Error{title_suffix}: "
        r"Top-5 Features by $|$Cohen's $d|$ per Concept",
        fontsize=15, y=0.965,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    savefig(fig, out_name)


# ============================================================================
# Figure B — Per-concept PCA 2D with correct/incorrect KDE contours
# ============================================================================

def standardize(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return (X - mu) / sd


def pca_2d(X):
    Xs = standardize(X)
    U, S, Vt = np.linalg.svd(Xs, full_matrices=False)
    scores = U[:, :2] * S[:2]
    var_explained = (S ** 2) / (S ** 2).sum()
    return scores, var_explained[:2]


def fig_b(data_by_concept, out_name, title_suffix=""):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))

    for ax, concept in zip(axes, CONCEPTS):
        rows = data_by_concept[concept]
        X = np.array([[r[f] for f in FEATURE_NAMES] for r in rows], dtype=float)
        y = np.array([r["correct"] for r in rows])
        scores, var = pca_2d(X)

        mask_c = y == 1
        mask_i = y == 0

        # KDE contours per class
        for mask, col in [(mask_c, CORRECT_C), (mask_i, INCORRECT_C)]:
            if mask.sum() < 5:
                continue
            pts = scores[mask].T
            if pts[0].std() < 1e-9 or pts[1].std() < 1e-9:
                continue
            kde = gaussian_kde(pts)
            x_lo, x_hi = scores[:, 0].min(), scores[:, 0].max()
            y_lo, y_hi = scores[:, 1].min(), scores[:, 1].max()
            xg = np.linspace(x_lo, x_hi, 80)
            yg = np.linspace(y_lo, y_hi, 80)
            XX, YY = np.meshgrid(xg, yg)
            Z = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
            levels = np.linspace(Z.min() + 1e-9, Z.max(), 6)[1:-1]
            ax.contour(XX, YY, Z, levels=levels, colors=col,
                       linewidths=1.1, alpha=0.85)
            ax.contourf(XX, YY, Z, levels=[levels[1], Z.max()],
                        colors=[col], alpha=0.18)

        ax.scatter(scores[mask_c, 0], scores[mask_c, 1], s=6, color=CORRECT_C,
                   alpha=0.25, edgecolor="none")
        ax.scatter(scores[mask_i, 0], scores[mask_i, 1], s=6, color=INCORRECT_C,
                   alpha=0.35, edgecolor="none")

        ax.set_xlabel(f"PC1 ({var[0] * 100:.1f}\\%)")
        ax.set_ylabel(f"PC2 ({var[1] * 100:.1f}\\%)")
        ax.set_title(concept, fontweight="bold",
                     color=CONCEPT_COLOURS[concept])
        ax.grid(ls="--", lw=0.4, alpha=0.4)
        ax.set_axisbelow(True)

    handles = [plt.Line2D([0], [0], color=CORRECT_C,   lw=3, label="Correct"),
               plt.Line2D([0], [0], color=INCORRECT_C, lw=3, label="Incorrect")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.99), fontsize=13)
    fig.suptitle(
        rf"Distributions of Features after PCA{title_suffix}: Correct vs Incorrect",
        fontsize=15, y=0.94,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    savefig(fig, out_name)


# ============================================================================
# Main
# ============================================================================

def run_mode(loader, mode_name, file_prefix, title_suffix):
    print(f"\n{'='*70}\nMODE: {mode_name}\n{'='*70}")
    data_by_concept = {}
    for c in CONCEPTS:
        rows = loader(c)
        n_correct   = sum(1 for r in rows if r["correct"] == 1)
        n_incorrect = len(rows) - n_correct
        data_by_concept[c] = rows
        print(f"  {c:<14}  n_total={len(rows):>5}  "
              f"correct={n_correct:>5}  incorrect={n_incorrect:>5}  "
              f"acc={n_correct/len(rows):.3f}")

    top5_by_concept = {}
    for c in CONCEPTS:
        rows = data_by_concept[c]
        correct   = [r for r in rows if r["correct"] == 1]
        incorrect = [r for r in rows if r["correct"] == 0]
        ranked = []
        for feat in FEATURE_NAMES:
            c_vals = [r[feat] for r in correct]
            i_vals = [r[feat] for r in incorrect]
            d = cohens_d(c_vals, i_vals)
            _, p = ttest_ind(np.array(c_vals), np.array(i_vals), equal_var=False)
            ranked.append((feat, d, p))
        ranked.sort(key=lambda x: -abs(x[1]) if not math.isnan(x[1]) else 0)
        top5_by_concept[c] = [(f, d) for f, d, _ in ranked[:5]]
        print(f"  {c:<14}  top-5:")
        for feat, d, p in ranked[:5]:
            p_str = "<0.001" if p < 0.001 else f"{p:.4f}"
            print(f"    {feat:<22}  d={d:+.2f}  p={p_str}")

    fig_a(data_by_concept, top5_by_concept,
          out_name=f"{file_prefix}_fig_a_distributions",
          title_suffix=title_suffix)
    fig_b(data_by_concept,
          out_name=f"{file_prefix}_fig_b_pca_contours",
          title_suffix=title_suffix)


def main():
    run_mode(load_concept_pooled, "Pooled (per-(prompt, layer))",
             "topo_fp_pooled", " (Per-(Prompt, Layer) Pooled, $n=2600$)")
    run_mode(load_concept_per_prompt, "Per-prompt aggregate (one row per prompt)",
             "topo_fp_per_prompt", " (Per-Prompt Aggregated, $n=100$)")
    print(f"\nDone. Figures in {OUT}/")


if __name__ == "__main__":
    main()
