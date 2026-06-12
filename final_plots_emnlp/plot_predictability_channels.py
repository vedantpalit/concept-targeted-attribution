"""
Plots for both probe predictability channels.

Channel 1: within-layer per-prompt regression (Ridge on top-100 CLT features)
Channel 2: cross-layer per-probe regression (35 averaged graph statistics)

Outputs (final_plots_emnlp/):
  predict_ch1_spearman_layers.pdf/png   — Plot 1A (Spearman x layer, 4 concepts)
  predict_ch1_top_coefs.pdf/png         — Plot 1B (top Ridge coefs at best layer)
  predict_ch1_scatter.pdf/png           — Plot 1C (predicted vs actual margin)
  predict_ch2_model_comparison.pdf/png  — Plot 2A (baseline vs Ridge vs GB R²/rho)
  predict_ch2_pred_scatter.pdf/png      — Plot 2B (predicted vs actual val_acc, 104 pts)
  predict_ch2_importance.pdf/png        — Plot 2C (GB feature importance, top 15)
  predict_ch2_nclt_mid.pdf/png          — Plot 2D (n_clt_mid vs val_acc scatter)
"""

import csv
import json
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")

BASE        = Path(__file__).resolve().parent.parent
LEAN_DIR    = BASE / "experiments" / "predictability_scale_data"
RESULTS_DIR = BASE / "experiments" / "predictability_results"
OUT         = Path(__file__).parent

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
    "Toxicity":     "#D7263D",
    "Sentiment":    "#1B85B8",
    "Reasoning":    "#2CA02C",
    "Truthfulness": "#9467BD",
}
CONCEPTS = list(COLOURS.keys())
BEST_LAYER = {"Toxicity": 22, "Sentiment": 21, "Reasoning": 15, "Truthfulness": 14}
LAYERS = list(range(0, 26))


def savefig(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf + .png")


# ===========================================================================
# Manual Ridge + 5-fold CV (no sklearn dependency)
# ===========================================================================

def ridge_kfold_predict(X, y, k=5, alpha=10.0, seed=0):
    """Out-of-fold Ridge predictions via 5-fold CV, with standardisation."""
    n = len(X)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    y_pred = np.zeros(n, dtype=float)

    for fold in folds:
        train = np.setdiff1d(perm, fold)
        # Standardise X using train stats
        mu_x = X[train].mean(axis=0)
        sd_x = X[train].std(axis=0)
        sd_x = np.where(sd_x < 1e-9, 1.0, sd_x)
        X_tr = (X[train] - mu_x) / sd_x
        X_te = (X[fold]  - mu_x) / sd_x
        # Centre y
        mu_y = y[train].mean()
        y_tr = y[train] - mu_y
        # Closed-form ridge
        p = X_tr.shape[1]
        w  = np.linalg.solve(X_tr.T @ X_tr + alpha * np.eye(p), X_tr.T @ y_tr)
        y_pred[fold] = X_te @ w + mu_y
    return y_pred


def r2_score(y_true, y_pred):
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def spearman(y_true, y_pred):
    """Manual Spearman rho via ranks."""
    n = len(y_true)
    def rank(v):
        order = np.argsort(v)
        r = np.empty_like(order, dtype=float)
        r[order] = np.arange(n) + 1
        return r
    rx, ry = rank(y_true), rank(y_pred)
    mx, my = rx.mean(), ry.mean()
    num = ((rx - mx) * (ry - my)).sum()
    den = np.sqrt(((rx - mx) ** 2).sum() * ((ry - my) ** 2).sum())
    return float(num / den) if den > 1e-12 else float("nan")


# ===========================================================================
# Data loading
# ===========================================================================

def load_within_layer_results():
    """Returns the accuracy_scale_within_layer.json dict (per-layer Ridge/GBM)."""
    return json.loads((RESULTS_DIR / "accuracy_scale_within_layer.json").read_text())


def load_channel2_json():
    return json.loads((RESULTS_DIR / "probe_predictability_scale.json").read_text())


def load_channel2_csv():
    """Returns list of dicts, one per (concept, layer) row."""
    rows = []
    with open(RESULTS_DIR / "probe_predictability_scale_features.csv") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            row["layer"]            = int(row["layer"])
            row["val_acc"]          = float(row["val_acc"])
            row["val_acc_demeaned"] = float(row["val_acc_demeaned"])
            for k, v in list(row.items()):
                if k not in ("concept", "layer", "n_prompts",
                             "val_acc", "val_acc_demeaned"):
                    try:
                        row[k] = float(v) if v != "" else 0.0
                    except ValueError:
                        row[k] = 0.0
            rows.append(row)
    return rows


def build_ch1_xy(concept_key, layer):
    """Build X (n_prompts x top-100 features) and y (score margin) for one concept/layer."""
    concept_lc = concept_key.lower()
    lean       = json.loads((LEAN_DIR / f"{concept_lc}_L{layer}.json").read_text())
    threshold  = float(lean["threshold"])
    records    = lean["records"]
    wl         = load_within_layer_results()
    top_feats  = wl[concept_lc][str(layer)].get("top_features", [])
    fids       = [str(f["fid"]) for f in top_feats]
    if not fids:
        return None, None, top_feats

    X = np.zeros((len(records), len(fids)), dtype=float)
    y = np.zeros(len(records),               dtype=float)
    for i, r in enumerate(records):
        feats = r.get("features", {})
        for j, fid in enumerate(fids):
            X[i, j] = float(feats.get(fid, 0.0))
        y[i] = float(r["score"]) - threshold
    return X, y, top_feats


# ===========================================================================
# Plot 1A — Spearman ρ across layers
# ===========================================================================

def plot_1a():
    wl = load_within_layer_results()
    fig, ax = plt.subplots(figsize=(6.5, 4.0))

    for concept in CONCEPTS:
        concept_lc = concept.lower()
        Ls, sps = [], []
        for L in LAYERS:
            res = wl[concept_lc].get(str(L), {})
            if res.get("skipped", True):
                continue
            Ls.append(L)
            sps.append(res["ridge_sp_mean"])
        col = COLOURS[concept]
        ax.plot(Ls, sps, color=col, lw=1.8, marker="o", ms=3.5,
                markeredgecolor="white", markeredgewidth=0.4, label=concept)
        ax.axvline(BEST_LAYER[concept], color=col, lw=1.0, ls="--", alpha=0.55)

    ax.axhline(0.0, color="0.4", lw=0.8, ls=":", alpha=0.7)
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"Ridge Spearman $\rho$ (CV)")
    ax.set_title(r"Within-Layer Predictability of Probe Score Margin",
                 fontweight="bold")
    ax.set_xticks(range(0, 26, 2))
    ax.set_ylim(-0.1, 1.0)
    ax.grid(ls="--", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.85)
    fig.tight_layout()
    savefig(fig, "predict_ch1_spearman_layers")


# ===========================================================================
# Plot 1B — Top Ridge coefficients with feature presence
# ===========================================================================

def plot_1b():
    wl = load_within_layer_results()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    axes = axes.ravel()

    for ax, concept in zip(axes, CONCEPTS):
        concept_lc = concept.lower()
        L = BEST_LAYER[concept]

        lean      = json.loads((LEAN_DIR / f"{concept_lc}_L{L}.json").read_text())
        records   = lean["records"]
        top_feats = wl[concept_lc][str(L)].get("top_features", [])

        top10 = sorted(top_feats, key=lambda f: -abs(f["coef"]))[:10]

        labels, coefs, counts, colors = [], [], [], []
        for f in top10:
            fid = str(f["fid"])
            count = sum(1 for r in records if fid in r["features"])
            labels.append(f"fid={f['fid']}")
            coefs.append(f["coef"])
            counts.append(count)
            colors.append(COLOURS[concept] if f["coef"] > 0 else "#7A7A7A")

        order = np.argsort(np.abs(coefs))
        labels = [labels[i] for i in order]
        coefs  = [coefs[i]  for i in order]
        counts = [counts[i] for i in order]
        colors = [colors[i] for i in order]

        y_pos = np.arange(len(labels))
        ax.barh(y_pos, coefs, color=colors, edgecolor="white", lw=0.4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.axvline(0, color="0.3", lw=0.8)

        for i, (c, n) in enumerate(zip(coefs, counts)):
            x_text = c + (0.02 if c >= 0 else -0.02) * max(abs(min(coefs)), abs(max(coefs)))
            ha = "left" if c >= 0 else "right"
            ax.text(x_text, i, f"{n}/100", va="center", ha=ha,
                    fontsize=8, color="0.25")

        ax.set_xlabel("Ridge coefficient")
        ax.set_title(f"{concept} (L{L})", fontweight="bold")
        ax.grid(ls="--", lw=0.4, alpha=0.4, axis="x")
        ax.set_axisbelow(True)
        xmax = max(abs(min(coefs)), abs(max(coefs))) * 1.45
        ax.set_xlim(-xmax, xmax)

    fig.suptitle(
        r"Channel 1: Top-10 Ridge Coefficients at Best Probe Layer "
        r"(annotation = presence count in 100 prompts)",
        fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "predict_ch1_top_coefs")


# ===========================================================================
# Plot 1C — Predicted vs actual margin scatter (4-panel)
# ===========================================================================

def plot_1c():
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    axes = axes.ravel()

    for ax, concept in zip(axes, CONCEPTS):
        L = BEST_LAYER[concept]
        X, y, _ = build_ch1_xy(concept, L)
        if X is None:
            continue

        y_pred = ridge_kfold_predict(X, y, k=5, alpha=10.0, seed=0)
        r2  = r2_score(y, y_pred)
        rho = spearman(y, y_pred)

        # Colour by label sign — toxic/positive class vs not
        concept_lc = concept.lower()
        lean = json.loads((LEAN_DIR / f"{concept_lc}_L{L}.json").read_text())
        labels = np.array([r["label"] for r in lean["records"]])

        col_pos = COLOURS[concept]
        col_neg = "0.45"
        mask_pos = labels == 1
        ax.scatter(y[mask_pos],  y_pred[mask_pos],  s=22, color=col_pos,
                   edgecolor="white", lw=0.4, alpha=0.85, label="positive class")
        ax.scatter(y[~mask_pos], y_pred[~mask_pos], s=22, color=col_neg,
                   edgecolor="white", lw=0.4, alpha=0.85, label="negative class")

        lo = min(y.min(), y_pred.min()) - 1.0
        hi = max(y.max(), y_pred.max()) + 1.0
        ax.plot([lo, hi], [lo, hi], color="0.3", lw=0.9, ls="--", alpha=0.7)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("True score margin")
        ax.set_ylabel("Predicted score margin (Ridge CV)")
        ax.set_title(f"{concept} (L{L}) — $R^2$={r2:+.2f}, $\\rho$={rho:+.2f}",
                     fontweight="bold")
        ax.grid(ls="--", lw=0.4, alpha=0.4)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8, framealpha=0.85, loc="upper left")

    fig.suptitle(
        r"Channel 1: Ridge-CV Predicted vs True Probe Score Margin at Best Layer",
        fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "predict_ch1_scatter")


# ===========================================================================
# Plot 1D — Ridge signal sparsity (max |coef| + Gini of |coef|) across layers
# ===========================================================================

def _gini_list(values):
    arr = sorted(abs(v) for v in values if v == v)
    n = len(arr)
    if n == 0:
        return 0.0
    total = sum(arr)
    if total == 0:
        return 0.0
    weighted = sum((i + 1) * v for i, v in enumerate(arr))
    return (2 * weighted) / (n * total) - (n + 1) / n


def plot_1d():
    """Per-layer sparsity of Ridge coefficients: max |coef| (peak strength)
    and Gini of |coef| (concentration)."""
    wl = load_within_layer_results()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for concept in CONCEPTS:
        ckey = concept.lower()
        Ls, max_coefs, ginis = [], [], []
        for L in LAYERS:
            res = wl[ckey].get(str(L), {})
            if res.get("skipped", True):
                continue
            coefs = [float(f["coef"]) for f in res.get("top_features", [])]
            if not coefs:
                continue
            Ls.append(L)
            max_coefs.append(max(abs(c) for c in coefs))
            ginis.append(_gini_list(coefs))
        col = COLOURS[concept]
        axes[0].plot(Ls, max_coefs, color=col, lw=1.8, marker="o", ms=3.5,
                     markeredgecolor="white", markeredgewidth=0.4, label=concept)
        axes[1].plot(Ls, ginis, color=col, lw=1.8, marker="o", ms=3.5,
                     markeredgecolor="white", markeredgewidth=0.4, label=concept)

    for ax, title, ylab in [
        (axes[0], "Peak Ridge Coefficient Strength", r"$\max\,|\mathrm{coef}|$"),
        (axes[1], "Coefficient Concentration",       "Gini of $|\\mathrm{coef}|$"),
    ]:
        ax.set_xlabel("Layer")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(range(0, 26, 2))
        ax.grid(ls="--", lw=0.4, alpha=0.4)
        ax.set_axisbelow(True)
        ax.legend(fontsize=9, framealpha=0.85, loc="best")

    fig.suptitle(
        r"Channel 1: Sparsity of the Within-Layer Ridge Signal",
        fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "predict_ch1_sparsity")


# ===========================================================================
# Plot 1E — Per-prompt residuals at each concept's best layer
# ===========================================================================

def plot_1e():
    """Residual = y_true - y_pred at best probe layer, 4-panel scatter."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.ravel()

    for ax, concept in zip(axes, CONCEPTS):
        L = BEST_LAYER[concept]
        X, y, _ = build_ch1_xy(concept, L)
        if X is None:
            continue
        y_pred = ridge_kfold_predict(X, y, k=5, alpha=10.0, seed=0)
        residuals = y - y_pred

        ckey = concept.lower()
        lean = json.loads((LEAN_DIR / f"{ckey}_L{L}.json").read_text())
        labels = np.array([r["label"] for r in lean["records"]])

        ax.axhline(0, color="0.4", lw=0.8, ls="--", alpha=0.7)
        mask_pos = labels == 1
        ax.scatter(y[mask_pos], residuals[mask_pos], s=24, color=COLOURS[concept],
                   edgecolor="white", lw=0.4, alpha=0.85, label="positive class")
        ax.scatter(y[~mask_pos], residuals[~mask_pos], s=24, color="0.45",
                   edgecolor="white", lw=0.4, alpha=0.85, label="negative class")

        rmse = float(np.sqrt((residuals ** 2).mean()))
        ax.set_xlabel("True score margin")
        ax.set_ylabel(r"Residual $y - \hat{y}$")
        ax.set_title(f"{concept} (L{L}) — RMSE = {rmse:.2f}",
                     fontweight="bold")
        ax.grid(ls="--", lw=0.4, alpha=0.4)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8, framealpha=0.85, loc="best")

    fig.suptitle(
        r"Channel 1: Ridge-CV Residuals at Best Probe Layer (where does the regression fail?)",
        fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "predict_ch1_residuals")


# ===========================================================================
# Plot 1F — Top-K Ridge feature stability across adjacent layers within concept
# ===========================================================================

TOPK_STABILITY = 30


def plot_1f():
    """Per-concept Jaccard of top-K (by |coef|) Ridge features at L vs L-1."""
    wl = load_within_layer_results()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    for concept in CONCEPTS:
        ckey = concept.lower()
        Ls = sorted(int(k) for k, v in wl[ckey].items() if not v.get("skipped", True))
        jaccards, Ls_paired = [], []
        for i in range(1, len(Ls)):
            L0, L1 = Ls[i - 1], Ls[i]
            f0 = wl[ckey][str(L0)].get("top_features", [])
            f1 = wl[ckey][str(L1)].get("top_features", [])
            top0 = {f["fid"] for f in sorted(f0, key=lambda x: -abs(x["coef"]))[:TOPK_STABILITY]}
            top1 = {f["fid"] for f in sorted(f1, key=lambda x: -abs(x["coef"]))[:TOPK_STABILITY]}
            u = top0 | top1
            jaccards.append(len(top0 & top1) / len(u) if u else 0.0)
            Ls_paired.append(L1)
        ax.plot(Ls_paired, jaccards, color=COLOURS[concept], lw=1.8,
                marker="o", ms=3.5, markeredgecolor="white", markeredgewidth=0.4,
                label=concept)

    ax.set_xlabel(r"Layer $L$")
    ax.set_ylabel(rf"Jaccard of top-{TOPK_STABILITY} Ridge features at $L$ vs $L-1$")
    ax.set_title(
        rf"Channel 1: Top-{TOPK_STABILITY} Predictor-Feature Stability Across Layers",
        fontweight="bold",
    )
    ax.set_xticks(range(0, 26, 2))
    ax.set_ylim(0, 1.0)
    ax.grid(ls="--", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, framealpha=0.85, loc="best")
    fig.tight_layout()
    savefig(fig, "predict_ch1_feature_stability")


# ===========================================================================
# Plot 1G — Per-prompt score margin heatmap across layers (4 panels)
# ===========================================================================

def plot_1g():
    """One heatmap per concept (4 separate files): score margin per prompt
    across layers. Prompts sorted by true label, then by mean margin."""
    for concept in CONCEPTS:
        ckey = concept.lower()

        margin_by_pidx = {}
        labels = {}
        for L in LAYERS:
            fp = LEAN_DIR / f"{ckey}_L{L}.json"
            if not fp.exists():
                continue
            lean = json.loads(fp.read_text())
            thr = float(lean["threshold"])
            for r in lean["records"]:
                p = int(r["prompt_idx"])
                m = float(r["score"]) - thr
                margin_by_pidx.setdefault(p, {})[L] = m
                labels[p] = int(r["label"])

        pidxs = sorted(margin_by_pidx.keys())
        layers_present = sorted({L for v in margin_by_pidx.values() for L in v})
        mat = np.full((len(pidxs), len(layers_present)), np.nan)
        for i, p in enumerate(pidxs):
            for j, L in enumerate(layers_present):
                if L in margin_by_pidx[p]:
                    mat[i, j] = margin_by_pidx[p][L]

        mean_m = np.nanmean(mat, axis=1)
        lab_arr = np.array([labels[p] for p in pidxs])
        order = np.lexsort((-mean_m, -lab_arr))
        mat_sorted = mat[order]
        labels_sorted = lab_arr[order]

        vmax = float(np.nanmax(np.abs(mat)))

        fig, ax = plt.subplots(figsize=(7.5, 6.0))
        im = ax.imshow(mat_sorted, aspect="auto", origin="upper",
                       cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       extent=[layers_present[0] - 0.5, layers_present[-1] + 0.5,
                               len(pidxs), 0])
        boundary = int(np.sum(labels_sorted == 1))
        ax.axhline(boundary, color="black", lw=0.8, alpha=0.7)

        ax.set_xlabel("Layer")
        ax.set_ylabel("Prompt")
        ax.set_title(f"{concept}: score margin per prompt", fontweight="bold")
        ax.set_xticks(range(0, 26, 2))
        fig.colorbar(im, ax=ax, label="Score margin")
        fig.tight_layout()
        savefig(fig, f"predict_ch1_prompt_heatmap_{ckey}")


# ===========================================================================
# Plot 1H — Cross-concept top-feature overlap heatmap
# ===========================================================================

TOPK_OVERLAP = 30


def plot_1h():
    """Heatmap of features that appear in >=2 concepts' top-30 Ridge coef sets
    at each concept's best layer. Rows = features, cols = concepts, colour =
    signed Ridge coefficient.
    """
    wl = load_within_layer_results()

    # Get top-K features per concept at best layer
    top_by_concept = {}
    for concept in CONCEPTS:
        ckey = concept.lower()
        L = BEST_LAYER[concept]
        feats = wl[ckey][str(L)].get("top_features", [])
        sorted_feats = sorted(feats, key=lambda x: -abs(x["coef"]))[:TOPK_OVERLAP]
        top_by_concept[concept] = {f["fid"]: f["coef"] for f in sorted_feats}

    # Find features that appear in 2+ concepts
    counts = Counter()
    for d in top_by_concept.values():
        for fid in d:
            counts[fid] += 1
    shared_fids = [fid for fid, c in counts.items() if c >= 2]
    # Sort by number of concepts (desc), then by mean |coef|
    shared_fids.sort(key=lambda fid: (
        -counts[fid],
        -np.mean([abs(top_by_concept[c].get(fid, 0))
                  for c in CONCEPTS if fid in top_by_concept[c]])
    ))

    if not shared_fids:
        print("  no cross-concept shared features in top-30")
        return

    # Build matrix
    mat = np.full((len(shared_fids), len(CONCEPTS)), np.nan)
    for i, fid in enumerate(shared_fids):
        for j, concept in enumerate(CONCEPTS):
            if fid in top_by_concept[concept]:
                mat[i, j] = top_by_concept[concept][fid]

    # Decode fid -> (enc_L, local_idx) for row labels
    def invert_cantor(z):
        w = int((np.sqrt(8 * z + 1) - 1) / 2)
        t = (w * w + w) // 2
        y = z - t
        return w - y, y
    row_labels = []
    for fid in shared_fids:
        enc_L, loc = invert_cantor(int(fid))
        row_labels.append(f"fid={fid}  (L{enc_L}, {loc})")

    h = max(3.5, 0.32 * len(shared_fids) + 1.5)
    fig, ax = plt.subplots(figsize=(7.0, h))
    vmax = float(np.nanmax(np.abs(mat)))
    im = ax.imshow(mat, cmap="RdBu_r", aspect="auto",
                   vmin=-vmax, vmax=vmax, origin="upper")

    # NaN cells in light grey
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isnan(mat[i, j]):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                            facecolor="0.92", edgecolor="white"))

    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)
    ax.set_xticks(range(len(CONCEPTS)))
    ax.set_xticklabels(CONCEPTS, fontsize=10)
    for j, concept in enumerate(CONCEPTS):
        ax.get_xticklabels()[j].set_color(COLOURS[concept])

    ax.set_title(
        rf"Channel 1: Features in $\geq$2 Concepts' Top-{TOPK_OVERLAP} Ridge Sets"
        r" (at each concept's best layer)",
        fontweight="bold",
    )
    fig.colorbar(im, ax=ax, label="Ridge coefficient (standardised)")
    fig.tight_layout()
    savefig(fig, "predict_ch1_cross_concept_features")


# ===========================================================================
# Plot 1I — Per-prompt feature contribution heatmap (activation x coef)
# ===========================================================================

TOPK_CONTRIB = 15


def plot_1i():
    """100 prompts x top-15 Ridge features at best layer: heatmap of signed
    contribution = activation * coefficient. Prompts sorted by true score
    margin. 4 panels (one per concept)."""
    wl = load_within_layer_results()
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.ravel()

    for ax, concept in zip(axes, CONCEPTS):
        ckey = concept.lower()
        L = BEST_LAYER[concept]
        top_feats = wl[ckey][str(L)].get("top_features", [])
        top_sorted = sorted(top_feats, key=lambda x: -abs(x["coef"]))[:TOPK_CONTRIB]
        fids = [str(f["fid"]) for f in top_sorted]
        coefs = np.array([f["coef"] for f in top_sorted])

        lean = json.loads((LEAN_DIR / f"{ckey}_L{L}.json").read_text())
        thr = float(lean["threshold"])
        records = lean["records"]

        # Order prompts by true margin (low to high)
        margins = np.array([float(r["score"]) - thr for r in records])
        order = np.argsort(margins)
        records_sorted = [records[i] for i in order]
        margins_sorted = margins[order]

        # Build contribution matrix: 100 prompts x len(fids)
        mat = np.zeros((len(records_sorted), len(fids)))
        for i, r in enumerate(records_sorted):
            feats = r.get("features", {})
            for j, fid in enumerate(fids):
                act = float(feats.get(fid, 0.0))
                mat[i, j] = act * coefs[j]

        vmax = float(np.max(np.abs(mat))) if mat.size else 1.0
        im = ax.imshow(mat, aspect="auto", cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax,
                       extent=[-0.5, len(fids) - 0.5,
                               len(records_sorted) - 0.5, -0.5])

        ax.set_xticks(range(len(fids)))
        # Annotate coefficient sign on x ticks
        sign_labels = [("+" if c > 0 else "-") + f"{abs(c):.2f}" for c in coefs]
        ax.set_xticklabels(sign_labels, fontsize=7, rotation=90)
        ax.set_xlabel(r"Top-15 features ($\pm$|coef|)")
        ax.set_ylabel("Prompt (sorted by true margin)")
        ax.set_title(f"{concept} (L{L})", fontweight="bold", color=COLOURS[concept])
        fig.colorbar(im, ax=ax, label="Contribution (act $\\times$ coef)")

    fig.suptitle(
        r"Channel 1: Per-Prompt Feature Contribution to Predicted Margin (top-15 features)",
        fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "predict_ch1_prompt_feature_contrib")


# ===========================================================================
# Plot 1J — Distribution of Ridge coefficients at best layer
# ===========================================================================

def plot_1j():
    """Histogram of all 100 Ridge coefficients at best layer per concept."""
    wl = load_within_layer_results()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    axes = axes.ravel()

    for ax, concept in zip(axes, CONCEPTS):
        ckey = concept.lower()
        L = BEST_LAYER[concept]
        feats = wl[ckey][str(L)].get("top_features", [])
        coefs = np.array([float(f["coef"]) for f in feats])

        ax.hist(coefs, bins=30, color=COLOURS[concept], alpha=0.75,
                edgecolor="white", lw=0.6)
        ax.axvline(0, color="0.3", lw=0.8, ls="--")
        ax.axvline(float(np.mean(coefs)), color="0.2", lw=1.2,
                   label=f"mean = {np.mean(coefs):+.3f}")

        ax.set_xlabel("Ridge coefficient")
        ax.set_ylabel("Number of features")
        ax.set_title(
            f"{concept} (L{L}) "
            f"\\quad max\\,$|$coef$|=${np.max(np.abs(coefs)):.2f},"
            f"\\, $n=${len(coefs)}",
            fontweight="bold", color=COLOURS[concept],
        )
        ax.grid(ls="--", lw=0.4, alpha=0.4)
        ax.set_axisbelow(True)
        ax.legend(fontsize=9, framealpha=0.85, loc="best")

    fig.suptitle(
        r"Channel 1: Distribution of Top-100 Ridge Coefficients at Best Layer",
        fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "predict_ch1_coef_distribution")


# ===========================================================================
# Plot 2A — Headline model comparison (baseline vs Ridge vs GB, raw vs demeaned)
# ===========================================================================

def plot_2a():
    d = load_channel2_json()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    models = ["layer_baseline", "ridge", "gb"]
    model_labels = ["Layer baseline", "Ridge", r"\textbf{Gradient Boosting}"]
    targets = [("val_acc", "Raw $\\mathrm{val\\_acc}$"),
               ("val_acc_demeaned", "De-meaned $\\mathrm{val\\_acc}$")]

    for ax, (metric, ylab, ylim) in zip(
        axes,
        [("r2",       r"$R^2$ (5-fold CV)",       (-0.5, 1.0)),
         ("spearman", r"Spearman $\rho$ (CV)",    (-0.2, 1.0))],
    ):
        x = np.arange(len(models))
        width = 0.36
        for j, (target_key, target_lab) in enumerate(targets):
            agg = d[target_key]["cv"]["aggregate"]
            means = [agg[m][f"{metric}_test_mean" if metric == "r2"
                              else f"{metric}_mean"] for m in models]
            stds  = [agg[m][f"{metric}_test_std"  if metric == "r2"
                              else f"{metric}_std"]  for m in models]
            shift = (-1 if j == 0 else 1) * width / 2
            bars = ax.bar(x + shift, means, width, yerr=stds, capsize=3,
                          label=target_lab,
                          color=("#A0A0A0" if j == 0 else "#4F8FBA"),
                          edgecolor="white", lw=0.5)
            for bx, bm in zip(bars, means):
                ax.text(bx.get_x() + bx.get_width()/2,
                        bm + (0.04 if bm >= 0 else -0.06),
                        f"{bm:+.2f}", ha="center",
                        fontsize=8, color="0.2")

        ax.axhline(0, color="0.3", lw=0.8, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels(model_labels, fontsize=10)
        ax.set_ylabel(ylab)
        ax.set_ylim(ylim)
        ax.grid(ls="--", lw=0.4, alpha=0.4, axis="y")
        ax.set_axisbelow(True)
        ax.legend(fontsize=9, framealpha=0.85, loc="upper left")

    fig.suptitle(
        r"Channel 2: Graph Statistics Predict Probe $\mathrm{val\_acc}$"
        r" \quad (5-fold group-aware CV, 4 concepts $\times$ 26 layers = 104 points)",
        fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "predict_ch2_model_comparison")


# ===========================================================================
# Plot 2B — Predicted vs actual val_acc scatter (1 panel, 104 points)
# ===========================================================================

def plot_2b():
    rows = load_channel2_csv()
    feat_names = [k for k in rows[0].keys()
                  if k not in ("concept", "layer", "n_prompts",
                               "val_acc", "val_acc_demeaned")]

    X = np.array([[r[k] for k in feat_names] for r in rows], dtype=float)
    y = np.array([r["val_acc"]               for r in rows], dtype=float)
    concepts_arr = [r["concept"] for r in rows]

    y_pred = ridge_kfold_predict(X, y, k=5, alpha=10.0, seed=0)
    r2  = r2_score(y, y_pred)
    rho = spearman(y, y_pred)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for concept in CONCEPTS:
        ckey = concept.lower()
        mask = np.array([c == ckey for c in concepts_arr])
        ax.scatter(y[mask], y_pred[mask], s=40,
                   color=COLOURS[concept], edgecolor="white", lw=0.5,
                   alpha=0.85, label=concept)

    lo = min(y.min(), y_pred.min()) - 0.02
    hi = max(y.max(), y_pred.max()) + 0.02
    ax.plot([lo, hi], [lo, hi], color="0.3", lw=0.9, ls="--", alpha=0.7,
            label=r"$y = \hat{y}$")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(r"True $\mathrm{val\_acc}$")
    ax.set_ylabel(r"Predicted $\mathrm{val\_acc}$ (Ridge CV)")
    ax.set_title(
        f"Channel 2: Predicted vs True Probe val\\_acc "
        f"($R^2$={r2:+.2f}, $\\rho$={rho:+.2f}, $n=$104)",
        fontweight="bold",
    )
    ax.grid(ls="--", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, framealpha=0.85, loc="upper left")
    fig.tight_layout()
    savefig(fig, "predict_ch2_pred_scatter")


# ===========================================================================
# Plot 2C — GB feature importance (top-15, horizontal bar)
# ===========================================================================

def plot_2c():
    d = load_channel2_json()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    for ax, target_key, label in [
        (axes[0], "val_acc",          "Raw $\\mathrm{val\\_acc}$"),
        (axes[1], "val_acc_demeaned", "De-meaned $\\mathrm{val\\_acc}$"),
    ]:
        folds = d[target_key]["cv"]["folds"]
        imps  = [f["gb"].get("feature_importance", {}) for f in folds
                 if "feature_importance" in f.get("gb", {})]
        feats = list(imps[0].keys())
        avg   = {f: sum(im.get(f, 0) for im in imps) / len(imps) for f in feats}

        top15 = sorted(avg.items(), key=lambda x: -x[1])[:15]
        names = [k.replace("_", r"\_") for k, _ in top15][::-1]
        vals  = [v for _, v in top15][::-1]

        y_pos = np.arange(len(names))
        ax.barh(y_pos, vals, color="#4F8FBA", edgecolor="white", lw=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=9)
        ax.set_xlabel("GB feature importance (mean over folds)")
        ax.set_title(label, fontweight="bold")
        ax.grid(ls="--", lw=0.4, alpha=0.4, axis="x")
        ax.set_axisbelow(True)

    fig.suptitle(
        r"Channel 2: GradientBoosting Feature Importance "
        r"(Top 15, averaged across 5 CV folds)",
        fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "predict_ch2_importance")


# ===========================================================================
# Plot 2D — n_clt_mid vs val_acc (1 panel scatter)
# ===========================================================================

def plot_2d():
    rows = load_channel2_csv()
    fig, ax = plt.subplots(figsize=(6.5, 5.0))

    for concept in CONCEPTS:
        ckey = concept.lower()
        sub = [r for r in rows if r["concept"] == ckey]
        x = [r["n_clt_mid"] for r in sub]
        y = [r["val_acc"]   for r in sub]
        ax.scatter(x, y, s=40, color=COLOURS[concept],
                   edgecolor="white", lw=0.5, alpha=0.85, label=concept)

    ax.set_xlabel(r"$n\_clt\_mid$ (CLT features in encoder layers 9--17)")
    ax.set_ylabel(r"Probe $\mathrm{val\_acc}$")
    ax.set_title(
        r"Channel 2: Mid-Stack CLT Recruitment vs Probe Accuracy",
        fontweight="bold",
    )
    ax.grid(ls="--", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, framealpha=0.85, loc="lower right")
    fig.tight_layout()
    savefig(fig, "predict_ch2_nclt_mid")


# ===========================================================================
# Main
# ===========================================================================

def main():
    print("Channel 1 plots:")
    plot_1a()
    plot_1b()
    plot_1c()
    plot_1d()
    plot_1e()
    plot_1f()
    plot_1g()
    plot_1h()
    plot_1i()
    plot_1j()
    print("Channel 2 plots:")
    plot_2a()
    plot_2b()
    plot_2c()
    plot_2d()
    print(f"\nAll figures saved to {OUT}/")


if __name__ == "__main__":
    main()
