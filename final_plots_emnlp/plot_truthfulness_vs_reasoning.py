"""
Truthfulness vs Reasoning case study plots (T1, T2, T3).

T1: CLT encoder-layer distribution at each concept's best probe layer.
T2: Depth-invariant topological fingerprint head-to-head.
T3: Per-layer feature overlap between the two probes (Jaccard + decomposition).

Outputs (final_plots_emnlp/):
  tr_T1_clt_layer_distribution.pdf/png
  tr_T2_fingerprint_head_to_head.pdf/png
  tr_T3_feature_overlap_by_layer.pdf/png
"""

import csv
import json
import math
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.stats import gaussian_kde, ttest_ind

warnings.filterwarnings("ignore")

BASE        = Path(__file__).resolve().parent.parent
LEAN_DIR    = BASE / "experiments" / "predictability_scale_data"
RESULTS_DIR = BASE / "experiments" / "predictability_results"
OUT         = Path(__file__).parent

plt.rcParams.update({
    "text.usetex":         True,
    "text.latex.preamble": r"\usepackage{stix2}",
    "font.family":         "serif",
    "font.size":           14,
    "axes.titlesize":      15,
    "axes.labelsize":      14,
    "xtick.labelsize":     13,
    "ytick.labelsize":     13,
    "legend.fontsize":     12,
    "axes.linewidth":      0.8,
})

REASONING_C    = "#2CA02C"
TRUTHFULNESS_C = "#9467BD"
BEST_LAYER     = {"reasoning": 15, "truthfulness": 14}
LAYERS         = list(range(0, 26))


def invert_cantor(z):
    w = int((math.sqrt(8*z+1)-1)/2)
    t = (w*w+w)//2
    y = z - t
    return w-y, y


def savefig(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.pdf + .png")


# ============================================================================
# T1: CLT encoder layer distribution at best probe layer
# ============================================================================

def plot_T1():
    """Histogram of which CLT encoder layers the attributing features come from,
    at each concept's best probe layer, averaged across 100 prompts."""

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

    for ax, concept, col in [(axes[0], "reasoning",    REASONING_C),
                              (axes[1], "truthfulness", TRUTHFULNESS_C)]:
        L = BEST_LAYER[concept]
        lean = json.loads((LEAN_DIR / f"{concept}_L{L}.json").read_text())
        records = lean["records"]

        per_prompt_layer_counts = []
        for r in records:
            counts = Counter()
            for fid in r.get("features", {}):
                enc_L, _ = invert_cantor(int(fid))
                if 0 <= enc_L <= 25:
                    counts[enc_L] += 1
            per_prompt_layer_counts.append(counts)

        # Mean and std across prompts
        means = []
        stds  = []
        for L_enc in LAYERS:
            vals = [c.get(L_enc, 0) for c in per_prompt_layer_counts]
            means.append(np.mean(vals))
            stds.append(np.std(vals))
        means = np.array(means)
        stds  = np.array(stds)

        ax.bar(LAYERS, means, yerr=stds, color=col, alpha=0.85,
               edgecolor="white", lw=0.6, capsize=2,
               error_kw=dict(lw=0.6, color="0.4"))
        ax.set_xlabel("CLT Encoder Layer")
        ax.set_ylabel("Mean Feature Count per Prompt")
        ax.set_title(
            f"{concept.capitalize()} probe at L{L} "
            f"({sum(means):.0f} total CLT features on average)",
            fontweight="bold", color=col,
        )
        ax.set_xticks(range(0, 26, 2))
        ax.grid(ls="--", lw=0.4, alpha=0.4, axis="y")
        ax.set_axisbelow(True)

    fig.suptitle(
        r"CLT Encoder-Layer Profile: Where in the Stack Do the Attribution"
        r" Graphs Recruit Features?",
        fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "tr_T1_clt_layer_distribution")


# ============================================================================
# T2 (Option A): Structural metric trajectories across layers
# ============================================================================

NON_FEATURE_COLS = {"concept", "layer", "n_prompts", "val_acc", "val_acc_demeaned"}

TRAJECTORY_METRICS = [
    ("n_clt_nodes",      "Mean CLT Node Count"),
    ("graph_density",    "Graph Density"),
    ("mean_indegree",    "Mean Indegree"),
    ("max_edge_weight",  "Maximum Edge Weight"),
]


def load_predictability_csv():
    rows = []
    with open(RESULTS_DIR / "probe_predictability_scale_features.csv") as fh:
        for r in csv.DictReader(fh):
            row = {"concept": r["concept"], "layer": int(r["layer"])}
            for k, v in r.items():
                if k in NON_FEATURE_COLS:
                    continue
                try:
                    row[k] = float(v) if v != "" else float("nan")
                except (ValueError, TypeError):
                    row[k] = float("nan")
            rows.append(row)
    return rows


def plot_T2():
    """Structural metric trajectories: how 4 key metrics evolve over layers,
    overlaying reasoning and truthfulness."""
    rows = load_predictability_csv()
    reasoning    = sorted([r for r in rows if r["concept"] == "reasoning"],    key=lambda x: x["layer"])
    truthfulness = sorted([r for r in rows if r["concept"] == "truthfulness"], key=lambda x: x["layer"])

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    axes = axes.ravel()

    for ax, (feat, label) in zip(axes, TRAJECTORY_METRICS):
        r_x = [r["layer"] for r in reasoning]
        r_y = [r[feat]    for r in reasoning]
        t_x = [r["layer"] for r in truthfulness]
        t_y = [r[feat]    for r in truthfulness]

        ax.plot(r_x, r_y, color=REASONING_C, lw=2.0, marker="o", ms=4.5,
                markeredgecolor="white", markeredgewidth=0.5)
        ax.plot(t_x, t_y, color=TRUTHFULNESS_C, lw=2.0, marker="s", ms=4.5,
                markeredgecolor="white", markeredgewidth=0.5)

        ax.set_xlabel("Layer")
        ax.set_ylabel(label)
        ax.set_title(label, fontweight="bold")
        ax.set_xticks(range(0, 26, 2))
        ax.grid(ls="--", lw=0.4, alpha=0.4)
        ax.set_axisbelow(True)

    fig.suptitle(
        r"Structural Metric Trajectories: Reasoning vs Truthfulness Across Layers",
        fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "tr_T2_structural_trajectories")


# ============================================================================
# Helper: per-prompt margins and Jaccard at best layers
# ============================================================================

def _collect_per_prompt_margins_and_jaccard():
    """Returns (common_prompts, t_margins, r_margins, jaccards) for best layers."""
    L_t = BEST_LAYER["truthfulness"]
    L_r = BEST_LAYER["reasoning"]
    lean_t = json.loads((LEAN_DIR / f"truthfulness_L{L_t}.json").read_text())
    lean_r = json.loads((LEAN_DIR / f"reasoning_L{L_r}.json").read_text())

    thr_t = float(lean_t["threshold"])
    thr_r = float(lean_r["threshold"])

    rec_t = {r["prompt_idx"]: r for r in lean_t["records"]}
    rec_r = {r["prompt_idx"]: r for r in lean_r["records"]}
    common = sorted(set(rec_t) & set(rec_r))

    t_margins, r_margins, jaccards = [], [], []
    for p in common:
        rt, rr = rec_t[p], rec_r[p]
        t_margins.append(float(rt["score"]) - thr_t)
        r_margins.append(float(rr["score"]) - thr_r)
        ft = set(rt.get("features", {}).keys())
        fr = set(rr.get("features", {}).keys())
        u = ft | fr
        jaccards.append(len(ft & fr) / len(u) if u else 1.0)

    return (np.array(common, dtype=int),
            np.array(t_margins, dtype=float),
            np.array(r_margins, dtype=float),
            np.array(jaccards,  dtype=float),
            L_t, L_r)


def _spearman(x, y):
    n = len(x)
    def rank(v):
        order = np.argsort(v)
        r = np.empty_like(order, dtype=float)
        r[order] = np.arange(n) + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = rx.mean(), ry.mean()
    num = ((rx - mx) * (ry - my)).sum()
    den = np.sqrt(((rx - mx) ** 2).sum() * ((ry - my) ** 2).sum())
    return float(num / den) if den > 1e-12 else float("nan")


# ============================================================================
# T2C (Option O): Behavioural agreement scatter, coloured by Jaccard
# ============================================================================

def plot_T2C():
    """Score-margin scatter for the same prompts at T@L14 vs R@L15, coloured by
    per-prompt feature-set Jaccard between the two probes."""
    common, tm, rm, jc, L_t, L_r = _collect_per_prompt_margins_and_jaccard()

    pearson  = float(np.corrcoef(tm, rm)[0, 1]) if tm.std() > 1e-9 and rm.std() > 1e-9 else float("nan")
    spearman = _spearman(tm, rm)

    fig, ax = plt.subplots(figsize=(7.0, 5.5))

    sc = ax.scatter(tm, rm, c=jc, s=55, cmap="viridis",
                    edgecolor="white", lw=0.5, alpha=0.92,
                    vmin=0.0, vmax=max(0.2, float(jc.max())))
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(r"Per-prompt Jaccard $J(T, R)$", fontsize=13)

    lo = float(min(tm.min(), rm.min())) - 1.0
    hi = float(max(tm.max(), rm.max())) + 1.0
    ax.plot([lo, hi], [lo, hi], color="0.4", lw=0.9, ls="--", alpha=0.7)
    ax.axhline(0, color="0.5", lw=0.7, ls=":", alpha=0.6)
    ax.axvline(0, color="0.5", lw=0.7, ls=":", alpha=0.6)

    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(f"Score margin: Truthfulness L{L_t}", color=TRUTHFULNESS_C)
    ax.set_ylabel(f"Score margin: Reasoning L{L_r}",    color=REASONING_C)
    ax.set_title(
        r"Behavioural Agreement: Do Both Probes Agree on Prompt Difficulty?"
        f"\nPearson $r$={pearson:+.2f}, \\quad Spearman $\\rho$={spearman:+.2f}, "
        f"\\quad $n={len(common)}$ prompts",
        fontweight="bold",
    )
    ax.grid(ls="--", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    savefig(fig, "tr_T2C_behavioural_agreement")


# ============================================================================
# T2D (Option P): Per-prompt Jaccard distribution at best layers
# ============================================================================

def plot_T2D():
    """Distribution of per-prompt Jaccard between T@L14 and R@L15 feature sets."""
    _, _, _, jc, L_t, L_r = _collect_per_prompt_margins_and_jaccard()

    fig, ax = plt.subplots(figsize=(7.0, 4.5))

    bins = np.linspace(0, max(0.2, jc.max() * 1.05), 26)
    ax.hist(jc, bins=bins, color="#6E7E8E", edgecolor="white", lw=0.6, alpha=0.85)

    mean_j = float(jc.mean())
    med_j  = float(np.median(jc))
    ax.axvline(mean_j, color="#D7263D", lw=1.8)
    ax.axvline(med_j,  color="#1B85B8", lw=1.8, ls="--")

    ax.set_xlabel(r"Per-prompt Jaccard $J(\mathrm{T@L14},\, \mathrm{R@L15})$")
    ax.set_ylabel("Number of Prompts")
    ax.set_title(
        f"Per-Prompt Circuit Overlap Distribution"
        f"\nMean = {mean_j:.3f}, \\quad Median = {med_j:.3f}, "
        f"\\quad std = {jc.std():.3f}",
        fontweight="bold",
    )
    ax.grid(ls="--", lw=0.4, alpha=0.4, axis="y")
    ax.set_axisbelow(True)
    fig.tight_layout()
    savefig(fig, "tr_T2D_per_prompt_jaccard")


# ============================================================================
# T2E: Per-prompt Jaccard for ALL (L_t, L_r) layer pair combinations
# ============================================================================

def plot_T2E():
    """26x26 heatmap of mean per-prompt Jaccard between T@L_t and R@L_r."""
    # Load all lean files once and pre-compute feature sets
    truth = {}
    reas  = {}
    for L in LAYERS:
        fp_t = LEAN_DIR / f"truthfulness_L{L}.json"
        fp_r = LEAN_DIR / f"reasoning_L{L}.json"
        if fp_t.exists():
            truth[L] = {r["prompt_idx"]: set(r.get("features", {}).keys())
                        for r in json.loads(fp_t.read_text())["records"]}
        if fp_r.exists():
            reas[L]  = {r["prompt_idx"]: set(r.get("features", {}).keys())
                        for r in json.loads(fp_r.read_text())["records"]}

    L_ts = sorted(truth.keys())
    L_rs = sorted(reas.keys())
    mat_mean = np.full((len(L_ts), len(L_rs)), np.nan)
    mat_std  = np.full((len(L_ts), len(L_rs)), np.nan)

    for i, L_t in enumerate(L_ts):
        for j, L_r in enumerate(L_rs):
            rec_t, rec_r = truth[L_t], reas[L_r]
            common = set(rec_t) & set(rec_r)
            if not common:
                continue
            jvals = []
            for p in common:
                a, b = rec_t[p], rec_r[p]
                u = a | b
                jvals.append(len(a & b) / len(u) if u else 1.0)
            mat_mean[i, j] = float(np.mean(jvals))
            mat_std[i, j]  = float(np.std(jvals))

    # --- Plot E1: Heatmap only ---------------------------------------------
    flat = mat_mean.copy()
    if len(L_ts) > 1 and len(L_rs) > 1:
        flat[L_ts.index(0), L_rs.index(0)] = np.nan
    vmax_disp = float(np.nanpercentile(flat, 99))

    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    im = ax.imshow(mat_mean, cmap="viridis", origin="lower", aspect="auto",
                   vmin=0, vmax=vmax_disp,
                   extent=[L_rs[0] - 0.5, L_rs[-1] + 0.5,
                           L_ts[0] - 0.5, L_ts[-1] + 0.5])
    ax.set_xlabel(r"Reasoning probe layer $L_R$")
    ax.set_ylabel(r"Truthfulness probe layer $L_T$")
    ax.set_xticks(range(0, 26, 2))
    ax.set_yticks(range(0, 26, 2))

    # Two squares highlighting the high-mean-Jaccard regions
    for (lo_lyr, hi_lyr) in [(1, 7), (16, 25)]:
        rect = Rectangle((lo_lyr - 0.5, lo_lyr - 0.5),
                         hi_lyr - lo_lyr + 1, hi_lyr - lo_lyr + 1,
                         linewidth=1.6, edgecolor="white",
                         facecolor="none", linestyle="-")
        ax.add_patch(rect)

    ax.set_title(
        r"Mean Per-Prompt Jaccard $J(T@L_T,\, R@L_R)$ Across All Layer Pairs",
        fontweight="bold",
    )
    fig.colorbar(im, ax=ax, label="Mean Jaccard", extend="max")
    fig.tight_layout()
    savefig(fig, "tr_T2E_jaccard_heatmap_all_layers")

    # --- Plot F: Same-layer diagonal slice ---------------------------------
    diag_L = [L for L in L_ts if L in L_rs]
    diag_means = np.array([mat_mean[L_ts.index(L), L_rs.index(L)] for L in diag_L])
    diag_stds  = np.array([mat_std[L_ts.index(L),  L_rs.index(L)] for L in diag_L])

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(diag_L, diag_means, color="0.2", lw=2.0, marker="o", ms=4.5,
            markeredgecolor="white", markeredgewidth=0.5)
    ax.fill_between(diag_L, diag_means - diag_stds, diag_means + diag_stds,
                    color="0.2", alpha=0.18)

    ax.set_xlabel(r"Layer $L$")
    ax.set_ylabel(r"Mean per-prompt Jaccard")
    ax.set_xticks(range(0, 26, 2))
    ax.set_ylim(bottom=0)
    ax.set_title(
        r"Same-Layer Slice $L_T = L_R$: Per-Prompt Feature Overlap",
        fontweight="bold",
    )
    ax.grid(ls="--", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    savefig(fig, "tr_T2F_jaccard_same_layer_slice")


# ============================================================================
# T3: Per-layer feature overlap between the two probes
# ============================================================================

def jaccard(a, b):
    u = a | b
    return len(a & b) / len(u) if u else 1.0


def plot_T3():
    """For each layer L, compute per-prompt Jaccard of feature sets between
    the two probes' attribution graphs at L, averaged across prompts."""

    jaccard_means = []
    jaccard_stds  = []
    n_t_only_means, n_r_only_means, n_shared_means = [], [], []
    layers_with_data = []

    for L in LAYERS:
        fp_t = LEAN_DIR / f"truthfulness_L{L}.json"
        fp_r = LEAN_DIR / f"reasoning_L{L}.json"
        if not (fp_t.exists() and fp_r.exists()):
            continue
        recs_t = {r["prompt_idx"]: set(r.get("features", {}).keys())
                  for r in json.loads(fp_t.read_text())["records"]}
        recs_r = {r["prompt_idx"]: set(r.get("features", {}).keys())
                  for r in json.loads(fp_r.read_text())["records"]}
        common = set(recs_t) & set(recs_r)
        if not common:
            continue

        jvals, t_only, r_only, shared = [], [], [], []
        for p in common:
            a, b = recs_t[p], recs_r[p]
            jvals.append(jaccard(a, b))
            t_only.append(len(a - b))
            r_only.append(len(b - a))
            shared.append(len(a & b))

        layers_with_data.append(L)
        jaccard_means.append(np.mean(jvals))
        jaccard_stds.append(np.std(jvals))
        n_t_only_means.append(np.mean(t_only))
        n_r_only_means.append(np.mean(r_only))
        n_shared_means.append(np.mean(shared))

    Ls         = np.array(layers_with_data)
    jm, js     = np.array(jaccard_means), np.array(jaccard_stds)
    n_t_only   = np.array(n_t_only_means)
    n_r_only   = np.array(n_r_only_means)
    n_shared   = np.array(n_shared_means)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(Ls, n_t_only, color=TRUTHFULNESS_C, lw=2.0, marker="o", ms=4.5,
            markeredgecolor="white", markeredgewidth=0.5)
    ax.plot(Ls, n_shared, color="0.3", lw=2.0, marker="s", ms=4.5,
            markeredgecolor="white", markeredgewidth=0.5)
    ax.plot(Ls, n_r_only, color=REASONING_C, lw=2.0, marker="^", ms=4.5,
            markeredgecolor="white", markeredgewidth=0.5)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean Feature Count per Prompt")
    ax.set_title(
        r"Exclusive vs Shared Feature Counts: Truthfulness vs Reasoning by Layer",
        fontweight="bold",
    )
    ax.set_xticks(range(0, 26, 2))
    ax.grid(ls="--", lw=0.4, alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    savefig(fig, "tr_T3_feature_overlap_by_layer")


# ============================================================================
# Main
# ============================================================================

def main():
    print("T1: CLT encoder-layer distribution")
    plot_T1()
    print("T2 (Option A): Structural metric trajectories")
    plot_T2()
    print("T2C (Option O): Behavioural agreement scatter")
    plot_T2C()
    print("T2D (Option P): Per-prompt Jaccard distribution")
    plot_T2D()
    print("T2E: Per-prompt Jaccard across all (L_T, L_R) combinations")
    plot_T2E()
    print("T3: Per-layer feature overlap")
    plot_T3()
    print(f"\nDone. Figures in {OUT}/")


if __name__ == "__main__":
    main()
