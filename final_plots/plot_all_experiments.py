"""
Comprehensive experiment plots — all 8 figures saved to final_plots/.

  1.  dissociation_bars.pdf         — Jaccard / exclusivity bars + flip-rate
  2.  concept_alignment_cosine.pdf  — 4×4 cosine similarity heatmap
  3.  concept_alignment_xclass.pdf  — 4×4 cross-classification heatmap
  4.  circuit_overlap_heatmap.pdf   — cross-concept Jaccard at rec layers
  5.  paraphrase_iid.pdf            — IID score orig vs paraphrase across layers
  6.  iso_accuracy_jaccard.pdf      — Jaccard_k50 curve per concept across layers
  7.  topology_contrast.pdf         — topology metrics bar chart per concept
  8.  evolution_sweep.pdf           — reasoning vs memorization Jaccard curve
  9a. predictability_importance.pdf — top-15 feature importances
  9b. predictability_rho.pdf        — Spearman ρ across validation setups
"""

import json, csv, io, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from pathlib import Path
from matplotlib.patches import Patch

BASE    = Path(__file__).resolve().parent.parent
OUT     = Path(__file__).parent

# ── Style ─────────────────────────────────────────────────────────────────────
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

def savefig(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.pdf + .png")


# ═══════════════════════════════════════════════════════════════════════════════
# 0. CONCEPT ALIGNMENT — CLT node Jaccard (IoU) heatmap at best probe layer
# ═══════════════════════════════════════════════════════════════════════════════
def plot_concept_alignment_jaccard():
    CONCEPT_CFG = {
        "Toxicity":     (BASE / "vis_graph_tox",       "toxic",     22),
        "Sentiment":    (BASE / "vis_graph_sentiment",  "positive",  21),
        "Reasoning":    (BASE / "vis_graph_mem",        "reasoning", 15),
        "Truthfulness": (BASE / "vis_graph_truth",      "true",      14),
    }

    # Build union CLT feature-ID set per concept across all prompts
    concept_sets = {}
    for concept, (vis_dir, label, best_layer) in CONCEPT_CFG.items():
        fids = set()
        for fpath in sorted((vis_dir / "graph_files").glob(
                f"*_probe_L{best_layer}_{label}_p*.json")):
            d = json.loads(fpath.read_text())
            for node in d.get("nodes", []):
                if node.get("feature_type") == "cross layer transcoder":
                    fids.add(node["feature"])
        concept_sets[concept] = fids
        print(f"  {concept:12s} L{best_layer}: {len(fids):,} unique CLT features")

    concepts = list(CONCEPT_CFG.keys())
    n = len(concepts)
    mat = np.zeros((n, n))
    for i, c1 in enumerate(concepts):
        for j, c2 in enumerate(concepts):
            a, b = concept_sets[c1], concept_sets[c2]
            mat[i, j] = len(a & b) / len(a | b) if (a | b) else 0.0

    # Mask diagonal — scale colormap to off-diagonal range only
    off_diag = mat[~np.eye(n, dtype=bool)]
    vmin, vmax = 0.0, off_diag.max()

    display = mat.copy().astype(float)
    np.fill_diagonal(display, np.nan)   # NaN → grey via set_bad

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#cccccc")        # diagonal shown as light grey

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(display, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(n)); ax.set_xticklabels(concepts, rotation=30, ha="right")
    ax.set_yticks(range(n)); ax.set_yticklabels(concepts)
    for i in range(n):
        for j in range(n):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center",
                        fontsize=12, color="0.5")
            else:
                dark = mat[i, j] > 0.6 * vmax
                ax.text(j, i, f"{mat[i,j]:.3f}", ha="center", va="center",
                        fontsize=10, color="white" if dark else "0.2")
    fig.colorbar(im, ax=ax, label="Jaccard (IoU)", fraction=0.046, pad=0.04)
    ax.set_title(r"CLT Node Overlap Across Concepts (IoU)")
    fig.tight_layout()
    savefig(fig, "concept_alignment_jaccard")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. DISSOCIATION — grouped bars + flip-rate annotation
# ═══════════════════════════════════════════════════════════════════════════════
def plot_dissociation():
    metrics = {
        "Toxicity":  dict(jaccard=0.237, overlap_coef=0.478, wt_jaccard=0.246,
                          probe_excl=0.522, logit_excl=0.681,
                          probe_flip=0.0,  logit_flip=1.0),
        "Sentiment": dict(jaccard=0.232, overlap_coef=0.493, wt_jaccard=0.239,
                          probe_excl=0.507, logit_excl=0.692,
                          probe_flip=0.0,  logit_flip=1.0),
    }

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

    # ── Left: overlap metrics ─────────────────────────────────────────────────
    ax = axes[0]
    labels   = ["Jaccard", "Overlap coef.", "Weighted Jacc.",
                 "Probe excl.", "Logit excl."]
    keys     = ["jaccard", "overlap_coef", "wt_jaccard", "probe_excl", "logit_excl"]
    x        = np.arange(len(labels))
    w        = 0.32
    for i, (concept, vals) in enumerate(metrics.items()):
        offset = (i - 0.5) * w
        bars = ax.bar(x + offset, [vals[k] for k in keys],
                      w, label=concept,
                      color=COLOURS[concept], alpha=0.88, edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Probe vs. Logit Circuit Overlap")
    ax.set_ylim(0, 0.85)
    ax.axhline(0.5, color="0.5", lw=0.7, ls=":")
    ax.legend(framealpha=0.9)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)

    # ── Right: flip-rate heatmap 2×2 ─────────────────────────────────────────
    ax = axes[1]
    # rows = ablation type, cols = concept
    data = np.array([
        [0.0,  0.0],   # probe_only flip
        [1.0,  1.0],   # logit_only flip
    ])
    im = ax.imshow(data, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Toxicity", "Sentiment"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Probe-only\nablation",
                                                 "Logit-only\nablation"])
    ax.set_title(r"Top-1 Token Flip Rate")
    for (r, c), val in np.ndenumerate(data):
        ax.text(c, r, rf"{int(val*100)}\%", ha="center", va="center",
                fontsize=14, fontweight="bold",
                color="white" if val > 0.5 else "black")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Flip rate")

    fig.tight_layout()
    savefig(fig, "dissociation_bars")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CONCEPT ALIGNMENT — cosine similarity heatmap (at L22)
# ═══════════════════════════════════════════════════════════════════════════════
def plot_cosine_heatmap():
    import torch
    import torch.nn.functional as F

    LAYER = 14
    PROBE_DIRS = {
        "Toxicity":     BASE / f"vis_graph_tox/probe_ckpt/layer_{LAYER}/probe_iid_direction.pt",
        "Sentiment":    BASE / f"vis_graph_sentiment/probe_ckpt/layer_{LAYER}/probe_iid_direction.pt",
        "Reasoning":    BASE / f"vis_graph_mem/probe_ckpt/layer_{LAYER}/probe_iid_direction.pt",
        "Truthfulness": BASE / f"vis_graph_truth/probe_ckpt/layer_{LAYER}/probe_iid_direction.pt",
    }

    concepts = list(PROBE_DIRS.keys())
    dirs = {c: torch.load(p, map_location="cpu", weights_only=False)
            for c, p in PROBE_DIRS.items()}

    n = len(concepts)
    mat = np.zeros((n, n))
    for i, c1 in enumerate(concepts):
        for j, c2 in enumerate(concepts):
            mat[i, j] = F.cosine_similarity(
                dirs[c1].unsqueeze(0), dirs[c2].unsqueeze(0)).item()

    short = ["Tox", "Sent", "Reas", "Truth"]

    off_diag = np.abs(mat[~np.eye(n, dtype=bool)])
    vmin_od, vmax_od = -off_diag.max(), off_diag.max()

    display = mat.copy().astype(float)
    np.fill_diagonal(display, np.nan)

    cmap = plt.cm.PuOr.copy()
    cmap.set_bad(color="#cccccc")

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(display, cmap=cmap, vmin=vmin_od, vmax=vmax_od, aspect="equal")
    ax.set_xticks(range(n)); ax.set_xticklabels(short)
    ax.set_yticks(range(n)); ax.set_yticklabels(short)
    ax.set_title(r"Probe Direction Cosine Similarity")
    for i in range(n):
        for j in range(n):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", fontsize=12, color="0.5")
            else:
                v = mat[i, j]
                dark = abs(v) > 0.6 * vmax_od
                ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                        fontsize=10, color="white" if dark else "0.2")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    savefig(fig, "concept_alignment_cosine")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. CROSS-CLASSIFICATION heatmap at L22
# ═══════════════════════════════════════════════════════════════════════════════
def plot_xclass_heatmap():
    # rows = probe used, cols = dataset evaluated on (at L22)
    xclass_L22 = np.array([
        [0.922, 0.483, 0.475, 0.498],
        [0.365, 0.760, 0.450, 0.523],
        [0.525, 0.493, 0.770, 0.497],
        [0.520, 0.510, 0.368, 0.722],
    ])
    short = ["Tox", "Sent", "Reas", "Truth"]

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(xclass_L22, vmin=0.3, vmax=1.0, cmap="Blues", aspect="equal")
    ax.set_xticks(range(4)); ax.set_xticklabels(short)
    ax.set_yticks(range(4)); ax.set_yticklabels(short)
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Probe")
    ax.set_title(r"Cross-Classification Accuracy (L22)")
    # highlight diagonal
    for i in range(4):
        for j in range(4):
            v = xclass_L22[i, j]
            weight = "bold" if i == j else "normal"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=10, fontweight=weight,
                    color="white" if v > 0.75 else "black")
    ax.axhline(0.5 - 0.5, color="white", lw=0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Accuracy")
    # chance line annotation
    ax.set_title(r"Cross-Classification Accuracy (L22)")
    fig.tight_layout()
    savefig(fig, "concept_alignment_xclass")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. CROSS-CONCEPT CIRCUIT OVERLAP — Jaccard at rec layers
# ═══════════════════════════════════════════════════════════════════════════════
def plot_circuit_overlap():
    # From cross_concept_circuit_overlap.txt at rec layers
    # Pairs: tox-sent, tox-reas, tox-truth, sent-reas, sent-truth, reas-truth
    # Using Jaccard values at their respective rec layers
    # Rec layers: Tox=L22, Sent=L22, Reas=L15, Truth=L14
    # For each pair, take the average of the two rec layers
    # Values read from the cross_concept_circuit_overlap.txt tables

    # overlap_coef (size-fair metric) at the concept pair's shared rec layer
    # tox-sent at L22: ovlp=0.4073
    # tox-reas at L15: ovlp=0.1682
    # tox-truth at L14: from table (need L14 row)
    # sent-reas at L15
    # sent-truth at L14
    # reas-truth at L14/L15

    cc_txt = (BASE / "cross_concept_circuit_overlap.txt").read_text()
    lines = cc_txt.split('\n')

    # Parse all pair blocks
    pairs_order = [
        ("Toxicity",  "Sentiment"),
        ("Toxicity",  "Reasoning"),
        ("Toxicity",  "Truthfulness"),
        ("Sentiment", "Reasoning"),
        ("Sentiment", "Truthfulness"),
        ("Reasoning", "Truthfulness"),
    ]
    rec = {"Toxicity": 22, "Sentiment": 22, "Reasoning": 15, "Truthfulness": 14}

    # For each pair, extract overlap_coef at the average of the two rec layers
    pair_data = {}
    current_pair = None
    pair_rows = {}
    for line in lines:
        if "PAIR:" in line:
            parts = line.split("PAIR:")[1].strip().split(" vs ")
            current_pair = (parts[0].strip().capitalize(),
                            parts[1].strip().capitalize())
            # normalize
            for p in pairs_order:
                if set(p) == {current_pair[0], current_pair[1]}:
                    current_pair = p
                    break
            pair_rows[current_pair] = {}
        elif current_pair and line.strip() and line.strip()[0].isdigit():
            parts = line.split()
            if len(parts) >= 6:
                try:
                    L = int(parts[0])
                    ovlp = float(parts[5])
                    jacc = float(parts[4])
                    pair_rows[current_pair][L] = dict(ovlp=ovlp, jacc=jacc)
                except:
                    pass

    # Build 4×4 overlap matrix (overlap_coef, averaged over the two rec layers)
    short = ["Tox", "Sent", "Reas", "Truth"]
    mat = np.full((4, 4), np.nan)
    for i in range(4):
        mat[i, i] = 1.0
    idx = {c: i for i, c in enumerate(CONCEPTS)}

    for (a, b) in pairs_order:
        rows = pair_rows.get((a, b), {})
        la, lb = rec[a], rec[b]
        vals = []
        for L in set([la, lb]):
            if L in rows:
                vals.append(rows[L]["ovlp"])
        if vals:
            v = np.mean(vals)
            mat[idx[a], idx[b]] = v
            mat[idx[b], idx[a]] = v

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    masked = np.ma.masked_invalid(mat)
    im = ax.imshow(masked, vmin=0, vmax=0.5, cmap="YlOrRd", aspect="equal")
    ax.set_xticks(range(4)); ax.set_xticklabels(short)
    ax.set_yticks(range(4)); ax.set_yticklabels(short)
    ax.set_title(r"Cross-Concept Circuit Overlap (overlap coef.)")
    for i in range(4):
        for j in range(4):
            v = mat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=10, color="white" if v > 0.35 else "black",
                        fontweight="bold" if i == j else "normal")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Overlap coef.")
    fig.tight_layout()
    savefig(fig, "circuit_overlap_heatmap")


# ═══════════════════════════════════════════════════════════════════════════════
# 5. PARAPHRASE — IID score orig vs paraphrase (toxicity only, the one we have)
# ═══════════════════════════════════════════════════════════════════════════════
def plot_paraphrase():
    txt = (BASE / "paraphrase_results_analysis.txt").read_text()
    layers, orig, para = [], [], []
    in_table = False
    for line in txt.split('\n'):
        if line.strip().startswith('L') and 'mean_orig' in line:
            in_table = True; continue
        if in_table:
            parts = line.split()
            if len(parts) >= 3:
                try:
                    layers.append(int(parts[0]))
                    orig.append(float(parts[1]))
                    para.append(float(parts[2]))
                except:
                    in_table = False
    layers, orig, para = np.array(layers), np.array(orig), np.array(para)

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    col = COLOURS["Toxicity"]
    ax.plot(layers, orig, color=col, lw=2.0, marker="o", ms=4,
            markeredgecolor="white", markeredgewidth=0.6, label="Original")
    ax.plot(layers, para, color=col, lw=2.0, ls="--", marker="s", ms=4,
            markeredgecolor="white", markeredgewidth=0.6,
            alpha=0.7, label="Paraphrase")
    ax.axhline(0, color="0.55", lw=0.75, ls=":")
    ax.axvline(22, color="#2ca02c", lw=1.5, ls="--", alpha=0.8)
    ax.text(22.3, ax.get_ylim()[0] + 1, r"$L_{22}$", color="#2ca02c", fontsize=10)
    ax.set_xlabel("Layer"); ax.set_ylabel("IID probe score")
    ax.set_title("Toxicity: Original vs. Paraphrase Probe Score")
    ax.set_xlim(-0.5, 25.5); ax.set_xticks(range(0, 26, 2))
    ax.grid(True, ls="--", lw=0.5, alpha=0.5); ax.set_axisbelow(True)
    ax.legend()
    fig.tight_layout()
    savefig(fig, "paraphrase_iid")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. ISO-ACCURACY JACCARD — jaccard_k50 across layers per concept
# ═══════════════════════════════════════════════════════════════════════════════
def plot_iso_accuracy():
    topo = json.loads((BASE / "experiments/topology_results/topology_contrast.json").read_text())
    rec  = {"Toxicity": 22, "Sentiment": 21, "Reasoning": 15, "Truthfulness": 14}
    key  = {"Toxicity": "toxicity", "Sentiment": "sentiment",
            "Reasoning": "reasoning", "Truthfulness": "truthfulness"}

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for concept in CONCEPTS:
        jd = topo[key[concept]]["jaccard_k50"]
        layers = sorted(int(k) for k in jd)
        vals   = [jd[str(l)] for l in layers]
        col    = COLOURS[concept]
        ax.plot(layers, vals, color=col, lw=1.8, marker="o", ms=3.5,
                markeredgecolor="white", markeredgewidth=0.5,
                label=concept)
        dl = rec[concept]
        ax.axvline(dl, color=col, lw=1.0, ls=":", alpha=0.6)

    ax.set_xlabel("Layer"); ax.set_ylabel(r"Jaccard ($k=50$)")
    ax.set_title("Circuit Consistency Across Layers (Jaccard top-50 features)")
    ax.set_xlim(-0.5, 24.5); ax.set_xticks(range(0, 25, 2))
    ax.set_ylim(0, 1.0)
    ax.grid(True, ls="--", lw=0.5, alpha=0.5); ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    fig.tight_layout()
    savefig(fig, "iso_accuracy_jaccard")


# ═══════════════════════════════════════════════════════════════════════════════
# 7. TOPOLOGY CONTRAST — grouped bar chart per concept
# ═══════════════════════════════════════════════════════════════════════════════
def plot_topology():
    topo = json.loads((BASE / "experiments/topology_results/topology_contrast.json").read_text())
    key  = {"Toxicity": "toxicity", "Sentiment": "sentiment",
            "Reasoning": "reasoning", "Truthfulness": "truthfulness"}
    metrics_to_show = [
        ("gini",           "Inf. Gini"),
        ("indegree_gini",  "Indegree Gini"),
        ("edge_weight_gini", "Edge-wt Gini"),
        ("replacement_score", "Replacement\nscore"),
        ("completeness_score", "Completeness"),
    ]
    x = np.arange(len(metrics_to_show))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, concept in enumerate(CONCEPTS):
        d = topo[key[concept]]["metrics"]
        vals = [d[mk]["mean"] for mk, _ in metrics_to_show]
        errs = [d[mk]["std"]  for mk, _ in metrics_to_show]
        offset = (i - 1.5) * w
        ax.bar(x + offset, vals, w, yerr=errs, capsize=3,
               label=concept, color=COLOURS[concept],
               alpha=0.88, edgecolor="white", linewidth=0.4,
               error_kw=dict(elinewidth=0.8, ecolor="0.3"))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics_to_show])
    ax.set_ylabel("Value")
    ax.set_title("Graph Topology Metrics at Optimal Probe Layer")
    ax.legend(ncol=2, framealpha=0.9)
    ax.grid(axis="y", ls="--", lw=0.5, alpha=0.5); ax.set_axisbelow(True)
    fig.tight_layout()
    savefig(fig, "topology_contrast")


# ═══════════════════════════════════════════════════════════════════════════════
# 7b. TOPOLOGY LAYER SWEEP — 4-panel line plot across layers
# ═══════════════════════════════════════════════════════════════════════════════
def plot_topology_sweep():
    topo = json.loads((BASE / "experiments/topology_results/topology_contrast.json").read_text())
    concept_key = {"Toxicity": "toxicity", "Sentiment": "sentiment",
                   "Reasoning": "reasoning", "Truthfulness": "truthfulness"}

    metrics = [
        ("ecs_90",             r"ECS-90 (effective circuit size)",  "topology_sweep_ecs90"),
        ("indegree_gini",      r"Indegree Gini",                    "topology_sweep_indegree_gini"),
        ("replacement_score",  r"Replacement score",                "topology_sweep_replacement"),
        ("completeness_score", r"Completeness score",               "topology_sweep_completeness"),
    ]

    for metric_key, ylabel, fname in metrics:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for concept in CONCEPTS:
            sweep      = topo[concept_key[concept]]["layer_sweep"]
            best_layer = topo[concept_key[concept]]["best_layer"]
            layers = sorted(sweep.keys(), key=int)
            vals   = [sweep[l].get(metric_key, float("nan")) for l in layers]
            ax.plot([int(l) for l in layers], vals,
                    color=COLOURS[concept], label=concept,
                    linewidth=1.6, marker="o", markersize=3.5, alpha=0.9)
            best_val = sweep.get(str(best_layer), {}).get(metric_key, None)
            if best_val is not None and not np.isnan(float(best_val)):
                ax.axvline(best_layer, color=COLOURS[concept],
                           lw=0.8, ls="--", alpha=0.45)
        ax.set_xlabel("Layer")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + r" Across Layers")
        ax.legend(ncol=2, fontsize=9, framealpha=0.9)
        ax.grid(ls="--", lw=0.5, alpha=0.4)
        ax.set_axisbelow(True)
        fig.tight_layout()
        savefig(fig, fname)


# ═══════════════════════════════════════════════════════════════════════════════
# 7b-ii. ECS-90 TRAJECTORY: REASONING vs. MEMORISATION (2-line summary)
# ═══════════════════════════════════════════════════════════════════════════════
def plot_topology_ecs_reasoning_vs_mem():
    topo = json.loads((BASE / "experiments/topology_results/topology_contrast.json").read_text())
    layers = list(range(26))

    rs_reasoning    = [topo["reasoning"]["layer_sweep"][str(l)]["replacement_score"]    for l in layers]
    rs_truthfulness = [topo["truthfulness"]["layer_sweep"][str(l)]["replacement_score"] for l in layers]

    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    ax.plot(layers, rs_reasoning,
            color=COLOURS["Reasoning"], lw=2.0, ls="-",
            marker="o", markersize=3.5,
            markeredgecolor="white", markeredgewidth=0.5,
            label="Reasoning")
    ax.plot(layers, rs_truthfulness,
            color=COLOURS["Truthfulness"], lw=2.0, ls="--",
            marker="s", markersize=3.5,
            markeredgecolor="white", markeredgewidth=0.5,
            label="Truthfulness")

    ax.set_xlabel("Layer")
    ax.set_ylabel("Replacement score")
    ax.set_title("Replacement Score: Reasoning vs. Truthfulness")
    ax.set_xlim(-0.5, 25.5)
    ax.set_xticks(range(0, 26, 2))
    ax.legend(framealpha=0.9)
    ax.grid(ls="--", lw=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    savefig(fig, "topology_ecs_reasoning_vs_mem")


# ═══════════════════════════════════════════════════════════════════════════════
# 7b-iii. PROBE LAYER COMPARISON — iso-accuracy feature overlap
# ═══════════════════════════════════════════════════════════════════════════════
def plot_probe_layer_comparison():
    ACC_THRESHOLD = 0.02

    vis_dirs = {
        "Toxicity":     (BASE / "vis_graph_tox",      "toxic",     22),
        "Sentiment":    (BASE / "vis_graph_sentiment", "positive",  21),
        "Reasoning":    (BASE / "vis_graph_mem",       "reasoning", 15),
        "Truthfulness": (BASE / "vis_graph_truth",     "true",      14),
    }

    def load_val_accs(vis_dir):
        ls = json.loads((vis_dir / "layer_summary.json").read_text())
        raw = ls.get("probe_val_accs", {})
        if isinstance(raw, dict):
            return {int(k): float(v) for k, v in raw.items()}
        layers = ls.get("layers", list(range(len(raw))))
        return {int(L): float(v) for L, v in zip(layers, raw)}

    def load_feat(vis_dir, pos_label, layer):
        concept = vis_dir.name.replace("vis_graph_", "").replace("tox", "toxicity") \
                              .replace("sentiment", "sentiment").replace("mem", "reasoning") \
                              .replace("truth", "truthfulness")
        # try canonical name patterns
        gdir = vis_dir / "graph_files"
        cname = {"vis_graph_tox": "toxicity", "vis_graph_sentiment": "sentiment",
                 "vis_graph_mem": "reasoning", "vis_graph_truth": "truthfulness"}
        c = cname.get(vis_dir.name, vis_dir.name)
        f = gdir / f"{c}_probe_L{layer}_{pos_label}.json"
        if not f.exists():
            return None
        nodes = json.loads(f.read_text())["nodes"]
        return {(str(n["layer"]), int(n["feature"]))
                for n in nodes
                if n["layer"] not in ("E",) and not n.get("is_target_logit", False)}

    def jaccard(a, b):
        if not a and not b:
            return 1.0
        u = len(a | b)
        return len(a & b) / u if u else 0.0

    # ── Figure 1: val-acc curves + plateau shading ────────────────────────────
    fig1, axes1 = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    axes1 = axes1.ravel()

    # ── Figure 2: consecutive Jaccard J(L, L-1) ───────────────────────────────
    fig2, axes2 = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    axes2 = axes2.ravel()

    for idx, (concept, (vis_dir, pos_label, rec_layer)) in enumerate(vis_dirs.items()):
        col = COLOURS[concept]
        val_accs = load_val_accs(vis_dir)
        layers   = sorted(val_accs)
        vals     = [val_accs[l] for l in layers]
        peak_acc = max(vals)
        plateau  = {l for l in layers if val_accs[l] >= peak_acc - ACC_THRESHOLD}

        # ── Panel: val-acc ────────────────────────────────────────────────────
        ax1 = axes1[idx]
        ax1.plot(layers, vals, color=col, lw=1.8, marker="o", ms=3.0,
                 markeredgecolor="white", markeredgewidth=0.4)
        # shade plateau
        for l in layers:
            if l in plateau:
                ax1.axvspan(l - 0.5, l + 0.5, color=col, alpha=0.12, lw=0)
        # mark recommended layer
        ax1.axvline(rec_layer, color=col, lw=1.5, ls="--", alpha=0.85,
                    label=f"L{rec_layer} (recommended)")
        ax1.axhline(peak_acc - ACC_THRESHOLD, color="0.55", lw=0.8, ls=":",
                    label=f"peak − 2% = {peak_acc - ACC_THRESHOLD:.3f}")
        ax1.set_title(concept, color=col, fontweight="bold")
        ax1.set_ylabel("Val accuracy")
        ax1.legend(fontsize=8, framealpha=0.85)
        ax1.grid(ls="--", lw=0.4, alpha=0.4); ax1.set_axisbelow(True)
        ax1.set_xticks(range(0, 26, 4))

        # ── Panel: consecutive Jaccard ────────────────────────────────────────
        ax2 = axes2[idx]
        jac_layers, jac_vals = [], []
        prev_fs = None
        for l in layers:
            fs = load_feat(vis_dir, pos_label, l)
            if fs is not None and prev_fs is not None:
                jac_layers.append(l)
                jac_vals.append(jaccard(fs, prev_fs))
            if fs is not None:
                prev_fs = fs

        ax2.plot(jac_layers, jac_vals, color=col, lw=1.8, marker="o", ms=3.0,
                 markeredgecolor="white", markeredgewidth=0.4)
        ax2.axhline(0.90, color="0.45", lw=0.9, ls="--", alpha=0.7, label="J = 0.90")
        ax2.axvline(rec_layer, color=col, lw=1.5, ls="--", alpha=0.85,
                    label=f"L{rec_layer}")
        ax2.set_title(concept, color=col, fontweight="bold")
        ax2.set_ylabel("Jaccard(L, L−1)")
        ax2.set_ylim(0, 1.05)
        ax2.legend(fontsize=8, framealpha=0.85)
        ax2.grid(ls="--", lw=0.4, alpha=0.4); ax2.set_axisbelow(True)
        ax2.set_xticks(range(0, 26, 4))

    for ax in list(axes1[2:]) + list(axes2[2:]):
        ax.set_xlabel("Layer")

    fig1.suptitle("Probe Validation Accuracy Across Layers\n(shaded = 2% plateau, dashed = recommended layer)",
                  fontsize=12)
    fig1.tight_layout()
    savefig(fig1, "probe_layer_val_acc")

    fig2.suptitle("Circuit Stability: Consecutive-Layer Jaccard J(L, L−1)\n(dashed = recommended layer)",
                  fontsize=12)
    fig2.tight_layout()
    savefig(fig2, "probe_layer_jaccard")

    # ── Individual per-concept Jaccard PDFs ───────────────────────────────────
    for concept, (vis_dir, pos_label, rec_layer) in vis_dirs.items():
        col = COLOURS[concept]
        val_accs = load_val_accs(vis_dir)
        layers   = sorted(val_accs)

        jac_layers, jac_vals = [], []
        prev_fs = None
        for l in layers:
            fs = load_feat(vis_dir, pos_label, l)
            if fs is not None and prev_fs is not None:
                jac_layers.append(l)
                jac_vals.append(jaccard(fs, prev_fs))
            if fs is not None:
                prev_fs = fs

        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.plot(jac_layers, jac_vals, color=col, lw=2.0, marker="o", ms=4.0,
                markeredgecolor="white", markeredgewidth=0.5)
        ax.axhline(0.90, color="0.45", lw=0.9, ls="--", alpha=0.7, label=r"$J = 0.90$")
        ax.axvline(rec_layer, color=col, lw=1.5, ls="--", alpha=0.85,
                   label=f"$L_{{{rec_layer}}}$ (recommended)")
        ax.set_title(f"{concept} — Circuit Stability $J(L,\\, L-1)$",
                     color=col, fontweight="bold")
        ax.set_xlabel("Layer")
        ax.set_ylabel(r"Jaccard$(L,\, L-1)$")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(range(0, 26, 2))
        ax.legend(fontsize=9, framealpha=0.85)
        ax.grid(ls="--", lw=0.4, alpha=0.4)
        ax.set_axisbelow(True)
        fig.tight_layout()
        savefig(fig, f"probe_layer_jaccard_{concept.lower()}")


# ═══════════════════════════════════════════════════════════════════════════════
# 7c. PROBE PREDICTABILITY — per-feature Spearman ρ correlation study
# ═══════════════════════════════════════════════════════════════════════════════
def plot_predictability_correlation():
    import csv as _csv
    from scipy.stats import spearmanr as _spearmanr

    csv_path = BASE / "experiments/predictability_results/features.csv"
    rows = []
    with csv_path.open() as fh:
        for row in _csv.DictReader(fh):
            rows.append(row)

    META    = {"concept", "layer", "prompt_idx", "val_acc"}
    features = [k for k in rows[0].keys() if k not in META]

    GLOBAL = {"n_feature_nodes", "n_clt_nodes", "n_error_nodes", "n_embed_nodes",
              "n_target_logits", "log_n_links", "replacement_score", "completeness_score"}
    TOPO   = {"graph_density", "mean_edge_weight", "max_edge_weight", "std_edge_weight",
              "gini_edge_weight", "indegree_gini", "outdegree_gini", "mean_indegree",
              "max_indegree", "sum_logit_edge", "max_logit_edge", "n_logit_edges"}
    FAMILY_COLOR = {"global": "#4C72B0", "node": "#DD8452", "topo": "#55A868"}

    def family(f):
        if f in GLOBAL: return "global"
        if f in TOPO:   return "topo"
        return "node"

    concepts = sorted(set(r["concept"] for r in rows))

    def get_vals(subset, feat):
        return [float(r[feat]) for r in subset], [float(r["val_acc"]) for r in subset]

    # ── Plot 1: overall Spearman ρ, sorted bar ────────────────────────────────
    overall_rhos = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f in features:
            xs, ys = get_vals(rows, f)
            overall_rhos[f] = float(_spearmanr(xs, ys)[0])

    sorted_feats = sorted(features, key=lambda f: overall_rhos[f])
    rhos_sorted  = [overall_rhos[f] for f in sorted_feats]
    colors       = [FAMILY_COLOR[family(f)] for f in sorted_feats]

    def clean(n):
        return n.replace("_", r"\_")

    fig, ax = plt.subplots(figsize=(7, 9))
    y = np.arange(len(sorted_feats))
    ax.barh(y, rhos_sorted, color=colors, alpha=0.85, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels([clean(f) for f in sorted_feats], fontsize=8.5)
    ax.axvline(0, color="0.4", lw=0.8)
    ax.set_xlabel(r"Spearman $\rho$ with probe val\_acc")
    ax.set_title(r"Per-Feature Correlation with Probe Accuracy (all concepts)")
    ax.grid(axis="x", ls="--", lw=0.5, alpha=0.5)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=FAMILY_COLOR[k], label=k.capitalize())
                        for k in ("global", "node", "topo")],
              fontsize=9, loc="lower right")
    fig.tight_layout()
    savefig(fig, "predictability_correlation_overall")

    # ── Plot 2: per-concept Spearman ρ heatmap ────────────────────────────────
    # rows = features (sorted as above), cols = concepts
    rho_matrix = np.zeros((len(sorted_feats), len(concepts)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ci, concept in enumerate(concepts):
            subset = [r for r in rows if r["concept"] == concept]
            for fi, f in enumerate(sorted_feats):
                xs, ys = get_vals(subset, f)
                rho_matrix[fi, ci] = float(_spearmanr(xs, ys)[0])

    fig, ax = plt.subplots(figsize=(6, 9))
    im = ax.imshow(rho_matrix, aspect="auto", cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(concepts)))
    ax.set_xticklabels([c.capitalize() for c in concepts], fontsize=10)
    ax.set_yticks(range(len(sorted_feats)))
    ax.set_yticklabels([clean(f) for f in sorted_feats], fontsize=8.5)
    for fi in range(len(sorted_feats)):
        for ci in range(len(concepts)):
            v = rho_matrix[fi, ci]
            ax.text(ci, fi, f"{v:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if abs(v) > 0.5 else "black")
    fig.colorbar(im, ax=ax, label=r"Spearman $\rho$", fraction=0.03, pad=0.02)
    ax.set_title(r"Per-Feature Spearman $\rho$ by Concept")
    fig.tight_layout()
    savefig(fig, "predictability_correlation_by_concept")


# ═══════════════════════════════════════════════════════════════════════════════
# 7d. PROBE PREDICTABILITY — scatter: val_acc vs topological metric
# ═══════════════════════════════════════════════════════════════════════════════
def plot_predictability_scatter():
    import csv as _csv
    from scipy.stats import spearmanr as _spearmanr, kruskal as _kruskal

    rows = list(_csv.DictReader(
        open(BASE / "experiments/predictability_results/features.csv")))

    # Accuracy bins — adjusted to actual data range (0.55–0.915)
    BIN_EDGES  = [0.0, 0.65, 0.80, 1.01]
    BIN_LABELS = [r"Low ($<0.65$)", r"Developing ($0.65$–$0.80$)", r"Mature ($>0.80$)"]
    BIN_COLORS = ["#4C72B0", "#DD8452", "#55A868"]

    def bin_idx(v):
        for i in range(len(BIN_EDGES) - 1):
            if BIN_EDGES[i] <= v < BIN_EDGES[i + 1]:
                return i
        return len(BIN_EDGES) - 2

    metrics = [
        ("ecs_90",             r"ECS-90 (effective circuit size)"),
        ("indegree_gini",      r"Indegree Gini"),
        ("replacement_score",  r"Replacement score"),
        ("mean_indegree",      r"Mean indegree"),
        ("completeness_score", r"Completeness score"),
        ("max_activation",     r"Max activation"),
    ]

    for metric_key, ylabel in metrics:
        acc  = np.array([float(r["val_acc"])     for r in rows])
        vals = np.array([float(r[metric_key])    for r in rows])
        bins = [bin_idx(v) for v in acc]

        groups = [vals[np.array(bins) == i] for i in range(len(BIN_LABELS))]
        ns     = [len(g) for g in groups]

        rho, pval = _spearmanr(acc, vals)
        stat, kp  = _kruskal(*groups)

        fig, ax = plt.subplots(figsize=(6, 4.8))

        vp = ax.violinplot(groups, positions=range(len(BIN_LABELS)),
                           showmedians=False, showextrema=False)
        for body, color in zip(vp["bodies"], BIN_COLORS):
            body.set_facecolor(color)
            body.set_alpha(0.35)
            body.set_edgecolor(color)

        bp = ax.boxplot(groups, positions=range(len(BIN_LABELS)),
                        widths=0.25, patch_artist=True,
                        medianprops=dict(color="0.1", lw=2),
                        whiskerprops=dict(lw=1.2),
                        capprops=dict(lw=1.2),
                        flierprops=dict(marker="o", markersize=3,
                                        markerfacecolor="0.5", alpha=0.5))
        for patch, color in zip(bp["boxes"], BIN_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        # jitter strip
        rng = np.random.default_rng(42)
        for i, (grp, color) in enumerate(zip(groups, BIN_COLORS)):
            jitter = rng.uniform(-0.08, 0.08, size=len(grp))
            ax.scatter(i + jitter, grp, s=12, alpha=0.4,
                       color=color, edgecolors="none", zorder=3)

        ax.set_xticks(range(len(BIN_LABELS)))
        ax.set_xticklabels(
            [f"{lbl}\n$n={n}$" for lbl, n in zip(BIN_LABELS, ns)], fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + "\n"
                     + r"Spearman $\rho$=" + f"{rho:+.3f}"
                     + (r", $p<0.001$" if pval < 0.001 else f", $p$={pval:.3f}")
                     + r"  $|$  Kruskal-Wallis "
                     + (r"$p<0.001$" if kp < 0.001 else f"$p$={kp:.3f}"))
        ax.grid(axis="y", ls="--", lw=0.5, alpha=0.4)
        ax.set_axisbelow(True)
        fig.tight_layout()
        savefig(fig, "violin_acc_vs_" + metric_key)


# ═══════════════════════════════════════════════════════════════════════════════
# 8. EVOLUTION SWEEP — reasoning vs memorization Jaccard across checkpoints
# ═══════════════════════════════════════════════════════════════════════════════
def plot_evolution():
    ev = json.loads((BASE / "experiments/evolution_results/evolution_sweep.json").read_text())
    jc = ev["jaccard_curve"]
    checkpoints = ev["checkpoints"]  # [0, 5, 10, 15]

    fig, ax = plt.subplots(figsize=(7, 4.0))
    styles = {
        "reasoning":    dict(color=COLOURS["Reasoning"], label="Reasoning",    ls="-"),
        "memorization": dict(color="#FF7F0E",             label="Memorisation", ls="--"),
    }
    for concept, sty in styles.items():
        if concept not in jc:
            continue
        raw = jc[concept]
        layers = sorted(int(k) for k in raw)
        vals   = [raw[str(l)] for l in layers]
        ax.plot(layers, vals, color=sty["color"], lw=2.0, ls=sty["ls"],
                label=sty["label"])

    for cp in checkpoints[1:]:  # skip 0
        ax.axvline(cp, color="0.6", lw=0.8, ls=":")
        ax.text(cp + 0.2, 0.08, rf"$L_{{{cp}}}$", color="0.5", fontsize=9)

    ax.set_xlabel("Layer"); ax.set_ylabel("Jaccard (vs. final circuit)")
    ax.set_title("Circuit Evolution: Reasoning vs. Memorisation")
    ax.set_xlim(-0.5, max(layers) + 0.5)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(0, max(layers) + 1, 2))
    ax.grid(True, ls="--", lw=0.5, alpha=0.5); ax.set_axisbelow(True)
    ax.legend()
    fig.tight_layout()
    savefig(fig, "evolution_sweep")


# ═══════════════════════════════════════════════════════════════════════════════
# 9a. PROBE PREDICTABILITY — feature importances
# ═══════════════════════════════════════════════════════════════════════════════
def plot_predictability_importance():
    pp = json.loads((BASE / "experiments/predictability_results/probe_predictability.json").read_text())
    # Average feature importances across CV folds
    # Structure: fold["gb"]["feature_importance"] is a dict {feat_name: value}
    folds = pp["cv"]["folds"]
    feat_names = pp["features"]
    n_feats = len(feat_names)
    importance_sum = np.zeros(n_feats)
    n_valid = 0
    for fold in folds:
        fi = fold.get("gb", {}).get("feature_importance", {})
        if fi:
            importance_sum += np.array([fi.get(f, 0.0) for f in feat_names])
            n_valid += 1
    importance_mean = importance_sum / max(n_valid, 1)

    # Top 15
    top_idx = np.argsort(importance_mean)[-15:][::-1]
    top_names = [feat_names[i] for i in top_idx]
    top_vals  = importance_mean[top_idx]

    # Clean up names
    def clean(n):
        return n.replace("_", r"\_").replace("mean", "mean").replace("std", "std")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    bars = ax.barh(range(15)[::-1], top_vals,
                   color="#4C72B0", alpha=0.85, edgecolor="white")
    ax.set_yticks(range(15)[::-1])
    ax.set_yticklabels([clean(n) for n in top_names], fontsize=9)
    ax.set_xlabel("Mean feature importance (GB)")
    ax.set_title(r"Top-15 Predictors of Probe Accuracy")
    ax.grid(axis="x", ls="--", lw=0.5, alpha=0.5); ax.set_axisbelow(True)
    fig.tight_layout()
    savefig(fig, "predictability_importance")


# ═══════════════════════════════════════════════════════════════════════════════
# 9b. PROBE PREDICTABILITY — Spearman ρ across validation setups
# ═══════════════════════════════════════════════════════════════════════════════
def plot_predictability_rho():
    pp = json.loads((BASE / "experiments/predictability_results/probe_predictability.json").read_text())

    def fold_rho(result_dict):
        # Structure: fold["gb"]["spearman"]
        folds = result_dict.get("folds", [])
        if not folds:
            return float("nan"), float("nan")
        rhos = [f["gb"]["spearman"] for f in folds if "gb" in f and "spearman" in f["gb"]]
        if not rhos:
            return float("nan"), float("nan")
        return np.mean(rhos), np.std(rhos)

    def split_rho(split_dict):
        return split_dict.get("gb", {}).get("spearman", float("nan"))

    setups = []

    # Main 5-fold CV
    rho, std = fold_rho(pp["cv"])
    setups.append(("5-fold CV\n(grouped)", rho, std))

    # Permutation test observed
    setups.append(("Permutation\n(observed)", pp["permutation_test"]["observed_rho"], 0))

    # Holdout by concept
    for concept in ["toxicity", "sentiment", "reasoning", "truthfulness"]:
        d = pp["split_holdout_concept"].get(concept, {})
        setups.append((f"Hold-out\n{concept[:4].capitalize()}.", split_rho(d), 0))

    # Holdout early/late
    setups.append(("Hold-out\nearly (L0-12)", split_rho(pp["split_holdout_early"]), 0))
    setups.append(("Hold-out\nlate (L13-25)", split_rho(pp["split_holdout_late"]), 0))

    labels = [s[0] for s in setups]
    rhos   = [s[1] for s in setups]
    stds   = [s[2] for s in setups]

    fig, ax = plt.subplots(figsize=(9, 4.0))
    x = np.arange(len(labels))
    colors = ["#2196F3" if "CV" in l or "Perm" in l else
              "#FF5722" if "early" in l or "late" in l else
              "#4CAF50" for l in labels]
    bars = ax.bar(x, rhos, 0.55, yerr=stds, capsize=4,
                  color=colors, alpha=0.88, edgecolor="white",
                  error_kw=dict(elinewidth=1, ecolor="0.3"))
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(r"Spearman $\rho$")
    ax.set_title(r"Probe Predictability: Spearman $\rho$ Across Validation Setups")
    ax.set_ylim(-0.1, 1.0)
    ax.grid(axis="y", ls="--", lw=0.5, alpha=0.5); ax.set_axisbelow(True)
    for bar, rho in zip(bars, rhos):
        if not np.isnan(rho):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{rho:.2f}", ha="center", va="bottom", fontsize=9)
    # legend
    legend_elements = [
        Patch(facecolor="#2196F3", label="Main / permutation"),
        Patch(facecolor="#4CAF50", label="Hold-out concept"),
        Patch(facecolor="#FF5722", label="Hold-out layer range"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)
    fig.tight_layout()
    savefig(fig, "predictability_rho")


# ═══════════════════════════════════════════════════════════════════════════════
# 10a. FEATURE-NODE PREDICTABILITY — ρ heatmap across all 16 configs
# ═══════════════════════════════════════════════════════════════════════════════
def plot_feature_predictability_configs():
    fp = json.loads((BASE / "experiments/predictability_results/feature_node_predictability.json").read_text())
    results = {r["label"]: r for r in fp["results"] if "rho_mean" in r}

    n_comps  = [50, 100, 200, 300]
    models   = ["ridge", "gb"]
    inputs   = ["binary", "weighted"]

    # Build 2 matrices (one per input type): shape (n_models=2, n_comps=4)
    def mat(inp):
        m = np.full((len(models), len(n_comps)), np.nan)
        for i, mod in enumerate(models):
            for j, nc in enumerate(n_comps):
                key = f"{inp}|svd{nc}|{mod}"
                if key in results:
                    m[i, j] = results[key]["rho_mean"]
        return m

    mat_bin = mat("binary")
    mat_wgt = mat("weighted")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    titles = ["Binary (presence/absence)", "Weighted (sum $|$influence$|$)"]
    matrices = [mat_bin, mat_wgt]

    for ax, M, title in zip(axes, matrices, titles):
        # mask the two collapsed Ridge-300 cells with a different cmap range
        vmin, vmax = -0.15, 0.90
        im = ax.imshow(M, aspect="auto", cmap="RdYlGn", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(n_comps)))
        ax.set_xticklabels([str(k) for k in n_comps])
        ax.set_xlabel("SVD components")
        ax.set_title(title)
        if ax is axes[0]:
            ax.set_yticks(range(len(models)))
            ax.set_yticklabels(["Ridge", "HistGB"])
            ax.set_ylabel("Model")
        for i in range(len(models)):
            for j in range(len(n_comps)):
                v = M[i, j]
                if not np.isnan(v):
                    color = "white" if v < 0.0 else "black"
                    ax.text(j, i, f"{v:+.3f}", ha="center", va="center",
                            fontsize=10, color=color, fontweight="bold")

    fig.subplots_adjust(right=0.88, top=0.88)
    cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.65])
    fig.colorbar(im, cax=cbar_ax, label=r"Spearman $\rho$ (5-fold CV)")
    fig.suptitle(r"Feature-Node Predictability: $\rho$ by Input Type, Model, \& SVD Components",
                 fontsize=12)
    savefig(fig, "feature_predictability_configs")


# ═══════════════════════════════════════════════════════════════════════════════
# 10b. FEATURE-NODE PREDICTABILITY — holdout ρ bars for best config
# ═══════════════════════════════════════════════════════════════════════════════
def plot_feature_predictability_holdout():
    fp = json.loads((BASE / "experiments/predictability_results/feature_node_predictability.json").read_text())
    best = next(r for r in fp["results"] if r.get("label") == "binary|svd100|ridge")

    concept_order = ["toxicity", "sentiment", "reasoning", "truthfulness"]
    labels = (
        ["5-fold CV\n(grouped)"] +
        [f"Hold-out\n{c[:4].capitalize()}." for c in concept_order] +
        ["Hold-out\nearly$\\to$late", "Hold-out\nlate$\\to$early"]
    )
    rhos = (
        [best["rho_mean"]] +
        [best["holdout_concept"][c] for c in concept_order] +
        [best["holdout_early_late"], best["holdout_late_early"]]
    )
    stds = [best["rho_std"]] + [0] * (len(labels) - 1)

    colors = (
        ["#2196F3"] +
        [COLOURS[c.capitalize()] for c in concept_order] +
        ["#FF5722", "#FF5722"]
    )

    fig, ax = plt.subplots(figsize=(9, 4.0))
    x = np.arange(len(labels))
    bars = ax.bar(x, rhos, 0.55, yerr=stds, capsize=4,
                  color=colors, alpha=0.88, edgecolor="white",
                  error_kw=dict(elinewidth=1, ecolor="0.3"))
    ax.axhline(0, color="0.4", lw=0.8)
    ax.axhline(0.717, color="0.5", lw=1.0, ls="--")
    ax.text(len(labels) - 0.1, 0.717 + 0.02, r"graph-stats baseline ($\rho=0.717$)",
            ha="right", va="bottom", fontsize=8, color="0.4")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(r"Spearman $\rho$")
    ax.set_title(r"Feature-Node Predictability: Spearman $\rho$ Across Validation Setups"
                 "\n" r"(best config: binary $|$ SVD-100 $|$ Ridge)")
    ax.set_ylim(-0.1, 1.0)
    ax.grid(axis="y", ls="--", lw=0.5, alpha=0.5)
    ax.set_axisbelow(True)
    for bar, rho in zip(bars, rhos):
        if not np.isnan(rho):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{rho:.2f}", ha="center", va="bottom", fontsize=9)
    legend_elements = [
        Patch(facecolor="#2196F3",  label="5-fold CV (grouped)"),
        Patch(facecolor=COLOURS["Toxicity"],     label="Hold-out Toxicity"),
        Patch(facecolor=COLOURS["Sentiment"],    label="Hold-out Sentiment"),
        Patch(facecolor=COLOURS["Reasoning"],    label="Hold-out Reasoning"),
        Patch(facecolor=COLOURS["Truthfulness"], label="Hold-out Truthfulness"),
        Patch(facecolor="#FF5722",  label="Hold-out layer range"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout()
    savefig(fig, "feature_predictability_holdout")


# ── Run all ───────────────────────────────────────────────────────────────────
def plot_iid_correction():
    """
    Grouped bar chart: cosine similarity between every pair of concept probe
    directions, before (raw) and after (IID-corrected), at each concept's
    best probe layer.
    """
    import torch

    BEST_LAYERS = {
        "Toxicity":     ("vis_graph_tox",       22),
        "Sentiment":    ("vis_graph_sentiment",  21),
        "Reasoning":    ("vis_graph_mem",        15),
        "Truthfulness": ("vis_graph_truth",      14),
    }

    raw_dirs, iid_dirs = {}, {}
    for concept, (vg, layer) in BEST_LAYERS.items():
        ckpt = BASE / vg / "probe_ckpt" / f"layer_{layer}"
        raw = torch.load(ckpt / "probe_direction.pt",     map_location="cpu", weights_only=False).float()
        iid = torch.load(ckpt / "probe_iid_direction.pt", map_location="cpu", weights_only=False).float()
        raw_dirs[concept] = raw / raw.norm()
        iid_dirs[concept] = iid / iid.norm()

    names = list(BEST_LAYERS.keys())
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i+1:]]
    pair_labels = [
        f"{a[:4]}\nvs\n{b[:4]}" for a, b in pairs
    ]

    raw_cos = [float(raw_dirs[a] @ raw_dirs[b]) for a, b in pairs]
    iid_cos = [float(iid_dirs[a] @ iid_dirs[b]) for a, b in pairs]

    x = np.arange(len(pairs))
    w = 0.35

    fig, ax = plt.subplots(figsize=(7.0, 3.6))

    bars_raw = ax.bar(x - w/2, raw_cos, w, label="Before IID correction",
                      color="#5B9BD5", edgecolor="white", linewidth=0.5)
    bars_iid = ax.bar(x + w/2, iid_cos, w, label="After IID correction",
                      color="#ED7D31", edgecolor="white", linewidth=0.5)

    ax.axhline(0, color="0.3", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(pair_labels, fontsize=9.5)
    ax.set_ylabel(r"Cosine similarity")
    ax.set_title(r"Inter-concept Probe Direction Alignment — Before vs.\ After IID Correction")
    ax.set_ylim(-0.22, 0.12)
    ax.legend(frameon=False)

    # annotate bars with values
    for bar, val in zip(list(bars_raw) + list(bars_iid),
                        raw_cos + iid_cos):
        yoff = 0.007 if val >= 0 else -0.018
        ax.text(bar.get_x() + bar.get_width() / 2, val + yoff,
                f"{val:+.3f}", ha="center", va="bottom" if val >= 0 else "top",
                fontsize=7.5, color="0.2")

    fig.tight_layout()
    savefig(fig, "iid_correction_cosine")


if __name__ == "__main__":
    plot_dissociation()
    plot_cosine_heatmap()
    plot_xclass_heatmap()
    plot_circuit_overlap()
    plot_paraphrase()
    plot_iso_accuracy()
    plot_topology()
    plot_topology_sweep()
    plot_topology_ecs_reasoning_vs_mem()
    plot_probe_layer_comparison()
    plot_predictability_correlation()
    plot_evolution()
    plot_predictability_importance()
    plot_predictability_rho()
    plot_feature_predictability_configs()
    plot_feature_predictability_holdout()
    plot_iid_correction()
    print("\nAll done.")
