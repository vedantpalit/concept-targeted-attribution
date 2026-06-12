"""
Plot RQ2 experimental results from vis_graph/*.json.

Produces four figures saved to --out_dir:
  1. belief_curve.png       — per-layer mean probe score (true vs false)
  2. token_importance.png   — graph-based token attribution
  3. token_ablation.png     — causal ablation importance (true vs false prompt)
  4. graph_analysis.png     — feature layer distribution + faithfulness scatter

Usage:
    python experiments/plot_results.py --vis_dir vis_graph --out_dir vis_graph/plots
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
matplotlib.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Liberation Serif", "Times New Roman", "Times", "DejaVu Serif"],
    "axes.grid":          True,
    "grid.linestyle":     "--",
    "grid.alpha":         0.5,
    "figure.dpi":         200,
    "savefig.dpi":        200,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
})

BLUE   = "#2563EB"
RED    = "#DC2626"
GREEN  = "#16A34A"
ORANGE = "#EA580C"
GRAY   = "#6B7280"


# ---------------------------------------------------------------------------
# Figure 1: Belief curve
# ---------------------------------------------------------------------------
def plot_belief_curve(data: dict, out_path: Path) -> None:
    layers      = data["layers"]
    true_scores = data["mean_true_score"]
    false_scores= data["mean_false_score"]
    decision    = data["decision_layer"]

    fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.plot(layers, true_scores,  color=BLUE,  linewidth=2,   marker="o", markersize=4, label="True prompts")
    ax.plot(layers, false_scores, color=RED,   linewidth=2,   marker="s", markersize=4, label="False prompts")
    ax.axhline(0, color=GRAY, linewidth=1, linestyle=":")
    ax.axvline(decision, color=GREEN, linewidth=1.5, linestyle="--",
               label=f"Decision layer {decision}")

    # shade per-prompt range
    if "per_prompt_true" in data and "per_prompt_false" in data:
        ppt = data["per_prompt_true"]
        ppf = data["per_prompt_false"]
        true_min  = [min(ppt[str(l)]) for l in layers if str(l) in ppt]
        true_max  = [max(ppt[str(l)]) for l in layers if str(l) in ppt]
        false_min = [min(ppf[str(l)]) for l in layers if str(l) in ppf]
        false_max = [max(ppf[str(l)]) for l in layers if str(l) in ppf]
        shaded_layers = [l for l in layers if str(l) in ppt]
        ax.fill_between(shaded_layers, true_min,  true_max,  color=BLUE, alpha=0.12)
        ax.fill_between(shaded_layers, false_min, false_max, color=RED,  alpha=0.12)

    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("Probe score (centered)", fontsize=12)
    ax.set_title("Belief Curve: Probe Score by Layer", fontsize=14, fontweight="bold")
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 2: Token importance (graph-based)
# ---------------------------------------------------------------------------
def plot_token_importance(data: dict, out_path: Path) -> None:
    tokens  = data["tokens"]
    imp     = data["importance_norm"]
    top_idx = data["top_token_idx"]

    colors = [ORANGE if i == top_idx else BLUE for i in range(len(tokens))]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(tokens, imp, color=colors, edgecolor="white", linewidth=0.5)

    for bar, val in zip(bars, imp):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Token", fontsize=12)
    ax.set_ylabel("Normalized importance", fontsize=12)
    ax.set_title("Token Importance (Graph-Based Attribution)", fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(imp) * 1.18)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=ORANGE, label=f"Top token: '{data['top_token']}'"),
        Patch(facecolor=BLUE,   label="Other tokens"),
    ]
    ax.legend(handles=legend_elements, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 3: Causal token ablation (true + false side by side)
# ---------------------------------------------------------------------------
def plot_token_ablation(
    data_true: dict,
    data_false: dict | None,
    out_path: Path,
) -> None:
    tokens_true  = data_true["tokens"]
    imp_true     = data_true["causal_importance"]
    top_true     = data_true["top_token_idx"]

    if data_false:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=False)
    else:
        fig, axes = plt.subplots(1, 1, figsize=(7, 4.5))
        axes = [axes]

    def _draw(ax, tokens, imp, top_idx, title):
        colors = []
        for i, v in enumerate(imp):
            if i == top_idx:
                colors.append(ORANGE)
            elif v >= 0:
                colors.append(BLUE)
            else:
                colors.append(RED)

        bars = ax.bar(tokens, imp, color=colors, edgecolor="white", linewidth=0.5)
        ax.axhline(0, color=GRAY, linewidth=1, linestyle=":")

        for bar, val in zip(bars, imp):
            yoff = 0.5 if val >= 0 else -2.0
            ax.text(bar.get_x() + bar.get_width() / 2,
                    val + yoff,
                    f"{val:+.1f}", ha="center", va="bottom", fontsize=8)

        ax.set_xlabel("Token", fontsize=11)
        ax.set_ylabel("Causal importance (probe score drop)", fontsize=10)
        ax.set_title(title, fontsize=12, fontweight="bold")

        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=ORANGE, label=f"Top token: '{tokens[top_idx]}'"),
            Patch(facecolor=BLUE,   label="Positive effect"),
            Patch(facecolor=RED,    label="Negative effect"),
        ]
        ax.legend(handles=legend_elements, fontsize=9)

    _draw(axes[0], tokens_true, imp_true, top_true, "Causal Ablation — True Prompt")

    if data_false:
        tokens_false = data_false["tokens"]
        imp_false    = data_false["causal_importance"]
        top_false    = data_false["top_token_idx"]
        _draw(axes[1], tokens_false, imp_false, top_false, "Causal Ablation — False Prompt")

    fig.suptitle("Token Causal Ablation", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 4: Graph analysis (feature layer dist + faithfulness scatter)
# ---------------------------------------------------------------------------
def plot_graph_analysis(data: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # --- Left: feature count per layer ---
    ax = axes[0]
    layer_dist = data.get("test1_l0_per_layer", {})
    layers = [int(k) for k in layer_dist.keys()]
    counts = [layer_dist[str(l)] for l in layers]
    ax.bar(layers, counts, color=BLUE, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("Active feature count", fontsize=12)
    ax.set_title("Active Features per Layer\n(Probe Attribution Graph)", fontsize=12, fontweight="bold")
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))

    # --- Right: faithfulness scatter (attributed vs causal effect) ---
    ax = axes[1]
    details = data.get("test2_faithfulness", {}).get("feature_details", [])
    if details:
        attr_effects   = [d["attributed_effect"] for d in details]
        causal_effects = [d["causal_effect"]      for d in details]
        pearson_r      = data["test2_faithfulness"]["pearson_r"]

        ax.scatter(attr_effects, causal_effects, color=BLUE, alpha=0.5, s=20,
                   label=f"Features (r={pearson_r:.4f})")

        # identity line
        lo = min(min(attr_effects), min(causal_effects))
        hi = max(max(attr_effects), max(causal_effects))
        ax.plot([lo, hi], [lo, hi], color=GRAY, linewidth=1.5, linestyle="--", label="y = x")

        ax.set_xlabel("Attributed effect (linear)", fontsize=12)
        ax.set_ylabel("Causal effect (intervention)", fontsize=12)
        ax.set_title(f"Attribution Faithfulness\nPearson r = {pearson_r:.4f}", fontsize=12, fontweight="bold")
        ax.legend(fontsize=11)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 5: Scaled belief curve (mean ± std across many prompts)
# ---------------------------------------------------------------------------
def plot_scaled_belief_curve(data: dict, out_path: Path) -> None:
    layers     = data["layers"]
    stats      = data["layer_stats"]
    decision   = data["decision_layer_mode"]
    dl_mean    = data["decision_layer_mean"]
    dl_std     = data["decision_layer_std"]
    n_true     = data["n_true"]
    n_false    = data["n_false"]

    true_mean  = [stats[str(l)]["true_mean"]  for l in layers]
    true_sem   = [stats[str(l)]["true_sem"]   for l in layers]
    false_mean = [stats[str(l)]["false_mean"] for l in layers]
    false_sem  = [stats[str(l)]["false_sem"]  for l in layers]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: belief curve with SEM bands
    ax = axes[0]
    tm = np.array(true_mean)
    ts = np.array(true_sem)
    fm = np.array(false_mean)
    fs = np.array(false_sem)

    ax.plot(layers, tm, color=BLUE, linewidth=2, label=f"True (n={n_true})")
    ax.fill_between(layers, tm - ts, tm + ts, color=BLUE, alpha=0.2, label="±1 SEM")
    ax.plot(layers, fm, color=RED,  linewidth=2, label=f"False (n={n_false})")
    ax.fill_between(layers, fm - fs, fm + fs, color=RED, alpha=0.2)
    ax.axhline(0, color=GRAY, linewidth=1, linestyle=":")
    ax.axvline(decision, color=GREEN, linewidth=1.5, linestyle="--",
               label=f"Mode decision layer {decision}")
    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("Probe score (centered)", fontsize=12)
    ax.set_title(f"Belief Curve (mean ± SEM, n={n_true} prompts)", fontsize=13, fontweight="bold")
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.legend(fontsize=10)

    # Right: decision layer distribution histogram
    ax2 = axes[1]
    dl_dist = data.get("decision_layer_distribution", {})
    dl_layers = [int(k) for k in dl_dist.keys()]
    dl_counts = [dl_dist[k] for k in dl_dist.keys()]
    ax2.bar(dl_layers, dl_counts, color=BLUE, edgecolor="white", linewidth=0.5)
    ax2.axvline(decision, color=GREEN, linewidth=1.5, linestyle="--",
                label=f"Mode = {decision}")
    ax2.axvline(dl_mean, color=ORANGE, linewidth=1.5, linestyle=":",
                label=f"Mean = {dl_mean:.1f} ± {dl_std:.1f}")
    ax2.set_xlabel("Layer", fontsize=12)
    ax2.set_ylabel("Number of prompts", fontsize=12)
    ax2.set_title("Decision Layer Distribution\n(per-prompt steepest rise)", fontsize=13, fontweight="bold")
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax2.legend(fontsize=10)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 6: Semantic role importance (aggregated token ablation)
# ---------------------------------------------------------------------------
def plot_role_importance(data: dict, out_path: Path) -> None:
    role_summary = data.get("role_summary", {})
    roles        = ["subject", "entity", "other", "bos"]
    labels       = ["Subject", "Entity\n(answer)", "Other", "BOS"]
    colors_map   = {"subject": BLUE, "entity": ORANGE, "other": GRAY, "bos": "#9CA3AF"}

    means  = [role_summary.get(r, {}).get("mean", 0.0)           for r in roles]
    stds   = [role_summary.get(r, {}).get("std",  0.0)           for r in roles]
    top1   = [role_summary.get(r, {}).get("top1_fraction", 0.0)  for r in roles]
    colors = [colors_map[r] for r in roles]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: mean absolute importance per role
    ax = axes[0]
    bars = ax.bar(labels, means, color=colors, edgecolor="white",
                  linewidth=0.5, yerr=stds, capsize=4)
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(stds) * 0.05,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Mean |causal importance|", fontsize=12)
    ax.set_title("Causal Importance by Token Role\n(mean ± std)", fontsize=13, fontweight="bold")

    # Right: fraction of prompts where this role is top-1
    ax2 = axes[1]
    bars2 = ax2.bar(labels, [v * 100 for v in top1], color=colors,
                    edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars2, top1):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f"{val:.1%}", ha="center", va="bottom", fontsize=10)
    ax2.set_ylabel("% of prompts where role is top-1", fontsize=12)
    ax2.set_ylim(0, max(v * 100 for v in top1) * 1.25)
    ax2.set_title("Top-1 Causal Token Role\n(fraction of prompts)", fontsize=13, fontweight="bold")
    ax2.yaxis.set_major_formatter(ticker.PercentFormatter())

    n = data.get("n_prompts", "?")
    fig.suptitle(f"Token Semantic Role Analysis  (n={n} prompts)", fontsize=14,
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Plot RQ2 results from vis_graph/",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--vis_dir",   default="vis_graph")
    parser.add_argument("--scale_dir", default="vis_graph/scale",
                        help="Directory with scale_belief_curve.json and scale_token_ablation.json")
    parser.add_argument("--out_dir",   default="vis_graph/plots")
    args = parser.parse_args()

    vis_dir   = Path(args.vis_dir)
    scale_dir = Path(args.scale_dir)
    out_dir   = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _load(base: Path, fname: str):
        p = base / fname
        if not p.exists():
            print(f"  [warn] {p} not found, skipping")
            return None
        return json.loads(p.read_text())

    print("[plot] Generating figures...")

    belief = _load(vis_dir, "belief_curve.json")
    if belief:
        plot_belief_curve(belief, out_dir / "belief_curve.png")

    tok_imp = _load(vis_dir, "token_importance.json")
    if tok_imp:
        plot_token_importance(tok_imp, out_dir / "token_importance.png")

    tok_abl       = _load(vis_dir, "token_ablation.json")
    tok_abl_false = _load(vis_dir, "token_ablation_false.json")
    if tok_abl:
        plot_token_ablation(tok_abl, tok_abl_false, out_dir / "token_ablation.png")

    interven = _load(vis_dir, "intervenability.json")
    if interven:
        plot_graph_analysis(interven, out_dir / "graph_analysis.png")

    # Scaled outputs
    scale_curve = _load(scale_dir, "scale_belief_curve.json")
    if scale_curve:
        plot_scaled_belief_curve(scale_curve, out_dir / "scale_belief_curve.png")

    scale_abl = _load(scale_dir, "scale_token_ablation.json")
    if scale_abl:
        plot_role_importance(scale_abl, out_dir / "scale_role_importance.png")

    print(f"[plot] Done. All figures saved to {out_dir}/")


if __name__ == "__main__":
    main()
