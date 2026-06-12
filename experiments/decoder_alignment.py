"""
Decoder Alignment Analysis: what writes a probe?

The probe score decomposes as:

    s = W_c · h = Σ_j  a_j * (W_c · d_j)
                        ^^^   ^^^^^^^^^^^^
                    activation  alignment

where d_j is the *net* decoder direction of feature j — the vector it writes
into the residual stream summed across all output layers — and a_j is its CLT
activation for the current prompt.

This script separates these two factors:

  1. Static alignment  cos(W_c, d_j)  — a property of the feature alone,
     independent of any prompt.  Features with high alignment always write
     toward the truth direction whenever they fire.

  2. Differential edge weight  δ_j = A_j^+ − A_j^−  — how much more a feature
     contributes to the probe score on true vs false prompts (averaged over
     matched pairs).  This is the truth-discriminating signal.

  3. Probe reconstruction  W_c ≈ Σ_{j in top-K} α_j d_j  — OLS fit of the
     probe direction onto the top-K net decoder directions.  The R² vs K curve
     shows how many features are needed to geometrically explain the probe.

All three analyses are run on the features present in the probe attribution
graph (graph features).  We also compute alignment for every feature in the
CLT vocabulary at the probe's encoder layer to give a population baseline.

Outputs (written to --out_dir):
  alignment_results.json    — per-feature alignment, edge weights, δ_j
  reconstruction.json       — R² vs K curve and top feature coefficients
  plots/decoder_alignment.png

Usage:
    python experiments/decoder_alignment.py \\
        --model      google/gemma-2-2b \\
        --scan       mntss/clt-gemma-2-2b-426k \\
        --probe      vis_graph/probe_best \\
        --graph      vis_graph/probe_graph_L17.pt \\
        --got_dir    geometry-of-truth/datasets \\
        --out_dir    vis_graph/decoder_alignment \\
        --n_pairs    100 \\
        --top_k_recon 200 \\
        --device     cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ---------------------------------------------------------------------------
# Offline-mode patch
# ---------------------------------------------------------------------------
try:
    import huggingface_hub.hf_api as _hf_api
    import huggingface_hub

    class _FakeModelInfo:
        tags: list = []
        gated: bool = False

    _orig_model_info = _hf_api.model_info

    def _safe_model_info(model_id, *args, **kwargs):
        try:
            return _orig_model_info(model_id, *args, **kwargs)
        except Exception:
            return _FakeModelInfo()

    _hf_api.model_info = _safe_model_info
    huggingface_hub.model_info = _safe_model_info
except Exception:
    pass


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_paired_prompts(got_dir: Path, n: int, seed: int = 42) -> list[tuple[str, str]]:
    """Return up to n (true_stmt, false_stmt) pairs from counterfact + cities."""
    pairs: list[tuple[str, str]] = []

    for fname, subj_col, tgt_col in [
        ("counterfact_true_false.csv", "subject", "true_target"),
        ("cities.csv", "city", "correct_country"),
    ]:
        path = got_dir / fname
        if not path.exists():
            continue
        rows = []
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        buckets: dict[str, dict] = defaultdict(lambda: {"true": None, "false": None})
        for r in rows:
            stmt  = r.get("statement", "").strip()
            label = r.get("label", "").strip()
            key   = r.get(subj_col, r.get("subject", "")).strip()
            if not stmt or label not in ("0", "1") or not key:
                continue
            if label == "1" and buckets[key]["true"] is None:
                buckets[key]["true"] = stmt
            elif label == "0" and buckets[key]["false"] is None:
                buckets[key]["false"] = stmt

        for key, d in buckets.items():
            if d["true"] and d["false"]:
                pairs.append((d["true"], d["false"]))

    rng = random.Random(seed)
    rng.shuffle(pairs)
    print(f"  [data] {len(pairs[:n])} matched pairs loaded")
    return pairs[:n]


# ---------------------------------------------------------------------------
# Net decoder direction
# ---------------------------------------------------------------------------

def get_net_decoder(
    clt, enc_layer: int, feat_idx: int, device: str, probe_layer: int = None
) -> torch.Tensor:
    """
    Compute the net decoder direction of feature (enc_layer, feat_idx) as seen
    at the residual stream up to and including probe_layer.

    For a feature encoded at layer enc_layer, the CLT decoder writes to all
    output layers enc_layer, enc_layer+1, ..., n_layers-1.  However only
    outputs at layers <= probe_layer accumulate into the residual stream that
    the probe reads.  Summing past probe_layer adds noise that is invisible to
    the probe and artificially deflates cosine similarity with W_c.

    If probe_layer is None, all output layers are summed (original behaviour).
    """
    dec_slice = clt._get_decoder_vectors(
        enc_layer,
        torch.tensor([feat_idx], dtype=torch.long)
    )[0]  # (n_output_layers, d_model)

    if probe_layer is not None and probe_layer >= enc_layer:
        # output offset k corresponds to residual layer enc_layer + k
        # keep only offsets 0 .. (probe_layer - enc_layer)
        n_relevant = probe_layer - enc_layer + 1
        dec_slice = dec_slice[:n_relevant]

    net = dec_slice.sum(dim=0).float().to(device)  # (d_model,)
    return net


# ---------------------------------------------------------------------------
# Analysis 1: Static alignment
# ---------------------------------------------------------------------------

def compute_static_alignment(
    clt,
    probe_dir: torch.Tensor,   # (d_model,) unit norm
    graph_features: list[tuple[int, int]],  # [(enc_layer, feat_idx), ...]
    device: str,
    probe_layer: int = None,
) -> list[dict]:
    """
    For each graph feature, compute:
      - net decoder direction d_j (summed only up to probe_layer)
      - cosine similarity cos(W_c, d_j)
      - L2 norm of d_j (how large a write per unit activation)
    """
    W_c = probe_dir.float().to(device)
    results = []

    for enc_layer, feat_idx in graph_features:
        d_j = get_net_decoder(clt, enc_layer, feat_idx, device, probe_layer=probe_layer)
        norm_dj = d_j.norm()
        if norm_dj < 1e-8:
            cos_sim = 0.0
            dot     = 0.0
        else:
            cos_sim = float(F.cosine_similarity(W_c.unsqueeze(0), d_j.unsqueeze(0)))
            dot     = float(W_c @ d_j)
        results.append({
            "enc_layer": enc_layer,
            "feat_idx":  feat_idx,
            "cos_sim":   cos_sim,
            "dot":       dot,
            "norm_dj":   float(norm_dj),
        })

    return results


# ---------------------------------------------------------------------------
# Analysis 2: Differential attribution (true vs false pairs)
# ---------------------------------------------------------------------------

def compute_differential_attribution(
    model,
    probe_dir: torch.Tensor,   # (d_model,)
    probe_layer: int,
    graph_features: list[tuple[int, int]],
    pairs: list[tuple[str, str]],
    device: str,
) -> tuple[dict[tuple[int, int], dict], list[dict]]:
    """
    For each matched (true, false) pair, run attribute_with_probe and record:
      - edge weight A_j for each graph feature  (per-prompt, for score coverage)
      - actual probe score W_c · h_{probe_layer}[-1]  (per-prompt ground truth)

    Returns:
      per_feat_stats : {(enc_layer, feat_idx): {mean_A_true, mean_A_false,
                                                 mean_delta, std_delta, n_pairs}}
      per_prompt     : list of {label, probe_score, feature_weights: {key_str: A_j}}
    """
    from cta_modified.attribution import attribute_with_probe

    feat_set = set(graph_features)
    # (enc_layer, feat_idx) -> list of (A_true, A_false)
    per_feat: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    # per-prompt records for score coverage analysis
    per_prompt: list[dict] = []

    for i, (true_stmt, false_stmt) in enumerate(pairs):
        if i % 10 == 0:
            print(f"  [diff_attr] pair {i}/{len(pairs)}", flush=True)

        for stmt, label in [(true_stmt, "true"), (false_stmt, "false")]:
            ids = model.ensure_tokenized(stmt)
            if ids.shape[-1] > 45:
                continue
            torch.cuda.empty_cache()
            try:
                graph = attribute_with_probe(
                    prompt=stmt,
                    model=model,
                    probe_direction=probe_dir,
                    probe_layer=probe_layer,
                    max_feature_nodes=500,
                )
            except Exception as e:
                torch.cuda.empty_cache()
                print(f"  [warn] attribution failed for '{stmt[:40]}': {e}")
                continue

            adj      = graph.adjacency_matrix
            active   = graph.active_features   # (total_active, 3)
            selected = graph.selected_features  # (n_selected,)
            n_feats  = len(selected)

            # adjacency matrix row -1 = probe node; cols 0..n_feats-1 = features
            edge_weights = adj[-1, :n_feats]

            # Actual probe score = sum of all edge weights into the probe node
            # (the linearised model's total attribution to all features)
            probe_score = float(edge_weights.sum())

            prompt_record: dict = {
                "label":        label,
                "probe_score":  probe_score,
                "feature_weights": {},
            }

            for sel_idx in range(n_feats):
                g_idx = selected[sel_idx].item()
                enc_layer, _, feat_idx = active[g_idx].tolist()
                key_f = (int(enc_layer), int(feat_idx))
                w = float(edge_weights[sel_idx])

                # store for per-prompt coverage
                key_str = f"{int(enc_layer)}_{int(feat_idx)}"
                prompt_record["feature_weights"][key_str] = w

                if key_f in feat_set:
                    if label == "true":
                        per_feat[key_f].append((w, None))
                    else:
                        if per_feat[key_f] and per_feat[key_f][-1][1] is None:
                            a_true, _ = per_feat[key_f][-1]
                            per_feat[key_f][-1] = (a_true, w)

            per_prompt.append(prompt_record)

    per_feat_stats = {}
    for feat, pairs_list in per_feat.items():
        complete = [(a, b) for a, b in pairs_list if b is not None]
        if not complete:
            continue
        a_true_vals  = [a for a, b in complete]
        a_false_vals = [b for a, b in complete]
        deltas       = [a - b for a, b in complete]
        n = len(deltas)
        mean_d = sum(deltas) / n
        std_d  = (sum((x - mean_d)**2 for x in deltas) / n)**0.5 if n > 1 else 0.0
        per_feat_stats[feat] = {
            "mean_A_true":  sum(a_true_vals)  / n,
            "mean_A_false": sum(a_false_vals) / n,
            "mean_delta":   mean_d,
            "std_delta":    std_d,
            "n_pairs":      n,
        }

    return per_feat_stats, per_prompt


# ---------------------------------------------------------------------------
# Analysis 3b: Score coverage R² (replaces OLS direction reconstruction)
# ---------------------------------------------------------------------------

def compute_score_coverage(
    per_prompt: list[dict],
    top_k_max: int = 50,
) -> dict:
    """
    For each prompt we have:
      - probe_score  : actual probe score (sum of all attribution edge weights)
      - feature_weights : {key_str: A_j} for every active feature

    We ask: how well can K features explain the probe score across prompts?

    Procedure:
      1. Rank features globally by mean |A_j| across all prompts (features
         that matter most on average come first).
      2. For K = 1..top_k_max, compute the partial sum S_K(x) = Σ_{j=1}^K A_j(x)
         for each prompt x, then compute R² of S_K against probe_score.

    R²(K) = 1 - Var(probe_score - S_K) / Var(probe_score)

    A steep rise at small K means a few features explain most of the variance in
    probe scores across prompts — i.e., those features ARE the circuit.
    """
    if not per_prompt:
        return {"r2_curve": [], "top_features_ranked": [], "max_r2": 0.0}

    probe_scores = np.array([r["probe_score"] for r in per_prompt])
    var_total = float(np.var(probe_scores))
    if var_total < 1e-10:
        return {"r2_curve": [], "top_features_ranked": [], "max_r2": 0.0}

    # Collect all feature keys and compute mean |A_j| across prompts
    feat_sum_abs: dict[str, float] = defaultdict(float)
    feat_count:   dict[str, int]   = defaultdict(int)
    for rec in per_prompt:
        for key_str, w in rec["feature_weights"].items():
            feat_sum_abs[key_str] += abs(w)
            feat_count[key_str]   += 1

    # Rank by mean |A_j|
    ranked = sorted(feat_sum_abs.keys(),
                    key=lambda k: feat_sum_abs[k] / max(feat_count[k], 1),
                    reverse=True)
    ranked = ranked[:top_k_max]

    # Build per-prompt weight matrix  (n_prompts x top_k_max)
    n = len(per_prompt)
    W = np.zeros((n, len(ranked)))
    for pi, rec in enumerate(per_prompt):
        for ki, key_str in enumerate(ranked):
            W[pi, ki] = rec["feature_weights"].get(key_str, 0.0)

    # R² curve: cumulative sum of top-K features
    r2_curve = []
    partial = np.zeros(n)
    for k in range(len(ranked)):
        partial += W[:, k]
        residual = probe_scores - partial
        r2 = float(1.0 - np.var(residual) / var_total)
        r2 = max(-1.0, min(1.0, r2))
        r2_curve.append({"k": k + 1, "r2": r2})

    # Parse ranked feature keys back to (enc_layer, feat_idx)
    top_features_ranked = []
    for ki, key_str in enumerate(ranked):
        parts = key_str.split("_")
        top_features_ranked.append({
            "rank":      ki,
            "enc_layer": int(parts[0]),
            "feat_idx":  int(parts[1]),
            "mean_abs_A": feat_sum_abs[key_str] / max(feat_count[key_str], 1),
        })

    # Thresholds
    thresholds = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
    k_at_threshold = {}
    for thresh in thresholds:
        for entry in r2_curve:
            if entry["r2"] >= thresh:
                k_at_threshold[str(thresh)] = entry["k"]
                break

    max_r2 = max(e["r2"] for e in r2_curve) if r2_curve else 0.0

    print(f"\n  [coverage] Score coverage R² vs K:")
    for entry in r2_curve[:10]:
        print(f"    K={entry['k']:3d}  R²={entry['r2']:.4f}")
    print(f"    ...")
    print(f"  Max R²: {max_r2:.4f}")
    print(f"  K at thresholds: {k_at_threshold}")

    return {
        "r2_curve":            r2_curve,
        "top_features_ranked": top_features_ranked,
        "k_at_threshold":      k_at_threshold,
        "max_r2":              max_r2,
        "n_prompts":           n,
    }


# ---------------------------------------------------------------------------
# Analysis 3: Probe reconstruction via OLS
# ---------------------------------------------------------------------------

def compute_probe_reconstruction(
    clt,
    probe_dir: torch.Tensor,          # (d_model,) unit norm
    alignment_results: list[dict],    # from compute_static_alignment
    device: str,
    top_k_max: int = 200,
    probe_layer: int = None,
) -> dict:
    """
    Fit W_c ≈ Σ_{j in top-K} α_j d_j via ordinary least squares for
    K = 1, 2, ..., top_k_max.

    Features are ranked by |cos_sim| (static alignment).
    Reports R² at each K and the OLS coefficients for the final model.

    R² is computed as:
        R² = 1 - ||W_c - W_c_hat||² / ||W_c||²
    """
    W_c = probe_dir.float().to(device)  # (d_model,)

    # Sort features by descending |cos_sim|
    sorted_feats = sorted(alignment_results, key=lambda x: abs(x["cos_sim"]), reverse=True)
    sorted_feats = sorted_feats[:top_k_max]

    # Pre-compute net decoder directions for all top-K features
    print(f"  [recon] Loading {len(sorted_feats)} decoder directions...")
    D = []  # list of (d_model,) tensors
    for rec in sorted_feats:
        d_j = get_net_decoder(clt, rec["enc_layer"], rec["feat_idx"], device, probe_layer=probe_layer)
        D.append(d_j)
    D = torch.stack(D, dim=0)  # (K_max, d_model)

    r2_curve = []
    for k in range(1, len(sorted_feats) + 1):
        D_k = D[:k].T  # (d_model, k)
        # OLS: α = (D_k^T D_k)^{-1} D_k^T W_c
        try:
            alpha, _, _, _ = torch.linalg.lstsq(D_k, W_c.unsqueeze(1))
            W_c_hat = D_k @ alpha  # (d_model, 1)
            residual = W_c - W_c_hat.squeeze(1)
            r2 = float(1.0 - (residual @ residual) / (W_c @ W_c))
            r2 = max(0.0, min(1.0, r2))  # clip numerical noise
        except Exception:
            r2 = 0.0
        r2_curve.append({"k": k, "r2": r2})
        if k % 20 == 0:
            print(f"  [recon] K={k:4d}  R²={r2:.4f}")

    # Final model coefficients (top-K_max)
    D_full = D.T
    try:
        alpha_full, _, _, _ = torch.linalg.lstsq(D_full, W_c.unsqueeze(1))
        alpha_full = alpha_full.squeeze(1).tolist()
    except Exception:
        alpha_full = [0.0] * len(sorted_feats)

    top_features = []
    for i, (rec, coef) in enumerate(zip(sorted_feats, alpha_full)):
        top_features.append({
            "rank":      i,
            "enc_layer": rec["enc_layer"],
            "feat_idx":  rec["feat_idx"],
            "cos_sim":   rec["cos_sim"],
            "ols_coef":  coef,
        })

    # Find K where R² first exceeds thresholds
    thresholds = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
    k_at_threshold = {}
    for thresh in thresholds:
        for entry in r2_curve:
            if entry["r2"] >= thresh:
                k_at_threshold[str(thresh)] = entry["k"]
                break

    return {
        "r2_curve":        r2_curve,
        "top_features":    top_features,
        "k_at_threshold":  k_at_threshold,
        "max_r2":          max(e["r2"] for e in r2_curve),
        "top_k_max":       top_k_max,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_decoder_alignment(
    alignment_results: list[dict],
    diff_attr: dict,
    coverage: dict,
    out_dir: Path,
) -> None:
    import matplotlib
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif":  ["Liberation Serif", "Times New Roman", "Times", "DejaVu Serif"],
        "axes.grid":   True,
        "grid.linestyle": "--",
        "grid.alpha":  0.5,
        "figure.dpi":  200,
        "savefig.dpi": 200,
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })

    BLUE   = "#2563EB"
    RED    = "#DC2626"
    GREEN  = "#16A34A"
    ORANGE = "#EA580C"
    GRAY   = "#6B7280"

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # ── Left: cosine similarity distribution ──────────────────────────────
    ax = axes[0]
    cos_vals = [r["cos_sim"] for r in alignment_results]
    ax.hist(cos_vals, bins=50, color=BLUE, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color=GRAY, linewidth=1, linestyle=":")
    ax.set_xlabel("cos(W_c, d_j)", fontsize=12)
    ax.set_ylabel("Feature count", fontsize=12)
    ax.set_title("Static Decoder Alignment\n(graph features)", fontsize=12, fontweight="bold")
    n_pos  = sum(1 for v in cos_vals if v > 0.1)
    n_neg  = sum(1 for v in cos_vals if v < -0.1)
    ax.annotate(f"pos. aligned: {n_pos}", xy=(0.62, 0.88), xycoords="axes fraction",
                fontsize=9, color=BLUE)
    ax.annotate(f"neg. aligned: {n_neg}", xy=(0.02, 0.88), xycoords="axes fraction",
                fontsize=9, color=RED)

    # ── Middle: Score coverage R² vs K ────────────────────────────────────
    ax2 = axes[1]
    if coverage and coverage.get("r2_curve"):
        ks  = [e["k"]  for e in coverage["r2_curve"]]
        r2s = [e["r2"] for e in coverage["r2_curve"]]
        ax2.plot(ks, r2s, color=GREEN, linewidth=2)
        for thresh, k_val in coverage.get("k_at_threshold", {}).items():
            ax2.axhline(float(thresh), color=GRAY, linewidth=0.8, linestyle="--")
            ax2.axvline(k_val, color=ORANGE, linewidth=0.8, linestyle=":")
            ax2.annotate(f"K={k_val}", xy=(k_val + 1, float(thresh) - 0.03),
                         fontsize=8, color=ORANGE)
        ax2.set_title("Probe Score Coverage R² vs K\nS_K = Σ_{top-K} A_j(x)",
                      fontsize=12, fontweight="bold")
    else:
        ax2.text(0.5, 0.5, "Score coverage\nnot computed\n(--n_pairs 0)",
                 ha="center", va="center", transform=ax2.transAxes, fontsize=11, color=GRAY)
        ax2.set_title("Probe Score Coverage R² vs K", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Number of features K", fontsize=12)
    ax2.set_ylabel("R²", fontsize=12)
    ax2.set_ylim(0, 1.05)
    ax2.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))

    # ── Right: differential attribution (mean δ_j) ────────────────────────
    ax3 = axes[2]
    if diff_attr:
        feat_keys = list(diff_attr.keys())
        deltas = [diff_attr[k]["mean_delta"] for k in feat_keys]
        stds   = [diff_attr[k]["std_delta"]  for k in feat_keys]
        # sort by delta descending, show top-20
        order  = sorted(range(len(deltas)), key=lambda i: deltas[i], reverse=True)[:20]
        labels = [f"L{feat_keys[i][0]}_F{feat_keys[i][1]}" for i in order]
        vals   = [deltas[i] for i in order]
        errs   = [stds[i]   for i in order]
        colors = [BLUE if v >= 0 else RED for v in vals]
        y_pos  = range(len(labels))
        ax3.barh(list(y_pos), vals, xerr=errs, color=colors,
                 edgecolor="white", linewidth=0.4, capsize=3)
        ax3.set_yticks(list(y_pos))
        ax3.set_yticklabels(labels, fontsize=7)
        ax3.axvline(0, color=GRAY, linewidth=1, linestyle=":")
        ax3.set_xlabel("Mean δ_j = A_j^true − A_j^false", fontsize=11)
        ax3.set_title("Differential Attribution\n(top-20 discriminating features)", fontsize=12, fontweight="bold")
    else:
        ax3.text(0.5, 0.5, "Differential attribution\nnot computed\n(--n_pairs 0)",
                 ha="center", va="center", transform=ax3.transAxes, fontsize=11, color=GRAY)
        ax3.set_title("Differential Attribution", fontsize=12, fontweight="bold")

    fig.tight_layout()
    plot_path = out_dir / "plots" / "decoder_alignment.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {plot_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Decoder alignment: what writes the probe direction?",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model",        required=True)
    parser.add_argument("--scan",         required=True)
    parser.add_argument("--probe",        required=True,
                        help="Directory with probe_direction.pt / probe_meta.json")
    parser.add_argument("--graph",        required=True,
                        help="Path to probe_graph_L{N}.pt (best probe layer)")
    parser.add_argument("--got_dir",      default="geometry-of-truth/datasets")
    parser.add_argument("--out_dir",      default="vis_graph/decoder_alignment")
    parser.add_argument("--n_pairs",      type=int, default=100,
                        help="Number of true/false pairs for differential attribution. "
                             "Set 0 to skip.")
    parser.add_argument("--top_k_recon", type=int, default=200,
                        help="Max K for probe reconstruction curve")
    parser.add_argument("--features_pool", default=None,
                        help="Path to circuit_consistency ckpt_consistency.json to pool features "
                             "across many prompts for a richer reconstruction basis. "
                             "If not given, uses only the single graph's features.")
    parser.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load probe
    # ------------------------------------------------------------------
    from cta.probe import LinearProbe
    probe = LinearProbe.load(args.probe, device=args.device)
    probe_dir   = probe.direction.float().to(args.device)
    probe_dir   = F.normalize(probe_dir, dim=0)
    probe_layer = probe.layer
    print(f"[align] Probe: layer={probe_layer}  val_acc={probe.val_accuracy}")

    # ------------------------------------------------------------------
    # Load model + CLT  (lazy_decoder=True default: stream decoder weights
    # from disk/CPU on demand rather than loading all to GPU at once)
    # ------------------------------------------------------------------
    from circuit_tracer import ReplacementModel
    print(f"[align] Loading {args.model}...")
    model = ReplacementModel.from_pretrained(
        args.model, args.scan, device=args.device
    )
    clt = model.transcoders
    print(f"[align] Model loaded.")

    # ------------------------------------------------------------------
    # Load graph — extract feature list
    # ------------------------------------------------------------------
    graph = torch.load(args.graph, map_location="cpu", weights_only=False)
    # Support both Graph objects and plain dicts (how probe_graph_L*.pt are saved)
    active   = graph["active_features"] if isinstance(graph, dict) else graph.active_features
    selected = graph["selected_features"] if isinstance(graph, dict) else graph.selected_features

    graph_features: list[tuple[int, int]] = []
    seen = set()
    for sel_idx in range(len(selected)):
        g_idx = selected[sel_idx].item()
        enc_layer, _, feat_idx = active[g_idx].tolist()
        key = (int(enc_layer), int(feat_idx))
        if key not in seen:
            graph_features.append(key)
            seen.add(key)
    print(f"[align] {len(graph_features)} unique (enc_layer, feat_idx) in graph")

    # ------------------------------------------------------------------
    # Analysis 1: Static alignment
    # ------------------------------------------------------------------
    print(f"\n[align] === Analysis 1: Static decoder alignment ===")
    alignment_results = compute_static_alignment(
        clt, probe_dir, graph_features, args.device, probe_layer=probe_layer
    )
    n_pos_aligned = sum(1 for r in alignment_results if r["cos_sim"] > 0.1)
    n_neg_aligned = sum(1 for r in alignment_results if r["cos_sim"] < -0.1)
    top10 = sorted(alignment_results, key=lambda x: x["cos_sim"], reverse=True)[:10]
    print(f"  Positively aligned (cos > 0.1): {n_pos_aligned}")
    print(f"  Negatively aligned (cos < -0.1): {n_neg_aligned}")
    print(f"  Top-10 by cos_sim:")
    for r in top10:
        print(f"    L{r['enc_layer']:2d} feat {r['feat_idx']:6d}  cos={r['cos_sim']:+.4f}  "
              f"|d_j|={r['norm_dj']:.3f}")

    # ------------------------------------------------------------------
    # Analysis 2: Differential attribution
    # ------------------------------------------------------------------
    diff_attr: dict = {}
    coverage: dict = {}
    per_prompt: list = []
    if args.n_pairs > 0:
        print(f"\n[align] === Analysis 2: Differential attribution (n_pairs={args.n_pairs}) ===")
        got_dir = Path(args.got_dir)
        pairs   = load_paired_prompts(got_dir, n=args.n_pairs)
        diff_attr_raw, per_prompt = compute_differential_attribution(
            model, probe_dir, probe_layer, graph_features, pairs, args.device
        )
        # Convert tuple keys to strings for JSON serialisation
        diff_attr = {f"{k[0]}_{k[1]}": v for k, v in diff_attr_raw.items()}

        top10_disc = sorted(diff_attr_raw.items(), key=lambda x: x[1]["mean_delta"], reverse=True)[:10]
        print(f"  Top-10 truth-discriminating features (mean δ_j):")
        for (enc_layer, feat_idx), stats in top10_disc:
            print(f"    L{enc_layer:2d} feat {feat_idx:6d}  "
                  f"δ={stats['mean_delta']:+.3f} ± {stats['std_delta']:.3f}  "
                  f"(n={stats['n_pairs']})")

        print(f"\n[align] === Analysis 2b: Score coverage R² (top_k_max={args.top_k_recon}) ===")
        coverage = compute_score_coverage(per_prompt, top_k_max=args.top_k_recon)
    else:
        print(f"\n[align] Skipping differential attribution (--n_pairs 0)")

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    results = {
        "probe_layer":        probe_layer,
        "n_graph_features":   len(graph_features),
        "alignment_results":  alignment_results,
        "diff_attr":          diff_attr,
        "score_coverage":     {
            "r2_curve":            coverage.get("r2_curve", []),
            "k_at_threshold":      coverage.get("k_at_threshold", {}),
            "max_r2":              coverage.get("max_r2", 0.0),
            "top_features_ranked": coverage.get("top_features_ranked", [])[:50],
            "n_prompts":           coverage.get("n_prompts", 0),
        },
        "summary": {
            "n_pos_aligned":        n_pos_aligned,
            "n_neg_aligned":        n_neg_aligned,
            "coverage_max_r2":      coverage.get("max_r2", 0.0),
            "coverage_k_at_r2_0.9": coverage.get("k_at_threshold", {}).get("0.9", None),
            "coverage_k_at_r2_0.5": coverage.get("k_at_threshold", {}).get("0.5", None),
        },
    }
    out_path = out_dir / "alignment_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[align] → alignment_results.json saved")

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    diff_for_plot = {
        (int(k.split("_")[0]), int(k.split("_")[1])): v
        for k, v in diff_attr.items()
    } if diff_attr else {}
    plot_decoder_alignment(alignment_results, diff_for_plot, coverage, out_dir)

    print(f"\n[align] Done. All outputs in {out_dir}/")


if __name__ == "__main__":
    main()
