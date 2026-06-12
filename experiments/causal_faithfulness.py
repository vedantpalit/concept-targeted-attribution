"""
Causal faithfulness test for probe attribution graphs.

Tests whether the linear attributed effects in the CLT attribution graph match
the true nonlinear causal effects obtained by ablating individual features.

Three tests (following the passage on CLT detection/mitigation):

  1. L0 per layer — counts active CLT features per encoder layer.
     Asymmetric L0 (early layers dominate) signals collapsed multi-step circuits.

  2. Feature attribution faithfulness — for the top-K features by |influence|,
     compares attributed effect (from adjacency matrix) vs causal effect
     (from single-feature ablation: remove feature F's decoder contribution
     from all hook_mlp_out positions, measure change in probe score).
     Pearson r between attributed and causal effects is the faithfulness score.

  3. Cumulative sufficiency — ablate all top-K features together; the drop in
     probe score should match the sum of individual causal effects if the circuit
     is composed of independent features.

Ablation method:
  For feature (enc_layer=L, feat_idx=F) with activation a_F, the CLT writes
  a_F * W_dec[L][F, out_offset, :] to hook_mlp_out at each output layer
  L+out_offset. We hook into those positions and subtract that contribution,
  then measure the probe score from hook_resid_post at probe_layer.

Usage:
    python experiments/causal_faithfulness.py \\
        --model    google/gemma-2-2b \\
        --scan     mntss/clt-gemma-2-2b-426k \\
        --graph    vis_graph/probe_graph_L17.pt \\
        --probe    vis_graph/probe_best \\
        --prompt   "The capital of France is Paris." \\
        --top_k    50 \\
        --out      vis_graph/intervenability.json \\
        --device   cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm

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
# Test 1 — L0 per encoder layer
# ---------------------------------------------------------------------------

def compute_l0_per_layer(activation_matrix) -> dict[int, int]:
    """Count active CLT features per encoder layer from the activation matrix."""
    from collections import Counter
    layers, _, _ = activation_matrix.indices()
    return dict(sorted(Counter(layers.tolist()).items()))


# ---------------------------------------------------------------------------
# Test 2 — Feature ablation faithfulness
# ---------------------------------------------------------------------------


def _probe_score_from_hooks(
    model,
    ids_1d: torch.Tensor,
    hooks: list,
    probe_layer: int,
    probe_direction: torch.Tensor,
) -> float:
    """Run model with given hooks and return probe score at last token of probe_layer."""
    resid = [None]
    def capture(v, hook):
        resid[0] = v.detach()
        return v
    with torch.no_grad():
        model.run_with_hooks(
            ids_1d,
            fwd_hooks=hooks + [(f"blocks.{probe_layer}.hook_resid_post", capture)],
        )
    h = resid[0][0, -1, :].float()
    return float(probe_direction.float().to(h.device) @ h)


def ablate_feature(
    model,
    ids_1d: torch.Tensor,
    enc_layer: int,
    feat_idx: int,
    feat_pos: int,
    probe_layer: int,
    probe_direction: torch.Tensor,
) -> float:
    """Return probe score after ablating one CLT feature (direct-effect, no-cascade).

    Uses _get_feature_intervention_hooks with constrained_layers=range(n_layers) so
    ALL CLT outputs are frozen at pre-computed values and only the delta for this
    feature is applied — matching the linear direct effects in the adjacency matrix.
    """
    hooks, _, _ = model._get_feature_intervention_hooks(
        ids_1d,
        [(enc_layer, feat_pos, feat_idx, 0.0)],
        constrained_layers=range(model.cfg.n_layers),
        return_activations=False,
    )
    return _probe_score_from_hooks(model, ids_1d, hooks, probe_layer, probe_direction)


def ablate_features_jointly(
    model,
    ids_1d: torch.Tensor,
    features: list[tuple[int, int, int, float]],   # (enc_layer, feat_idx, pos, a_F)
    probe_layer: int,
    probe_direction: torch.Tensor,
) -> float:
    """Return probe score after ablating all features simultaneously (direct-effect, no-cascade)."""
    interventions = [
        (enc_layer, feat_pos, feat_idx, 0.0)
        for enc_layer, feat_idx, feat_pos, _ in features
    ]
    hooks, _, _ = model._get_feature_intervention_hooks(
        ids_1d,
        interventions,
        constrained_layers=range(model.cfg.n_layers),
        return_activations=False,
    )
    return _probe_score_from_hooks(model, ids_1d, hooks, probe_layer, probe_direction)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Causal faithfulness test for probe attribution graphs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model",   required=True)
    parser.add_argument("--scan",    required=True)
    parser.add_argument("--graph",   required=True,
                        help="Path to probe_graph_L{N}.pt")
    parser.add_argument("--probe",   required=True,
                        help="Directory with probe_direction.pt / probe_meta.json")
    parser.add_argument("--prompt",  required=True)
    parser.add_argument("--top_k",   type=int, default=50,
                        help="Number of top features (by |influence|) to ablate")
    parser.add_argument("--out",     default="vis_graph/faithfulness.json")
    parser.add_argument("--device",  default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load probe and model
    # ------------------------------------------------------------------
    from cta.probe import LinearProbe
    probe = LinearProbe.load(args.probe, device=args.device)
    probe_layer = probe.layer
    print(f"[faith] Probe: layer={probe_layer}  val_acc={probe.val_accuracy}")

    from circuit_tracer import ReplacementModel
    from circuit_tracer.graph import Graph
    print(f"[faith] Loading {args.model}...")
    model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)
    n_layers = model.cfg.n_layers
    print(f"[faith] Model loaded. n_layers={n_layers}")

    # ------------------------------------------------------------------
    # Load graph
    # ------------------------------------------------------------------
    graph = Graph.from_pt(args.graph)
    adj = graph.adjacency_matrix          # (total_nodes, total_nodes)
    active = graph.active_features        # (total_active, 3): layer, pos, feat_idx
    selected = graph.selected_features    # (n_selected,)
    n_feats = len(selected)
    print(f"[faith] Graph: {n_feats} selected features")

    # ------------------------------------------------------------------
    # Tokenise prompt and run forward to get activation_matrix + baseline
    # ------------------------------------------------------------------
    input_ids = model.ensure_tokenized(args.prompt)
    ids_1d = input_ids[0] if input_ids.dim() == 2 else input_ids

    # Get activation matrix
    ctx = model.setup_attribution(ids_1d)
    with ctx.install_hooks(model):
        with torch.no_grad():
            model.forward(
                ids_1d.unsqueeze(0), stop_at_layer=n_layers
            )
    activation_matrix = ctx.activation_matrix

    # Test 1: L0 per layer
    l0_per_layer = compute_l0_per_layer(activation_matrix)
    print(f"\n[faith] === Test 1: L0 per encoder layer ===")
    for layer, count in l0_per_layer.items():
        print(f"  Layer {layer:>2}: {count:>4} active features")

    # Baseline probe score — empty intervention (all CLT outputs frozen at natural values)
    score_baseline = _probe_score_from_hooks(
        model, ids_1d,
        hooks=[],
        probe_layer=probe_layer,
        probe_direction=probe.direction,
    )
    print(f"\n[faith] Baseline probe score: {score_baseline:+.4f}")

    # ------------------------------------------------------------------
    # Test 2: Feature attribution faithfulness
    # ------------------------------------------------------------------
    print(f"\n[faith] === Test 2: Attribution faithfulness (top-{args.top_k} features) ===")

    # Select top-K features by |attributed effect on probe|
    feat_effects = adj[-1, :n_feats]           # attributed effects on probe node
    topk_vals, topk_idxs = feat_effects.abs().topk(min(args.top_k, n_feats))

    attributed_effects = []
    causal_effects = []
    feature_info = []
    ablation_data = []   # (enc_layer, feat_idx, pos, a_F) for joint ablation

    for rank, sel_idx in enumerate(tqdm(topk_idxs.tolist(), desc="  Ablating")):
        global_feat_idx = selected[sel_idx].item()
        enc_layer, feat_pos, feat_idx = active[global_feat_idx].tolist()
        attributed = float(feat_effects[sel_idx])

        # Get activation value for this feature
        act_mat_indices = activation_matrix.indices()
        act_mat_values  = activation_matrix.values()
        mask = (act_mat_indices[0] == enc_layer) & \
               (act_mat_indices[1] == feat_pos) & \
               (act_mat_indices[2] == feat_idx)
        if mask.any():
            a_F = float(act_mat_values[mask][0])
        else:
            a_F = 0.0

        # Causal effect via ablation
        score_abl = ablate_feature(
            model, ids_1d,
            enc_layer=enc_layer,
            feat_idx=feat_idx,
            feat_pos=feat_pos,
            probe_layer=probe_layer,
            probe_direction=probe.direction,
        )
        causal = score_baseline - score_abl

        attributed_effects.append(attributed)
        causal_effects.append(causal)
        ablation_data.append((enc_layer, feat_idx, feat_pos, a_F))
        feature_info.append({
            "rank": rank,
            "enc_layer": enc_layer,
            "feat_pos": feat_pos,
            "feat_idx": feat_idx,
            "activation": a_F,
            "attributed_effect": attributed,
            "causal_effect": causal,
        })

    # Pearson r
    import math
    def pearson_r(xs, ys):
        n = len(xs)
        mx, my = sum(xs)/n, sum(ys)/n
        num = sum((x-mx)*(y-my) for x,y in zip(xs,ys))
        dx = math.sqrt(sum((x-mx)**2 for x in xs) + 1e-12)
        dy = math.sqrt(sum((y-my)**2 for y in ys) + 1e-12)
        return num / (dx * dy)

    r = pearson_r(attributed_effects, causal_effects)
    print(f"\n  Pearson r (attributed vs causal): {r:.4f}")
    print(f"  (1.0 = perfect faithfulness, 0 = no correlation)")

    # ------------------------------------------------------------------
    # Test 3: Cumulative sufficiency
    # ------------------------------------------------------------------
    print(f"\n[faith] === Test 3: Cumulative sufficiency (ablate all top-{args.top_k} jointly) ===")
    score_joint_abl = ablate_features_jointly(
        model, ids_1d, ablation_data, probe_layer, probe.direction
    )
    joint_causal = score_baseline - score_joint_abl
    sum_individual = sum(causal_effects)
    sufficiency_ratio = joint_causal / (sum_individual + 1e-8)

    print(f"  Baseline probe score:       {score_baseline:+.4f}")
    print(f"  Score after joint ablation: {score_joint_abl:+.4f}")
    print(f"  Joint causal drop:          {joint_causal:+.4f}")
    print(f"  Sum of individual drops:    {sum_individual:+.4f}")
    print(f"  Sufficiency ratio:          {sufficiency_ratio:.4f}")
    print(f"  (1.0 = features are independent, <1 = redundancy, >1 = synergy)")

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    results = {
        "prompt": args.prompt,
        "probe_layer": probe_layer,
        "probe_val_accuracy": probe.val_accuracy,
        "score_baseline": score_baseline,
        "test1_l0_per_layer": l0_per_layer,
        "test2_faithfulness": {
            "top_k": args.top_k,
            "pearson_r": r,
            "feature_details": feature_info,
        },
        "test3_sufficiency": {
            "score_joint_ablated": score_joint_abl,
            "joint_causal_drop": joint_causal,
            "sum_individual_drops": sum_individual,
            "sufficiency_ratio": sufficiency_ratio,
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[faith] Results saved → {out_path}")


if __name__ == "__main__":
    main()
