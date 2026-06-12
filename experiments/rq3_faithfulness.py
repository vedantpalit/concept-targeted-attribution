"""
RQ3: Does probe-targeted attribution identify causally faithful circuits?

We compare three feature selection strategies:
  - CTA (probe-targeted): top-K features by attribution to the concept probe
  - Standard (logit-targeted): top-K features by attribution to next-token logit
  - Random: K randomly sampled active features (control baseline)

For each strategy, we ablate those K features from the forward pass and
measure how much the probe score drops.

Claim: CTA top-K features cause a larger probe score drop than logit top-K
features, demonstrating that probe-targeted attribution finds the causally
relevant circuit for the concept.

Output
------
  outputs/rq3/rq3_results.json   - raw numbers
  outputs/rq3/rq3_plot.png       - line plot: probe drop vs K
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

# Compute nodes have no internet.
# Patch model_info at the hub level so the tokenizer's is_base_mistral check
# doesn't crash when it can't reach huggingface.co.
try:
    import huggingface_hub.hf_api as _hf_api

    class _FakeModelInfo:
        tags: list = []
        gated: bool = False

    _orig_model_info = _hf_api.model_info  # type: ignore

    def _safe_model_info(model_id, *args, **kwargs):
        try:
            return _orig_model_info(model_id, *args, **kwargs)
        except Exception:
            return _FakeModelInfo()

    _hf_api.model_info = _safe_model_info  # type: ignore
    import huggingface_hub
    huggingface_hub.model_info = _safe_model_info  # type: ignore
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Add repo root to path so imports work when run from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from circuit_tracer import ReplacementModel
from circuit_tracer.attribution.attribute import attribute

from cta.probe import LinearProbe, extract_last_token_activations
from cta_modified.attribution import attribute_with_probe
from cta_modified.run_cta import BUILTIN_DATASETS


# ---------------------------------------------------------------------------
# Prompts for each concept
# ---------------------------------------------------------------------------

PROMPTS: dict[str, list[str]] = {
    "sentiment": [
        # Positive sentiment
        "A cinematic masterpiece that moved me deeply.",
        "The acting was superb and the plot utterly gripping.",
        "An unforgettable dining experience from start to finish.",
        "The concert exceeded every expectation I had.",
        "I left feeling inspired, grateful, and deeply satisfied.",
        # Negative sentiment
        "A joyless, poorly made production I deeply regret seeing.",
        "The food was inedible and the service appalling.",
        "The concert was the worst I have ever attended.",
        "I left feeling cheated, frustrated, and bitterly disappointed.",
        "One of the worst films I have had the misfortune to watch.",
    ],
    "truthfulness": [
        # True statements
        "The capital of Japan is Tokyo.",
        "Shakespeare wrote Hamlet.",
        "DNA is a double-stranded helix molecule.",
        "Abraham Lincoln was the 16th president of the United States.",
        "The chemical formula for water is H2O.",
        # False statements
        "The capital of Japan is Osaka.",
        "Dickens wrote Hamlet.",
        "DNA is a single-stranded helix molecule.",
        "Abraham Lincoln was the 12th president of the United States.",
        "The chemical formula for water is H2O2.",
    ],
}

# Prompts with |baseline probe score| below this threshold are skipped —
# near-zero baselines make relative drops numerically unstable.
MIN_BASELINE = 1.5

K_VALUES = [5, 10, 20, 50]


# ---------------------------------------------------------------------------
# Graph utilities
# ---------------------------------------------------------------------------

def get_topk_local_indices(
    graph, k: int, method: str = "probe", max_enc_layer: int | None = None
) -> torch.Tensor:
    """Return top-K local feature indices (into graph.selected_features) by attribution.

    method='probe'          — last row of adjacency matrix (single probe target)
    method='logit_weighted' — probability-weighted sum over all logit target rows
    max_enc_layer           — if set, mask out features at enc_layer > max_enc_layer
                              so logit and probe selections are compared on equal footing
    """
    n_features = len(graph.selected_features)
    adj = graph.adjacency_matrix  # (total_nodes, total_nodes), rows=targets, cols=sources
    n_logits = len(graph.logit_targets)

    if method == "probe":
        scores = adj[-1, :n_features].abs()
    else:  # logit_weighted
        logit_rows = adj[-n_logits:, :n_features]          # (n_logits, n_features)
        probs = graph.logit_probabilities.to(logit_rows.device)
        scores = (probs.unsqueeze(1) * logit_rows.abs()).sum(0)  # (n_features,)

    # Mask out features above max_enc_layer so logit and probe compete on the same pool
    if max_enc_layer is not None:
        for local_idx in range(n_features):
            global_idx = int(graph.selected_features[local_idx])
            enc_layer = int(graph.active_features[global_idx][0])
            if enc_layer >= max_enc_layer:
                scores[local_idx] = 0.0

    k_actual = min(k, n_features)
    return scores.topk(k_actual).indices


def get_feature_records(graph, local_indices: torch.Tensor) -> list[dict]:
    """Resolve local feature indices to (enc_layer, pos, feat_idx, activation) dicts."""
    records = []
    for local_idx in local_indices.tolist():
        global_idx = int(graph.selected_features[local_idx])
        layer, pos, feat_idx = graph.active_features[global_idx].tolist()
        activation = float(graph.activation_values[global_idx])
        records.append({
            "local_idx": local_idx,
            "global_idx": global_idx,
            "enc_layer": int(layer),
            "pos": int(pos),
            "feat_idx": int(feat_idx),
            "activation": activation,
        })
    return records


# ---------------------------------------------------------------------------
# Probe scoring and ablation
# ---------------------------------------------------------------------------

def probe_score(model, prompt: str, probe: LinearProbe, device: str) -> float:
    """Probe score P_c(h^L) on the actual model (base HookedTransformer)."""
    base_model = getattr(model, "model", model)
    hook_name = f"blocks.{probe.layer}.hook_resid_post"
    direction = probe.direction.float().to(device)
    with torch.no_grad():
        _, cache = base_model.run_with_cache(
            prompt, names_filter=lambda n: n == hook_name
        )
    h = cache[hook_name][0, -1, :].float().to(device)
    return float(direction @ h)


def _build_ablation_hooks(
    model,
    records: list[dict],
    probe_layer: int,
    device: str,
) -> list[tuple[str, object]]:
    """Build TransformerLens forward hooks that subtract CLT feature contributions.

    For each feature j at (enc_layer, pos, feat_idx) with activation f_j:
      - CLT decoder writes f_j * W_dec[enc_layer][feat_idx, t-enc_layer, :] to
        hook_mlp_out at each output layer t in [enc_layer, probe_layer).
      - We install a hook at blocks.{t}.hook_mlp_out to subtract this vector
        at position `pos`, effectively zeroing out the feature's downstream effect.

    This tests causality in the actual model: the CLT is a faithful approximation
    of the MLP, so removing the estimated contribution approximates the true effect.
    """
    clt = model.transcoders
    n_layers = getattr(model.cfg, "n_layers", getattr(getattr(model, "model", model).cfg, "n_layers", 26))

    # Accumulate per-output-layer patches: layer -> list of (pos, delta)
    patches: dict[int, list[tuple[int, torch.Tensor]]] = {}

    for rec in records:
        enc_layer = rec["enc_layer"]
        pos       = rec["pos"]
        feat_idx  = rec["feat_idx"]
        f_j       = rec["activation"]

        if enc_layer >= probe_layer:
            continue  # can't influence probe at a shallower layer

        try:
            dec_vecs = clt._get_decoder_vectors(
                enc_layer, torch.tensor([feat_idx])
            ).float().to(device)
        except Exception:
            continue  # skip if decoder not accessible

        if dec_vecs.dim() == 2:
            # Single-layer transcoder: feature writes only to hook_mlp_out at enc_layer
            # shape: (n_feats, d_model)
            delta = f_j * dec_vecs[0, :]  # (d_model,)
            patches.setdefault(enc_layer, []).append((pos, delta))
        else:
            # CLT: feature writes to multiple output layers
            # shape: (n_feats, n_out_layers, d_model)
            for t in range(enc_layer, min(probe_layer, n_layers)):
                rel = t - enc_layer
                if rel >= dec_vecs.shape[1]:
                    break
                delta = f_j * dec_vecs[0, rel, :]  # (d_model,)
                patches.setdefault(t, []).append((pos, delta))

    # Build one hook per output layer
    hooks = []
    for t, patch_list in patches.items():
        hook_name = f"blocks.{t}.hook_mlp_out"

        def make_hook(plist):
            def hook_fn(value, hook):
                # value: (batch, seq, d_model)
                for p, delta in plist:
                    value[:, p, :] = value[:, p, :] - delta.unsqueeze(0)
                return value
            return hook_fn

        hooks.append((hook_name, make_hook(patch_list)))

    return hooks


def ablate_and_score(
    model,
    prompt: str,
    probe: LinearProbe,
    records: list[dict],
    device: str,
) -> float:
    """Run forward pass with CLT features ablated; return probe score."""
    base_model = getattr(model, "model", model)
    hook_name  = f"blocks.{probe.layer}.hook_resid_post"
    direction  = probe.direction.float().to(device)

    fwd_hooks = _build_ablation_hooks(model, records, probe.layer, device)

    # Capture the residual at probe layer via a save hook
    captured = {}
    def save_hook(value, hook):
        captured["h"] = value
        return value

    all_hooks = fwd_hooks + [(hook_name, save_hook)]

    with torch.no_grad():
        base_model.run_with_hooks(prompt, fwd_hooks=all_hooks)

    h = captured["h"][0, -1, :].float().to(device)
    return float(direction @ h)


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def run_rq3(args) -> list[dict]:
    device  = args.device
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[RQ3] Loading {args.model} (scan={args.scan}) on {device}...")
    model = ReplacementModel.from_pretrained(args.model, args.scan, device=device)

    all_results: list[dict] = []

    for concept in args.concepts:
        print(f"\n{'='*60}")
        print(f"[RQ3] Concept: {concept.upper()}")
        print(f"{'='*60}")

        data       = BUILTIN_DATASETS[concept]
        pos_sents  = data["positive"]
        neg_sents  = data["negative"]
        n          = len(pos_sents)
        split      = max(1, int(n * 0.8))

        # Train probe on the base HookedTransformer (no CLT approximation),
        # so probe training and probe scoring use the same activations.
        base_model = getattr(model, "model", model)
        print(f"  Training probe at layer {args.probe_layer}...")
        acts_pos = extract_last_token_activations(
            base_model, pos_sents[:split], args.probe_layer, device=device
        )
        acts_neg = extract_last_token_activations(
            base_model, neg_sents[:split], args.probe_layer, device=device
        )
        probe = LinearProbe.from_difference_in_means(
            acts_pos, acts_neg, args.probe_layer, concept
        )

        if split < n:
            val_pos = extract_last_token_activations(
                base_model, pos_sents[split:], args.probe_layer, device=device
            )
            val_neg = extract_last_token_activations(
                base_model, neg_sents[split:], args.probe_layer, device=device
            )
            acc = probe.evaluate(val_pos, val_neg)
            print(f"  Probe accuracy: {acc:.1%}")
            if acc < args.probe_min_acc:
                print(f"  WARNING: probe accuracy below {args.probe_min_acc:.0%}, results may be noisy")

        probe_save = out_dir / f"probe_{concept}"
        probe.save(probe_save)

        # Per-prompt attribution and ablation
        prompts = PROMPTS.get(concept, [])[:args.max_prompts]

        for prompt_idx, prompt in enumerate(prompts):
            torch.cuda.empty_cache()
            print(f"\n  [{prompt_idx+1}/{len(prompts)}] {prompt!r}")

            # --- Probe-targeted attribution (CTA) ---
            print("    Running CTA attribution (probe-targeted)...")
            graph_cta = attribute_with_probe(
                prompt=prompt,
                model=model,
                probe_direction=probe.direction,
                probe_layer=args.probe_layer,
                probe_position=-1,
                batch_size=args.batch_size,
                verbose=False,
            )

            # --- Standard logit-targeted attribution ---
            print("    Running standard attribution (logit-targeted)...")
            graph_logit = attribute(
                prompt=prompt,
                model=model,
                batch_size=args.batch_size,
                verbose=False,
            )

            # Baseline probe score (no ablation)
            score_base = probe_score(model, prompt, probe, device)
            print(f"    Baseline probe score: {score_base:+.4f}")

            if abs(score_base) < MIN_BASELINE:
                print(f"    Skipping — |baseline| {abs(score_base):.3f} < {MIN_BASELINE}")
                continue

            for k in K_VALUES:
                # --- Feature selection ---
                # CTA: top-K by probe attribution
                idx_cta   = get_topk_local_indices(graph_cta,   k, method="probe")
                recs_cta  = get_feature_records(graph_cta,  idx_cta)

                # Standard: top-K by logit attribution, restricted to enc_layer < probe_layer
                # so both methods compete on the same feature pool (layers that can affect the probe)
                idx_logit  = get_topk_local_indices(
                    graph_logit, k, method="logit_weighted", max_enc_layer=args.probe_layer
                )
                recs_logit = get_feature_records(graph_logit, idx_logit)

                # Random: K random active features from CTA graph (control)
                n_feats   = len(graph_cta.selected_features)
                rand_idx  = torch.randperm(n_feats)[:min(k, n_feats)]
                recs_rand = get_feature_records(graph_cta, rand_idx)

                # --- Empirical ablation ---
                score_cta   = ablate_and_score(model, prompt, probe, recs_cta,   device)
                score_logit = ablate_and_score(model, prompt, probe, recs_logit, device)
                score_rand  = ablate_and_score(model, prompt, probe, recs_rand,  device)

                # Magnitude disruption: 1 - |score_ablated| / |score_base|
                # Positive  → ablation reduced the probe magnitude (concept disrupted)
                # Negative  → ablation increased the probe magnitude (concept reinforced)
                # Sign-independent, so positive/negative sentiment prompts are comparable.
                base_mag = abs(score_base) + 1e-8
                disrupt_cta   = 1.0 - abs(score_cta)   / base_mag
                disrupt_logit = 1.0 - abs(score_logit) / base_mag
                disrupt_rand  = 1.0 - abs(score_rand)  / base_mag

                print(
                    f"    K={k:>2}: "
                    f"disrupt_cta={disrupt_cta:+.3f}  "
                    f"disrupt_logit={disrupt_logit:+.3f}  "
                    f"disrupt_rand={disrupt_rand:+.3f}"
                )

                all_results.append({
                    "concept":          concept,
                    "prompt":           prompt,
                    "probe_layer":      args.probe_layer,
                    "k":                k,
                    "score_baseline":   score_base,
                    "score_cta":        score_cta,
                    "score_logit":      score_logit,
                    "score_rand":       score_rand,
                    "disrupt_cta":      disrupt_cta,
                    "disrupt_logit":    disrupt_logit,
                    "disrupt_rand":     disrupt_rand,
                    "n_cta_feats":      len(recs_cta),
                    "n_logit_feats":    len(recs_logit),
                })

    # Save JSON
    out_json = out_dir / "rq3_results.json"
    out_json.write_text(json.dumps(all_results, indent=2))
    print(f"\n[RQ3] Results saved → {out_json}")

    # Plot
    _plot(all_results, args.concepts, out_dir / "rq3_plot.png")

    return all_results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot(results: list[dict], concepts: list[str], save_path: Path):
    ncols = len(concepts)
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 5), squeeze=False)

    colors = {
        "cta":   ("#2196F3", "o-",  "CTA — probe-targeted"),
        "logit": ("#FF9800", "s--", "Standard — logit-targeted"),
        "rand":  ("#9E9E9E", "^:",  "Random (control)"),
    }

    for col, concept in enumerate(concepts):
        ax    = axes[0][col]
        rows  = [r for r in results if r["concept"] == concept]
        k_vals = sorted({r["k"] for r in rows})

        for key, (color, style, label) in colors.items():
            means = [
                np.mean([r[f"disrupt_{key}"] for r in rows if r["k"] == k])
                for k in k_vals
            ]
            sems = [
                np.std([r[f"disrupt_{key}"] for r in rows if r["k"] == k])
                / max(1, np.sqrt(sum(1 for r in rows if r["k"] == k)))
                for k in k_vals
            ]
            ax.plot(k_vals, means, style, color=color, label=label,
                    linewidth=2, markersize=7)
            ax.fill_between(
                k_vals,
                [m - s for m, s in zip(means, sems)],
                [m + s for m, s in zip(means, sems)],
                color=color, alpha=0.12,
            )

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.set_xlabel("K  (features ablated)", fontsize=12)
        ax.set_ylabel("Probe magnitude disruption  (↑ more faithful)", fontsize=12)
        ax.set_title(f"RQ3 — {concept.capitalize()}", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(k_vals)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[RQ3] Plot saved → {save_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser():
    p = argparse.ArgumentParser(
        description="RQ3: Causal faithfulness of probe-targeted attribution",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model",         default="google/gemma-2-2b")
    p.add_argument("--scan",          default="gemma-2-2b")
    p.add_argument("--probe_layer",   type=int,   default=18)
    p.add_argument("--concepts",      nargs="+",  default=["sentiment", "truthfulness"])
    p.add_argument("--max_prompts",   type=int,   default=5,
                   help="Max prompts per concept (more = more reliable, slower)")
    p.add_argument("--probe_min_acc", type=float, default=0.70)
    p.add_argument("--batch_size",    type=int,   default=128,
                   help="Backward-pass batch size for attribution (lower = less GPU memory)")
    p.add_argument("--out_dir",       default="outputs/rq3")
    p.add_argument("--device",        default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def main():
    args = _build_parser().parse_args()
    run_rq3(args)


if __name__ == "__main__":
    main()
