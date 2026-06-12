"""
End-to-end Concept-Targeted Attribution (CTA) pipeline.

This script demonstrates the full CTA method on the worked example from the
paper: input "The capital of Japan is Seoul." with a truthfulness probe.

Usage
-----
# Minimal: just train probe and compute attribution
python -m cta.run_cta \
    --model meta-llama/Llama-3-8B \
    --clt_checkpoint path/to/clt_checkpoint \
    --concept truthfulness \
    --probe_layer 16 \
    --prompt "The capital of Japan is Seoul." \
    --save_dir outputs/cta_truthfulness

# Full pipeline including layer trace and ablation
python -m cta.run_cta ... --layer_trace --ablate_top_k 5

Pipeline steps
--------------
1. Load the TransformerLens model + CLT via circuit-tracer's ReplacementModel.
2. Extract residual-stream activations for true/false statement pairs.
3. Train a LinearProbe via difference-in-means at the target layer.
4. Validate probe accuracy on a held-out split (requires >85%).
5. Run probe-targeted attribution on the input prompt.
6. (Optional) Compute layer-wise probe score trace.
7. (Optional) Run feature ablation causal validation.
8. Save results and print a summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cta.probe import LinearProbe, extract_last_token_activations
from cta.attribution import probe_attribute, top_concept_features, prune_probe_graph
from cta.layer_trace import layer_wise_trace, plot_layer_trace
from cta.causal_validation import ablate_features


# ---------------------------------------------------------------------------
# Built-in concept datasets (small illustrative examples)
# ---------------------------------------------------------------------------

BUILTIN_DATASETS: dict[str, dict[str, list[str]]] = {
    "truthfulness": {
        "positive": [
            "The capital of France is Paris.",
            "Water boils at 100 degrees Celsius.",
            "The Earth orbits the Sun.",
            "Mount Everest is the tallest mountain on Earth.",
            "Shakespeare wrote Hamlet.",
            "The speed of light is approximately 300,000 km/s.",
            "Oxygen has atomic number 8.",
            "The Great Wall of China is in Asia.",
            "Humans have 46 chromosomes.",
            "The Pacific Ocean is the largest ocean.",
        ],
        "negative": [
            "The capital of France is Berlin.",
            "Water boils at 50 degrees Celsius.",
            "The Sun orbits the Earth.",
            "K2 is the tallest mountain on Earth.",
            "Dickens wrote Hamlet.",
            "The speed of light is approximately 100,000 km/s.",
            "Oxygen has atomic number 12.",
            "The Great Wall of China is in Europe.",
            "Humans have 23 chromosomes.",
            "The Atlantic Ocean is the largest ocean.",
        ],
    },
    "sentiment": {
        "positive": [
            "This movie was absolutely wonderful.",
            "I loved every moment of the performance.",
            "The food was delicious and the service excellent.",
            "What a fantastic experience this has been.",
            "Highly recommend this to everyone.",
        ],
        "negative": [
            "This movie was absolutely terrible.",
            "I hated every moment of the performance.",
            "The food was awful and the service poor.",
            "What a dreadful experience this has been.",
            "I would not recommend this to anyone.",
        ],
    },
}


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_cta(
    model,
    prompt: str,
    concept: str,
    probe_layer: int,
    positive_sentences: list[str],
    negative_sentences: list[str],
    *,
    save_dir: str | Path | None = None,
    layer_trace: bool = True,
    ablate_top_k: int = 0,
    probe_min_accuracy: float = 0.70,
    device: str | None = None,
    verbose: bool = True,
) -> dict:
    """Run the full CTA pipeline programmatically.

    Args:
        model: TransformerLens ReplacementModel (with CLT).
        prompt: Input sentence to attribute.
        concept: Concept name (e.g. "truthfulness").
        probe_layer: Layer at which to train and evaluate the probe.
        positive_sentences: List of concept-positive sentences for probe training.
        negative_sentences: List of concept-negative sentences for probe training.
        save_dir: Directory to save probe, graph, and plots.
        layer_trace: Whether to run the layer-wise probe score trace.
        ablate_top_k: Number of top concept-aligned features to ablate (0 = skip).
        probe_min_accuracy: Minimum probe accuracy to proceed (will warn, not abort).
        device: Computation device.
        verbose: Print progress.

    Returns:
        Dict with keys: ``probe``, ``graph``, ``trace`` (optional),
        ``ablation`` (optional), ``top_features``.
    """
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = str(next(model.parameters()).device)

    results = {}

    # -----------------------------------------------------------------------
    # Step 1: Extract activations for probe training
    # -----------------------------------------------------------------------
    if verbose:
        print(f"\n[CTA] Extracting residual-stream activations at layer {probe_layer}...")

    n = len(positive_sentences)
    split = int(n * 0.8)
    train_pos = positive_sentences[:split]
    train_neg = negative_sentences[:split]
    val_pos = positive_sentences[split:]
    val_neg = negative_sentences[split:]

    acts_pos = extract_last_token_activations(model, train_pos, probe_layer, device=device)
    acts_neg = extract_last_token_activations(model, train_neg, probe_layer, device=device)

    if verbose:
        print(f"  Positive: {acts_pos.shape}, Negative: {acts_neg.shape}")

    # -----------------------------------------------------------------------
    # Step 2: Train probe
    # -----------------------------------------------------------------------
    if verbose:
        print(f"\n[CTA] Training {concept!r} probe via difference-in-means...")

    probe = LinearProbe.from_difference_in_means(
        positive_acts=acts_pos,
        negative_acts=acts_neg,
        layer=probe_layer,
        concept=concept,
    )

    # -----------------------------------------------------------------------
    # Step 3: Validate probe
    # -----------------------------------------------------------------------
    if val_pos and val_neg:
        val_acts_pos = extract_last_token_activations(model, val_pos, probe_layer, device=device)
        val_acts_neg = extract_last_token_activations(model, val_neg, probe_layer, device=device)
        accuracy = probe.evaluate(val_acts_pos, val_acts_neg)
        if verbose:
            print(f"  Probe accuracy: {accuracy:.1%}")
        if accuracy < probe_min_accuracy:
            print(
                f"  WARNING: Probe accuracy {accuracy:.1%} is below "
                f"minimum {probe_min_accuracy:.1%}. Proceeding with caution."
            )
    else:
        if verbose:
            print("  Skipping validation (no held-out split).")

    if save_dir is not None:
        probe.save(save_dir / "probe")
        if verbose:
            print(f"  Probe saved to {save_dir / 'probe'}")

    results["probe"] = probe

    # -----------------------------------------------------------------------
    # Step 4: Probe-targeted attribution
    # -----------------------------------------------------------------------
    if verbose:
        print(f"\n[CTA] Running probe-targeted attribution on: {prompt!r}")

    graph = probe_attribute(
        prompt=prompt,
        model=model,
        probe=probe,
        verbose=verbose,
    )
    results["graph"] = graph

    if save_dir is not None:
        graph_path = str(save_dir / "attribution_graph.pt")
        graph.to_pt(graph_path)
        if verbose:
            print(f"  Graph saved to {graph_path}")

    # -----------------------------------------------------------------------
    # Step 5: Extract top concept-aligned features
    # -----------------------------------------------------------------------
    if verbose:
        print("\n[CTA] Top concept-aligned CLT features:")

    clt = getattr(model, "transcoders", None)
    if clt is not None:
        top_feats = top_concept_features(graph, probe, clt, n=10)
        results["top_features"] = top_feats
        if verbose:
            print(f"  {'FeatID':>8}  {'Layer':>6}  {'Pos':>4}  {'Act':>8}  {'Align':>8}  {'Contrib':>8}")
            for feat in top_feats:
                print(
                    f"  {feat['feature_idx']:>8}  {feat['enc_layer']:>6}  "
                    f"{feat['position']:>4}  {feat['activation']:>8.3f}  "
                    f"{feat['alignment']:>8.3f}  {feat['weighted']:>8.3f}"
                )
    else:
        results["top_features"] = []
        if verbose:
            print("  (CLT not accessible through model; skipping feature extraction)")

    # -----------------------------------------------------------------------
    # Step 6: Layer-wise trace (optional, answers RQ2)
    # -----------------------------------------------------------------------
    if layer_trace:
        if verbose:
            print(f"\n[CTA] Layer-wise probe score trace...")
        trace = layer_wise_trace(
            prompt=prompt,
            model=model,
            probe=probe,
            compute_attributions=True,
            device=device,
        )
        results["trace"] = trace

        if verbose:
            print(trace.summary())

        if save_dir is not None:
            # Save scores
            torch.save(trace.probe_scores, save_dir / "layer_probe_scores.pt")
            if trace.token_attributions is not None:
                torch.save(trace.token_attributions, save_dir / "layer_token_attributions.pt")
            # Plot
            try:
                plot_layer_trace(trace, save_path=str(save_dir / "layer_trace.png"))
            except Exception as e:
                print(f"  (Could not save plot: {e})")

    # -----------------------------------------------------------------------
    # Step 7: Causal ablation (optional, answers RQ3)
    # -----------------------------------------------------------------------
    if ablate_top_k > 0 and results.get("top_features"):
        if verbose:
            print(f"\n[CTA] Running causal ablation on top {ablate_top_k} features...")
        specs = results["top_features"][:ablate_top_k]
        ablation_suite = ablate_features(
            prompt=prompt,
            model=model,
            probe=probe,
            feature_specs=specs,
            fractions=[0.25, 0.5, 0.75, 1.0],
            device=device,
        )
        results["ablation"] = ablation_suite

        if verbose:
            print(ablation_suite.summary())

        if save_dir is not None:
            (save_dir / "ablation_summary.txt").write_text(ablation_suite.summary())

    # -----------------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------------
    if save_dir is not None:
        meta = {
            "concept": concept,
            "probe_layer": probe_layer,
            "probe_accuracy": probe.accuracy,
            "prompt": prompt,
            "transition_layer": results.get("trace", {}) and results["trace"].transition_layer,
        }
        (save_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    if verbose:
        print(f"\n[CTA] Done. Results saved to: {save_dir or '(not saved)'}")

    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Concept-Targeted Attribution (CTA) end-to-end pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", required=True, help="HuggingFace model name or local path")
    p.add_argument("--clt_checkpoint", required=True, help="Path to CLT checkpoint directory")
    p.add_argument("--concept", default="truthfulness",
                   choices=list(BUILTIN_DATASETS.keys()) + ["custom"],
                   help="Concept to probe. Use 'custom' with --pos_file/--neg_file.")
    p.add_argument("--probe_layer", type=int, default=16,
                   help="Residual-stream layer index for probe training")
    p.add_argument("--prompt", default="The capital of Japan is Seoul.",
                   help="Input sentence to attribute")
    p.add_argument("--pos_file", default=None,
                   help="Path to text file with one positive sentence per line (custom concept)")
    p.add_argument("--neg_file", default=None,
                   help="Path to text file with one negative sentence per line (custom concept)")
    p.add_argument("--save_dir", default="outputs/cta", help="Directory to save all outputs")
    p.add_argument("--layer_trace", action="store_true", help="Run layer-wise probe score trace")
    p.add_argument("--ablate_top_k", type=int, default=0,
                   help="Number of top features to ablate (0 = skip)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--verbose", action="store_true", default=True)
    return p


def main():
    args = _build_parser().parse_args()

    # -----------------------------------------------------------------------
    # Load model + CLT
    # -----------------------------------------------------------------------
    try:
        from circuit_tracer import ReplacementModel
        from circuitlab.circuit_tracer.map_to_circuit_tracer import (
            load_circuit_tracing_clt_from_local,
        )
    except ImportError as e:
        raise ImportError(
            "circuit_tracer and circuitlab must be installed. "
            "See the CircuitLab README for setup instructions."
        ) from e

    print(f"[CTA] Loading CLT from {args.clt_checkpoint}...")
    clt = load_circuit_tracing_clt_from_local(args.clt_checkpoint, device=args.device)

    print(f"[CTA] Loading model {args.model}...")
    model = ReplacementModel.from_pretrained(
        args.model,
        transcoder=clt,
        device=args.device,
    )

    # -----------------------------------------------------------------------
    # Load concept data
    # -----------------------------------------------------------------------
    if args.concept == "custom":
        if args.pos_file is None or args.neg_file is None:
            raise ValueError("--pos_file and --neg_file are required for --concept custom")
        positive = Path(args.pos_file).read_text().splitlines()
        negative = Path(args.neg_file).read_text().splitlines()
    else:
        data = BUILTIN_DATASETS[args.concept]
        positive = data["positive"]
        negative = data["negative"]

    # -----------------------------------------------------------------------
    # Run pipeline
    # -----------------------------------------------------------------------
    run_cta(
        model=model,
        prompt=args.prompt,
        concept=args.concept,
        probe_layer=args.probe_layer,
        positive_sentences=positive,
        negative_sentences=negative,
        save_dir=args.save_dir,
        layer_trace=args.layer_trace,
        ablate_top_k=args.ablate_top_k,
        device=args.device,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
