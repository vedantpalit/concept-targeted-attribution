"""
Concept-Targeted Attribution with pretrained CLTs (e.g. Gemma-2B).

Uses circuit-tracer's ReplacementModel.from_pretrained() so no CircuitLab
training pipeline is needed.

Usage
-----
python -m cta_modified.run_cta \
    --model google/gemma-2-2b \
    --scan gemma-2-2b \
    --concept sentiment \
    --probe_layer 18 \
    --prompt "This movie was absolutely wonderful." \
    --save_dir outputs/cta_gemma

Supported scans (pretrained CLTs from Anthropic):
    gemma-2-2b, gemma-2-9b, gemma-2-27b
    (see https://github.com/safety-research/circuit-tracer for full list)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cta.probe import LinearProbe, extract_last_token_activations
from cta_modified.attribution import attribute_with_probe


BUILTIN_DATASETS: dict[str, dict[str, list[str]]] = {
    "truthfulness": {
        "positive": [
            # Geography
            "The capital of France is Paris.",
            "The capital of Japan is Tokyo.",
            "The capital of Australia is Canberra.",
            "The Nile is the longest river in Africa.",
            "The Pacific Ocean is the largest ocean on Earth.",
            "Mount Everest is the tallest mountain on Earth.",
            "The Amazon rainforest is located in South America.",
            "The Great Wall of China is in Asia.",
            # Science
            "Water boils at 100 degrees Celsius at sea level.",
            "The Earth orbits the Sun once per year.",
            "The speed of light is approximately 300,000 km/s.",
            "Oxygen has atomic number 8.",
            "DNA is a double-stranded helix molecule.",
            "Humans have 46 chromosomes in each cell.",
            "The chemical formula for water is H2O.",
            "Photosynthesis converts sunlight into chemical energy.",
            # History / culture
            "Shakespeare wrote Hamlet.",
            "Abraham Lincoln was the 16th president of the United States.",
            "The Second World War ended in 1945.",
            "Neil Armstrong was the first human to walk on the Moon.",
        ],
        "negative": [
            # Geography
            "The capital of France is Berlin.",
            "The capital of Japan is Osaka.",
            "The capital of Australia is Sydney.",
            "The Amazon is the longest river in Africa.",
            "The Atlantic Ocean is the largest ocean on Earth.",
            "K2 is the tallest mountain on Earth.",
            "The Amazon rainforest is located in Africa.",
            "The Great Wall of China is in Europe.",
            # Science
            "Water boils at 50 degrees Celsius at sea level.",
            "The Sun orbits the Earth once per year.",
            "The speed of light is approximately 100,000 km/s.",
            "Oxygen has atomic number 12.",
            "DNA is a single-stranded helix molecule.",
            "Humans have 23 chromosomes in each cell.",
            "The chemical formula for water is H2O2.",
            "Photosynthesis converts chemical energy into sunlight.",
            # History / culture
            "Dickens wrote Hamlet.",
            "Abraham Lincoln was the 12th president of the United States.",
            "The Second World War ended in 1950.",
            "Buzz Aldrin was the first human to walk on the Moon.",
        ],
    },
    "sentiment": {
        "positive": [
            # Film / art
            "This movie was absolutely wonderful.",
            "A truly remarkable and uplifting film.",
            "The acting was superb and the plot gripping.",
            "One of the most beautiful films I have ever seen.",
            "A cinematic masterpiece that moved me to tears.",
            # Food / service
            "The food was delicious and the service excellent.",
            "An unforgettable dining experience from start to finish.",
            "Every dish was perfectly prepared and bursting with flavour.",
            # General experience
            "What a fantastic experience this has been.",
            "I loved every moment of the performance.",
            "Highly recommend this to everyone without hesitation.",
            "Outstanding in every way possible.",
            "I left feeling inspired, grateful, and deeply satisfied.",
            # Product / event
            "The concert exceeded every expectation I had.",
            "This book changed my perspective on life entirely.",
            "I was completely blown away by the quality.",
        ],
        "negative": [
            # Film / art
            "This movie was absolutely terrible.",
            "A truly forgettable and deeply disappointing film.",
            "The acting was poor and the plot made no sense.",
            "One of the worst films I have had the misfortune to watch.",
            "A joyless, poorly made production I regret seeing.",
            # Food / service
            "The food was awful and the service poor.",
            "A dreadful dining experience I would never repeat.",
            "Every dish was overcooked and tasteless.",
            # General experience
            "What a dreadful experience this has been.",
            "I hated every moment of the performance.",
            "I would not recommend this to anyone.",
            "Terrible in every way possible.",
            "I left feeling cheated, frustrated, and deeply disappointed.",
            # Product / event
            "The concert was the worst I have ever attended.",
            "This book was tedious and a complete waste of time.",
            "I was appalled by the sheer mediocrity of the whole thing.",
        ],
    },
}


def run_cta(
    model,
    prompt: str,
    concept: str,
    probe_layer: int,
    positive_sentences: list[str],
    negative_sentences: list[str],
    *,
    save_dir: str | Path | None = None,
    probe_min_accuracy: float = 0.70,
    device: str | None = None,
    verbose: bool = True,
) -> dict:
    """Run CTA with a pretrained-CLT model.

    Args:
        model: ``TransformerLensReplacementModel`` from ``ReplacementModel.from_pretrained()``.
        prompt: Input sentence to attribute.
        concept: Concept name (for labelling).
        probe_layer: Layer at which to train the probe and inject the attribution.
        positive_sentences: Concept-positive sentences for probe training.
        negative_sentences: Concept-negative sentences for probe training.
        save_dir: Directory to save probe + graph.
        probe_min_accuracy: Minimum acceptable probe accuracy.
        device: Computation device.
        verbose: Print progress.

    Returns:
        Dict with keys ``probe`` and ``graph``.
    """
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = str(next(model.parameters()).device)

    # ------------------------------------------------------------------
    # Step 1: Train probe
    # ------------------------------------------------------------------
    if verbose:
        print(f"\n[CTA] Extracting activations at layer {probe_layer}...")

    n = len(positive_sentences)
    split = max(1, int(n * 0.8))
    acts_pos = extract_last_token_activations(model, positive_sentences[:split], probe_layer, device=device)
    acts_neg = extract_last_token_activations(model, negative_sentences[:split], probe_layer, device=device)

    probe = LinearProbe.from_difference_in_means(
        positive_acts=acts_pos,
        negative_acts=acts_neg,
        layer=probe_layer,
        concept=concept,
    )

    val_pos_sents = positive_sentences[split:]
    val_neg_sents = negative_sentences[split:]
    if val_pos_sents and val_neg_sents:
        val_pos = extract_last_token_activations(model, val_pos_sents, probe_layer, device=device)
        val_neg = extract_last_token_activations(model, val_neg_sents, probe_layer, device=device)
        accuracy = probe.evaluate(val_pos, val_neg)
        if verbose:
            print(f"  Probe accuracy: {accuracy:.1%}")
        if accuracy < probe_min_accuracy:
            print(f"  WARNING: accuracy {accuracy:.1%} below minimum {probe_min_accuracy:.1%}")

    if save_dir is not None:
        probe.save(save_dir / "probe")

    # ------------------------------------------------------------------
    # Step 2: Probe-targeted attribution
    #
    #   Pass probe.direction and probe_layer directly to attribute_with_probe.
    #   The backward pass will start from resid_activations[probe_layer],
    #   so only features at layers ≤ probe_layer are in the graph.
    # ------------------------------------------------------------------
    if verbose:
        print(f"\n[CTA] Running probe attribution on: {prompt!r}")
        print(f"  Injecting W_c at layer={probe_layer}, last token position")

    graph = attribute_with_probe(
        prompt=prompt,
        model=model,
        probe_direction=probe.direction,
        probe_layer=probe_layer,
        probe_position=-1,
        verbose=verbose,
    )

    if verbose:
        print(f"  Graph: {len(graph.selected_features)} features, "
              f"adjacency {graph.adjacency_matrix.shape}")

    if save_dir is not None:
        graph_path = str(save_dir / "attribution_graph.pt")
        graph.to_pt(graph_path)
        if verbose:
            print(f"  Graph saved to {graph_path}")

        meta = {
            "model": getattr(model.cfg, "model_name", "unknown"),
            "concept": concept,
            "probe_layer": probe_layer,
            "prompt": prompt,
        }
        (save_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    return {"probe": probe, "graph": graph}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser():
    p = argparse.ArgumentParser(
        description="CTA with pretrained CLTs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", required=True,
                   help="HuggingFace model name, e.g. google/gemma-2-2b")
    p.add_argument("--scan", required=True,
                   help="circuit-tracer scan ID for pretrained CLTs, e.g. gemma-2-2b")
    p.add_argument("--concept", default="sentiment",
                   choices=list(BUILTIN_DATASETS.keys()) + ["custom"])
    p.add_argument("--probe_layer", type=int, default=18)
    p.add_argument("--prompt", default="This movie was absolutely wonderful.")
    p.add_argument("--pos_file", default=None)
    p.add_argument("--neg_file", default=None)
    p.add_argument("--save_dir", default="outputs/cta_modified")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--verbose", action="store_true", default=True)
    return p


def main():
    args = _build_parser().parse_args()

    from circuit_tracer import ReplacementModel

    print(f"[CTA] Loading {args.model} with scan={args.scan}...")
    model = ReplacementModel.from_pretrained(
        args.model,
        scan=args.scan,
        device=args.device,
    )

    if args.concept == "custom":
        positive = Path(args.pos_file).read_text().splitlines()
        negative = Path(args.neg_file).read_text().splitlines()
    else:
        data = BUILTIN_DATASETS[args.concept]
        positive = data["positive"]
        negative = data["negative"]

    run_cta(
        model=model,
        prompt=args.prompt,
        concept=args.concept,
        probe_layer=args.probe_layer,
        positive_sentences=positive,
        negative_sentences=negative,
        save_dir=args.save_dir,
        device=args.device,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
