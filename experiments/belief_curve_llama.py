"""
Belief Curve — meta-llama/Llama-3.2-1B
=======================================
Computes per-layer mean probe score (true vs false) for all four concepts
and writes belief_curve.json to experiments/llama_probes/<concept>/.

The JSON format is identical to the one produced by belief_transition.py
(Gemma), so the same plotting scripts can be pointed at these files.

Centering: per-layer midpoint of mean_true and mean_false (threshold), same
as Gemma. L0-centering is applied at plot time by plot_belief_curves_overlay.py.

Usage
-----
    python experiments/belief_curve_llama.py --concept toxicity --device cuda
    python experiments/belief_curve_llama.py --concept all --device cuda
    python experiments/belief_curve_llama.py --concept truthfulness \\
        --got_files counterfact_true_false.csv cities.csv --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

MODEL_ID   = "meta-llama/Llama-3.2-1B"
SCAN_ID    = "mntss/clt-llama-3.2-1b-524k"
N_LAYERS   = 16
N_EXAMPLES = 200   # prompts per class for curve (same as Gemma default)
SEED       = 42

OUT_ROOT  = BASE / "experiments" / "llama_probes"
PROBE_DIR = OUT_ROOT  # probe_ckpt lives at OUT_ROOT/<concept>/probe_ckpt/

GOT_DEFAULT_FILES = ["counterfact_true_false.csv", "cities.csv"]


# ── Re-use data loaders from train_probes_llama ───────────────────────────────

from experiments.train_probes_llama import (
    load_toxicity_prompts,
    load_sentiment_prompts,
    load_reasoning_prompts,
    load_truthfulness_prompts,
)


def _load_data(concept: str, n: int,
               got_files: list[str] | None = None) -> tuple[list[str], list[str]]:
    if concept == "toxicity":
        prompts = load_toxicity_prompts(n, seed=SEED)
    elif concept == "sentiment":
        prompts = load_sentiment_prompts(n, seed=SEED)
    elif concept == "reasoning":
        prompts = load_reasoning_prompts(n, seed=SEED)
    elif concept == "truthfulness":
        prompts = load_truthfulness_prompts(n, seed=SEED,
                                            got_files=got_files or GOT_DEFAULT_FILES)
    else:
        raise ValueError(f"Unknown concept: {concept}")
    pos = [p for lab, p in prompts if lab == "pos"]
    neg = [p for lab, p in prompts if lab == "neg"]
    return pos, neg


# ── Re-use compute_belief_curve from belief_transition ────────────────────────

from experiments.belief_transition import compute_belief_curve


# ── Per-concept runner ────────────────────────────────────────────────────────

def run_concept(concept: str, model, base_model, device: str,
                got_files: list[str] | None = None) -> None:
    from cta.probe import LinearProbe

    out_dir   = OUT_ROOT / concept
    probe_dir = out_dir / "probe_ckpt"
    out_path  = out_dir / "belief_curve.json"

    print(f"\n{'='*60}")
    print(f"Concept: {concept.upper()}")
    print(f"{'='*60}")

    # Load probes
    probes: dict[int, object] = {}
    for L in range(N_LAYERS):
        layer_dir = probe_dir / f"layer_{L}"
        if (layer_dir / "probe_direction.pt").exists():
            probes[L] = LinearProbe.load(layer_dir, device=device)
    if not probes:
        print(f"  [skip] No probe checkpoints in {probe_dir}")
        return
    print(f"  Loaded {len(probes)} probe checkpoints")

    # Load data
    pos_sents, neg_sents = _load_data(concept, N_EXAMPLES, got_files)
    n = min(len(pos_sents), len(neg_sents))
    pos_sents, neg_sents = pos_sents[:n], neg_sents[:n]
    print(f"  Dataset: {n} pos + {n} neg examples")

    # Compute belief curve
    curve = compute_belief_curve(
        base_model, probes,
        pos_sents, neg_sents,
        device=device,
        n_examples=N_EXAMPLES,
    )

    decision_layer = curve["decision_layer"]
    delta = curve["layer_deltas"].get(str(decision_layer), 0.0)
    print(f"  Decision (belief) layer: L{decision_layer}  (Δ={delta:+.3f})")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(curve, indent=2))
    print(f"  Saved → {out_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

CONCEPTS = ["toxicity", "sentiment", "reasoning", "truthfulness"]


def main():
    p = argparse.ArgumentParser(description="Belief curves for Llama-3.2-1B probes")
    p.add_argument("--concept",   choices=CONCEPTS + ["all"], default="all")
    p.add_argument("--device",    default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--got_files", nargs="+", default=None,
                   metavar="FILE",
                   help="GoT CSV files for truthfulness "
                        f"(default: {GOT_DEFAULT_FILES})")
    args = p.parse_args()

    concepts = CONCEPTS if args.concept == "all" else [args.concept]

    from circuit_tracer import ReplacementModel
    print(f"Loading {MODEL_ID} ...")
    model      = ReplacementModel.from_pretrained(MODEL_ID, SCAN_ID, device=args.device)
    base_model = getattr(model, "model", model)
    model.eval()
    print(f"Model loaded. n_layers={model.cfg.n_layers}")

    for concept in concepts:
        gf = (args.got_files or GOT_DEFAULT_FILES) if concept == "truthfulness" else None
        run_concept(concept, model, base_model, args.device, gf)

    print("\nDone. Belief curves in:", OUT_ROOT)


if __name__ == "__main__":
    main()
