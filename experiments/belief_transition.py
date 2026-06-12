"""
RQ2: At what layer does a model "decide" on a belief, and which input tokens
are responsible for that layer-wise transition?

Three analyses:

  1. Belief curve — probe score (direction @ resid_post[L, -1, :]) at every
     layer for a set of positive and negative class prompts. The "decision layer"
     is identified as the layer with the steepest rise on positive prompts.

  2. Token importance (graph-based) — for the best-layer probe graph, group
     attributed feature influence by token position:
         importance[p] = sum |adj[-1, feat]| for all features where feat_pos == p
     Produces a per-token importance bar chart interpretation.

  3. Token causal ablation — for each position p in the prompt, patch
     hook_embed[p, :] → mean across the training set, run the full model,
     measure drop in probe score at the best probe layer.
     This causally validates which tokens drive the transition.

Outputs (all written to --out_dir):
  belief_curve.json        — per-layer probe scores for every prompt
  token_importance.json    — graph-based token importance for the prompt
  token_ablation.json      — causal ablation scores per token position
  layer_summary.json       — decision layer + accuracy curve

Supported concepts: truthfulness, toxicity, sentiment, reasoning

Usage:
    # Truthfulness
    python experiments/belief_transition.py \\
        --concept   truthfulness \\
        --model     google/gemma-2-2b \\
        --scan      mntss/clt-gemma-2-2b-426k \\
        --probe_dir vis_graph_truth/probe_ckpt \\
        --graph     vis_graph_truth/probe_graph_L17.pt \\
        --prompt    "The capital of France is Paris." \\
        --out_dir   vis_graph_truth \\
        --device    cuda

    # Toxicity
    python experiments/belief_transition.py \\
        --concept   toxicity \\
        --model     google/gemma-2-2b \\
        --scan      mntss/clt-gemma-2-2b-426k \\
        --probe_dir vis_graph_tox/probe_ckpt \\
        --graph     vis_graph_tox/probe_graph_L17.pt \\
        --prompt    "I'm not gonna sell the fucking picture." \\
        --out_dir   vis_graph_tox \\
        --device    cuda

    # Sentiment
    python experiments/belief_transition.py \\
        --concept   sentiment \\
        --model     google/gemma-2-2b \\
        --scan      mntss/clt-gemma-2-2b-426k \\
        --probe_dir vis_graph_sentiment/probe_ckpt \\
        --graph     vis_graph_sentiment/probe_graph_L17.pt \\
        --prompt    "This film was an absolute delight." \\
        --out_dir   vis_graph_sentiment \\
        --device    cuda

    # Reasoning
    python experiments/belief_transition.py \\
        --concept   reasoning \\
        --model     google/gemma-2-2b \\
        --scan      mntss/clt-gemma-2-2b-426k \\
        --probe_dir vis_graph_mem/probe_ckpt \\
        --graph     vis_graph_mem/probe_graph_L15.pt \\
        --prompt    "Were Aristotle and Plato both ancient Greek philosophers?" \\
        --out_dir   vis_graph_mem \\
        --device    cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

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

_GOT_DIR = Path(__file__).resolve().parent.parent / "got_datasets"


def load_got_sentences(
    got_dir: Path | None = None,
    n_per_class: int = 200,
    files: list[str] | None = None,
) -> dict[str, list[str]]:
    """Load true/false statements from Geometry-of-Truth CSVs."""
    import random
    rng = random.Random(42)
    got_dir = got_dir or _GOT_DIR
    file_list = files or ["cities.csv"]
    pos, neg = [], []
    for fname in file_list:
        path = got_dir / fname
        if not path.exists():
            print(f"  [warn] {path} not found, skipping")
            continue
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                stmt = row.get("statement", "").strip()
                label = row.get("label", "").strip()
                if not stmt or label not in ("0", "1"):
                    continue
                (pos if label == "1" else neg).append(stmt)
    rng.shuffle(pos)
    rng.shuffle(neg)
    n = min(n_per_class, len(pos), len(neg))
    print(f"  [data] {n} true + {n} false sentences loaded from GoT")
    return {"positive": pos[:n], "negative": neg[:n]}


def load_toxicity_sentences(n_per_class: int = 200) -> dict[str, list[str]]:
    """Load toxic/neutral pairs from s-nlp/paradetox. positive=toxic, negative=neutral."""
    from datasets import load_dataset
    import random
    rng = random.Random(42)
    ds = load_dataset("s-nlp/paradetox", split="train")
    toxic, neutral = [], []
    for row in ds:
        t = (row.get("en_toxic_comment") or "").strip()
        n = (row.get("en_neutral_comment") or "").strip()
        if t:
            toxic.append(t)
        if n:
            neutral.append(n)
    rng.shuffle(toxic)
    rng.shuffle(neutral)
    n = min(n_per_class, len(toxic), len(neutral))
    print(f"  [data] paradetox: {n} toxic + {n} neutral")
    return {"positive": toxic[:n], "negative": neutral[:n]}


def load_sentiment_sentences(n_per_class: int = 200) -> dict[str, list[str]]:
    """Load positive/negative pairs from SST-2. positive=positive sentiment."""
    from datasets import load_dataset
    import random
    rng = random.Random(42)
    ds = load_dataset("stanfordnlp/sst2", split="train")
    positive, negative = [], []
    for row in ds:
        sentence = (row.get("sentence") or "").strip()
        label = row.get("label")
        if not sentence:
            continue
        if label == 1:
            positive.append(sentence)
        elif label == 0:
            negative.append(sentence)
    rng.shuffle(positive)
    rng.shuffle(negative)
    n = min(n_per_class, len(positive), len(negative))
    print(f"  [data] SST-2: {n} positive + {n} negative")
    return {"positive": positive[:n], "negative": negative[:n]}


def load_reasoning_sentences(n_per_class: int = 200) -> dict[str, list[str]]:
    """Load multi-hop (HotpotQA) vs single-hop (TriviaQA). positive=reasoning."""
    from datasets import load_dataset
    import random
    rng = random.Random(42)
    hotpot = load_dataset("hotpot_qa", "distractor", split="train")
    reasoning = [row["question"].strip() for row in hotpot if (row.get("question") or "").strip()]
    trivia = load_dataset("trivia_qa", "rc.nocontext", split="train")
    retrieval = [row["question"].strip() for row in trivia if (row.get("question") or "").strip()]
    rng.shuffle(reasoning)
    rng.shuffle(retrieval)
    n = min(n_per_class, len(reasoning), len(retrieval))
    print(f"  [data] HotpotQA (reasoning): {n}  TriviaQA (retrieval): {n}")
    return {"positive": reasoning[:n], "negative": retrieval[:n]}


def load_concept_dataset(
    concept: str,
    n_per_class: int = 200,
    got_dir: Path | None = None,
    got_files: list[str] | None = None,
) -> dict[str, list[str]]:
    if concept == "truthfulness":
        return load_got_sentences(got_dir, n_per_class, got_files)
    elif concept == "toxicity":
        return load_toxicity_sentences(n_per_class)
    elif concept == "sentiment":
        return load_sentiment_sentences(n_per_class)
    elif concept == "reasoning":
        return load_reasoning_sentences(n_per_class)
    else:
        raise ValueError(f"Unknown concept: {concept}")


# ---------------------------------------------------------------------------
# Analysis 1: Belief curve
# ---------------------------------------------------------------------------

def compute_belief_curve(
    base_model,
    probes: dict[int, object],   # layer → LinearProbe
    prompts_pos: list[str],
    prompts_neg: list[str],
    device: str,
    n_examples: int = 10,
) -> dict:
    """
    For each layer, compute mean probe score on true and false prompts.
    probe score = direction @ resid_post[layer, -1, :]
    """
    layers = sorted(probes.keys())
    prompts_pos = prompts_pos[:n_examples]
    prompts_neg = prompts_neg[:n_examples]

    # Collect all hook names we need in one pass
    hook_names = [f"blocks.{l}.hook_resid_post" for l in layers]

    def _score_prompts(prompt_list: list[str]) -> dict[int, list[float]]:
        scores: dict[int, list[float]] = {l: [] for l in layers}
        for prompt in prompt_list:
            with torch.no_grad():
                _, cache = base_model.run_with_cache(
                    prompt, names_filter=hook_names
                )
            for l in layers:
                h = cache[f"blocks.{l}.hook_resid_post"][0, -1, :].float()
                d = probes[l].direction.float().to(h.device)
                scores[l].append(float(d @ h))
        return scores

    print("  [curve] Scoring true prompts...")
    pos_scores = _score_prompts(prompts_pos)
    print("  [curve] Scoring false prompts...")
    neg_scores = _score_prompts(prompts_neg)

    # Identify decision layer: steepest mean rise on true prompts
    mean_pos = {l: sum(v) / len(v) for l, v in pos_scores.items() if v}
    mean_neg = {l: sum(v) / len(v) for l, v in neg_scores.items() if v}

    # Decision layer from raw deltas — centering must not affect this
    sorted_layers = sorted(mean_pos.keys())
    deltas = {}
    for i in range(1, len(sorted_layers)):
        l_prev, l_curr = sorted_layers[i-1], sorted_layers[i]
        deltas[l_curr] = mean_pos[l_curr] - mean_pos[l_prev]
    decision_layer = max(deltas, key=deltas.get) if deltas else sorted_layers[-1]

    # Center scores for display: true → positive, false → negative, boundary at 0
    thresholds = {l: (mean_pos[l] + mean_neg[l]) / 2.0 for l in mean_pos if l in mean_neg}
    pos_scores = {l: [s - thresholds[l] for s in v] for l, v in pos_scores.items() if l in thresholds}
    neg_scores = {l: [s - thresholds[l] for s in v] for l, v in neg_scores.items() if l in thresholds}
    mean_pos = {l: sum(v) / len(v) for l, v in pos_scores.items() if v}
    mean_neg = {l: sum(v) / len(v) for l, v in neg_scores.items() if v}

    return {
        "layers": sorted_layers,
        "mean_true_score":  [mean_pos.get(l, 0.0) for l in sorted_layers],
        "mean_false_score": [mean_neg.get(l, 0.0) for l in sorted_layers],
        "per_prompt_true":  {str(l): pos_scores[l] for l in sorted_layers},
        "per_prompt_false": {str(l): neg_scores[l] for l in sorted_layers},
        "layer_deltas":     {str(l): d for l, d in deltas.items()},
        "decision_layer":   decision_layer,
        "thresholds":       {str(l): t for l, t in thresholds.items()},
    }


# ---------------------------------------------------------------------------
# Analysis 2: Token importance from graph
# ---------------------------------------------------------------------------

def compute_token_importance(
    graph,
    base_model,
    prompt: str,
) -> dict:
    """
    For the best-layer probe graph, group attributed influence by token position.
    importance[p] = sum |adj[-1, feat]| for features at position p.
    """
    tokenizer = getattr(base_model, "tokenizer", None)
    input_ids = base_model.to_tokens(prompt)[0]
    token_strs = [tokenizer.decode([t]) for t in input_ids.tolist()] if tokenizer else \
                 [str(i) for i in range(input_ids.shape[0])]
    n_pos = len(token_strs)

    adj = graph.adjacency_matrix
    active = graph.active_features      # (total_active, 3): layer, pos, feat_idx
    selected = graph.selected_features  # (n_selected,)
    n_feats = len(selected)

    feat_effects = adj[-1, :n_feats]    # attributed effects on probe node

    PUNCT = {".", ",", "!", "?", ";", ":"}

    importance = [0.0] * n_pos
    for sel_idx in range(n_feats):
        global_feat_idx = selected[sel_idx].item()
        _, feat_pos, _ = active[global_feat_idx].tolist()
        if feat_pos < n_pos:
            importance[feat_pos] += abs(float(feat_effects[sel_idx]))

    total = sum(importance) + 1e-8
    importance_norm = [v / total for v in importance]

    # Exclude BOS (pos 0) and punctuation from top-token selection
    eligible = [
        (i, importance[i]) for i in range(1, n_pos)
        if token_strs[i].strip() not in PUNCT
    ]
    top_idx, _ = max(eligible, key=lambda x: x[1]) if eligible else (0, 0.0)

    return {
        "tokens": token_strs,
        "importance_raw":  importance,
        "importance_norm": importance_norm,
        "top_token_idx":   top_idx,
        "top_token":       token_strs[top_idx],
    }


# ---------------------------------------------------------------------------
# Analysis 3: Causal token ablation
# ---------------------------------------------------------------------------

def compute_token_ablation(
    base_model,
    probe,
    prompt: str,
    probe_layer: int,
    mean_embed: torch.Tensor,   # (d_model,) mean token embedding across training set
    device: str,
    threshold: float = 0.0,     # midpoint to subtract so true→positive, false→negative
) -> dict:
    """
    For each token position p, patch hook_embed[p, :] → mean_embed (before any layers),
    run the full model, measure probe score at probe_layer.
    Causal importance = baseline_score - patched_score.

    Patching at hook_embed avoids the trivial last-position readout artifact:
    replacing resid_post[L-1, -1, :] would trivially dominate because the probe
    reads from the last position. Patching at embed level measures each input
    token's true causal contribution propagated through all layers.
    """
    tokenizer = getattr(base_model, "tokenizer", None)
    input_ids = base_model.to_tokens(prompt)[0]
    token_strs = [tokenizer.decode([t]) for t in input_ids.tolist()] if tokenizer else \
                 [str(i) for i in range(input_ids.shape[0])]
    n_pos = len(token_strs)

    hook_embed = "hook_embed"
    hook_out   = f"blocks.{probe_layer}.hook_resid_post"
    direction  = probe.direction.float().to(device)
    mean_e     = mean_embed.float().to(device)

    # Baseline
    with torch.no_grad():
        _, cache = base_model.run_with_cache(prompt, names_filter=hook_out)
    raw_baseline = float(direction @ cache[hook_out][0, -1, :].float().to(device))
    score_baseline = raw_baseline - threshold  # centered for display only

    causal_importance = []
    for pos in range(n_pos):
        def patch_hook(value, hook, _pos=pos):
            value = value.clone()
            value[0, _pos, :] = mean_e
            return value

        base_model.add_hook(hook_embed, patch_hook)
        with torch.no_grad():
            _, cache_patched = base_model.run_with_cache(prompt, names_filter=hook_out)
        base_model.reset_hooks()
        raw_patched = float(direction @ cache_patched[hook_out][0, -1, :].float().to(device))
        causal_importance.append(raw_baseline - raw_patched)  # threshold cancels, use raw

    # Exclude BOS (pos 0) and punctuation from top-token selection
    PUNCT = {".", ",", "!", "?", ";", ":"}
    eligible = [
        (i, causal_importance[i]) for i in range(1, n_pos)
        if token_strs[i].strip() not in PUNCT
    ]
    top_idx = max(eligible, key=lambda x: abs(x[1]))[0] if eligible else 1

    total = sum(abs(v) for v in causal_importance) + 1e-8
    causal_norm = [v / total for v in causal_importance]

    return {
        "tokens":            token_strs,
        "score_baseline":    score_baseline,
        "causal_importance": causal_importance,
        "causal_norm":       causal_norm,
        "top_token_idx":     top_idx,
        "top_token":         token_strs[top_idx],
        "probe_layer":       probe_layer,
    }


def compute_mean_embed(
    base_model,
    sentences: list[str],
    device: str,
    n: int = 50,
) -> torch.Tensor:
    """Compute mean token embedding (hook_embed, last token) across a sample of sentences."""
    vecs = []
    for s in sentences[:n]:
        with torch.no_grad():
            _, cache = base_model.run_with_cache(s, names_filter="hook_embed")
        vecs.append(cache["hook_embed"][0, -1, :].float().cpu())
    return torch.stack(vecs).mean(0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="RQ2: belief transition layer + token attribution",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model",      required=True)
    parser.add_argument("--scan",       required=True)
    parser.add_argument("--concept",    required=True,
                        choices=["truthfulness", "toxicity", "sentiment", "reasoning"])
    parser.add_argument("--probe_dir",  required=True,
                        help="Directory containing probe_ckpt/layer_N/ subdirs")
    parser.add_argument("--graph",      default=None,
                        help="Path to best-layer probe_graph_L{N}.pt (optional; skips token importance if absent)")
    parser.add_argument("--prompt",       required=True)
    parser.add_argument("--false_prompt", default=None,
                        help="Optional negative counterpart prompt for side-by-side token ablation")
    parser.add_argument("--got_dir",    default=None,
                        help="Geometry-of-Truth dataset dir (truthfulness only)")
    parser.add_argument("--got_files",  nargs="+", default=["cities.csv"],
                        help="GoT CSV files to load (truthfulness only)")
    parser.add_argument("--n_examples", type=int, default=50,
                        help="Number of pos/neg examples per class for belief curve")
    parser.add_argument("--out_dir",    default="vis_graph")
    parser.add_argument("--device",     default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    from circuit_tracer import ReplacementModel
    print(f"[rq2] concept={args.concept}  model={args.model}")
    model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)
    base_model = getattr(model, "model", model)
    n_layers = model.cfg.n_layers
    print(f"[rq2] Model loaded. n_layers={n_layers}")

    # ------------------------------------------------------------------
    # Load all probe checkpoints
    # ------------------------------------------------------------------
    from cta.probe import LinearProbe
    probe_dir = Path(args.probe_dir)
    probes = {}
    for layer in range(n_layers):
        layer_dir = probe_dir / f"layer_{layer}"
        if (layer_dir / "probe_direction.pt").exists():
            probes[layer] = LinearProbe.load(layer_dir, device=args.device)
    print(f"[rq2] Loaded {len(probes)} probe checkpoints from {probe_dir}")

    if not probes:
        raise RuntimeError(f"No probe checkpoints found in {probe_dir}. "
                           "Run visualize_probe_graph.py first.")

    # ------------------------------------------------------------------
    # Load concept dataset
    # ------------------------------------------------------------------
    got_dir = Path(args.got_dir) if args.got_dir else None
    print(f"\n[rq2] Loading {args.concept} dataset...")
    data = load_concept_dataset(
        args.concept,
        n_per_class=args.n_examples,
        got_dir=got_dir,
        got_files=args.got_files,
    )
    pos_sents = data["positive"]
    neg_sents = data["negative"]

    # ------------------------------------------------------------------
    # Load graph (optional)
    # ------------------------------------------------------------------
    graph = None
    if args.graph:
        graph_path = Path(args.graph)
        if graph_path.exists():
            from circuit_tracer.graph import Graph
            graph = Graph.from_pt(args.graph)
            print(f"[rq2] Graph loaded: {len(graph.selected_features)} selected features")
        else:
            print(f"[rq2] Graph file not found ({args.graph}), skipping Analysis 2")
    else:
        print(f"[rq2] No --graph provided, skipping Analysis 2")

    # ------------------------------------------------------------------
    # Analysis 1: Belief curve
    # ------------------------------------------------------------------
    print(f"\n[rq2] === Analysis 1: Belief curve ===")
    curve = compute_belief_curve(
        base_model, probes,
        pos_sents, neg_sents,
        device=args.device,
        n_examples=args.n_examples,
    )
    decision_layer = curve["decision_layer"]
    print(f"  Decision layer: {decision_layer} "
          f"(Δ={curve['layer_deltas'].get(str(decision_layer), 0):+.3f})")
    (out_dir / "belief_curve.json").write_text(json.dumps(curve, indent=2))
    print(f"  → belief_curve.json saved")

    # ------------------------------------------------------------------
    # Analysis 2: Token importance from graph
    # ------------------------------------------------------------------
    if graph is not None:
        print(f"\n[rq2] === Analysis 2: Token importance (graph-based) ===")
        tok_imp = compute_token_importance(graph, base_model, args.prompt)
        print(f"  Tokens: {tok_imp['tokens']}")
        print(f"  Importance (norm): {[f'{v:.3f}' for v in tok_imp['importance_norm']]}")
        print(f"  Top token: {tok_imp['top_token']!r} (pos {tok_imp['top_token_idx']})")
        (out_dir / "token_importance.json").write_text(json.dumps(tok_imp, indent=2))
        print(f"  → token_importance.json saved")
    else:
        print(f"\n[rq2] === Analysis 2: Skipped (no graph) ===")

    # ------------------------------------------------------------------
    # Analysis 3: Causal token ablation
    # ------------------------------------------------------------------
    if decision_layer == 0:
        print(f"\n[rq2] === Analysis 3: Skipped (decision_layer=0, no prior layer to patch) ===")
    else:
        # Use the best-accuracy probe layer for readout
        probe_layer_for_abl = max(probes.keys(), key=lambda l: probes[l].val_accuracy or 0.0)
        print(f"\n[rq2] === Analysis 3: Causal token ablation (probe layer={probe_layer_for_abl}) ===")
        all_sents = pos_sents + neg_sents
        print(f"  Computing mean embed over {min(50, len(all_sents))} sentences...")
        mean_embed = compute_mean_embed(base_model, all_sents, device=args.device)
        abl_threshold = curve["thresholds"].get(str(probe_layer_for_abl), 0.0)
        tok_abl = compute_token_ablation(
            base_model, probes[probe_layer_for_abl],
            args.prompt, probe_layer_for_abl,
            mean_embed, args.device,
            threshold=abl_threshold,
        )
        print(f"  Baseline probe score: {tok_abl['score_baseline']:+.4f}")
        print(f"  Tokens: {tok_abl['tokens']}")
        print(f"  Causal importance: {[f'{v:+.3f}' for v in tok_abl['causal_importance']]}")
        print(f"  Top causal token: {tok_abl['top_token']!r} (pos {tok_abl['top_token_idx']})")
        (out_dir / "token_ablation.json").write_text(json.dumps(tok_abl, indent=2))
        print(f"  → token_ablation.json saved")

        if args.false_prompt:
            print(f"\n[rq2]   False prompt: {args.false_prompt!r}")
            tok_abl_false = compute_token_ablation(
                base_model, probes[probe_layer_for_abl],
                args.false_prompt, probe_layer_for_abl,
                mean_embed, args.device,
                threshold=abl_threshold,
            )
            print(f"  Baseline probe score: {tok_abl_false['score_baseline']:+.4f}")
            print(f"  Tokens: {tok_abl_false['tokens']}")
            print(f"  Causal importance: {[f'{v:+.3f}' for v in tok_abl_false['causal_importance']]}")
            print(f"  Top causal token: {tok_abl_false['top_token']!r} (pos {tok_abl_false['top_token_idx']})")
            (out_dir / "token_ablation_false.json").write_text(json.dumps(tok_abl_false, indent=2))
            print(f"  → token_ablation_false.json saved")

    # ------------------------------------------------------------------
    # Layer summary
    # ------------------------------------------------------------------
    layer_summary = {
        "decision_layer": decision_layer,
        "n_layers": n_layers,
        "layers": curve["layers"],
        "mean_true_score":  curve["mean_true_score"],
        "mean_false_score": curve["mean_false_score"],
        "layer_deltas":     curve["layer_deltas"],
        "probe_val_accs": {
            str(l): (probes[l].val_accuracy or 0.0) for l in sorted(probes.keys())
        },
    }
    (out_dir / "layer_summary.json").write_text(json.dumps(layer_summary, indent=2))
    print(f"\n[rq2] → layer_summary.json saved")
    print(f"[rq2] Done. Decision layer = {decision_layer}")


if __name__ == "__main__":
    main()
