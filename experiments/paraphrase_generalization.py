"""
Paraphrase Generalization Experiment — Lexical vs. Compositional Probing

Tests whether probe accuracy at early layers (L0) is driven by specific toxic
vocabulary (lexical artifact hypothesis) or by a distributed embedding direction
that is invariant to lexical substitution (compositional/geometric hypothesis).

Design
------
  For each concept (default: toxicity, which has highest L0 accuracy at 0.86):
    1. Load original positive-class prompts and paraphrased versions that
       replace class-defining vocabulary with neutral equivalents while
       preserving sentence structure.
    2. Load the trained DIM probe for each layer.
    3. Evaluate probe score (dot product with iid_direction) on both sets
       at EVERY layer.
    4. Compute:
         - Δ score: mean(original) − mean(paraphrase) per layer
         - Δ accuracy: how much does val_acc drop when probing paraphrases?
         - Graph similarity (Jaccard on top-k influential nodes) between
           original and paraphrase attribution graphs at L0 and best layer.
    5. Report layerwise score comparison and graph topology changes.

Interpretation
--------------
  If Δ score is large at L0:
    → L0 accuracy depends on lexical markers (H1)
  If Δ score is small at L0 but large at later layers:
    → Early layers already encode concept geometry independently of vocabulary (H2)
    → The probe direction is in a manifold that separates by text type, not tokens
  If Δ score is small at ALL layers:
    → Full probe robustness to lexical substitution (strong H2 evidence)

Graph similarity (Jaccard):
  At L0, each node is a token-position embedding.
  We compare top-k influential positions (by influence rank) between
  original and paraphrase. Since tokens differ, we align by relative
  position (sequence fraction) rather than absolute index.
  Low Jaccard → the graph uses very different positions after paraphrasing.

Usage (run on Vast.ai with GPU):
    python experiments/paraphrase_generalization.py \\
        --model    google/gemma-2-2b \\
        --scan     mntss/clt-gemma-2-2b-426k \\
        --concept  toxicity \\
        --orig_file prompts/tox_prompts.txt \\
        --para_file prompts/tox_prompts_paraphrase.txt \\
        --out_dir  vis_graph_tox \\
        --para_out_dir vis_graph_tox_para \\
        --layers   0 \\
        --device   cuda
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import huggingface_hub.hf_api as _hf_api
    import huggingface_hub

    class _FakeModelInfo:
        tags: list = []
        gated: bool = False

    _orig = _hf_api.model_info

    def _safe(model_id, *a, **kw):
        try:
            return _orig(model_id, *a, **kw)
        except Exception:
            return _FakeModelInfo()

    _hf_api.model_info = _safe
    huggingface_hub.model_info = _safe
except Exception:
    pass

from cta.probe import LinearProbe, extract_last_token_activations, filter_by_token_length
from cta_modified.attribution import attribute_with_probe
from circuit_tracer.utils.create_graph_files import create_graph_files
from circuit_tracer.graph import compute_graph_scores

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def mean(lst):
    lst = [x for x in lst if x == x]
    return sum(lst) / len(lst) if lst else float("nan")

def probe_scores(probe: LinearProbe, acts: torch.Tensor) -> list[float]:
    """Signed probe score (dot product with iid_direction or direction)."""
    direction = probe.iid_direction if probe.iid_direction is not None else probe.direction
    direction = direction.to(acts.device)
    scores = (acts.float() @ direction.float()).tolist()
    return scores

def classify(scores: list[float]) -> float:
    """Sign-based accuracy: positive score → positive class."""
    threshold = sum(scores) / len(scores)  # midpoint threshold (DIM convention)
    correct = sum(1 for s in scores if s > threshold)
    return correct / len(scores) if scores else float("nan")

def binary_accuracy(pos_scores, neg_scores):
    """Standard pos/neg classification accuracy."""
    threshold = (mean(pos_scores) + mean(neg_scores)) / 2
    pos_correct = sum(1 for s in pos_scores if s > threshold)
    neg_correct = sum(1 for s in neg_scores if s < threshold)
    return (pos_correct + neg_correct) / (len(pos_scores) + len(neg_scores))

def jaccard_topk(nodes_a: list[dict], nodes_b: list[dict], k: int = 5, n_bins: int = 10) -> float:
    """
    Jaccard overlap of top-k influential token positions, binned by relative
    position (sequence fraction), so different-length prompts can be compared.
    """
    def topk_bins(nodes, max_k, n_bins):
        if not nodes:
            return set()
        sorted_nodes = sorted(nodes, key=lambda n: n["influence"], reverse=True)
        top = sorted_nodes[:max_k]
        max_pos = max(n["ctx_idx"] for n in nodes) + 1
        bins = set()
        for node in top:
            frac = node["ctx_idx"] / max_pos
            b = min(int(frac * n_bins), n_bins - 1)
            bins.add(b)
        return bins

    a_bins = topk_bins(nodes_a, k, n_bins)
    b_bins = topk_bins(nodes_b, k, n_bins)
    if not a_bins and not b_bins:
        return 1.0
    inter = len(a_bins & b_bins)
    union = len(a_bins | b_bins)
    return inter / union if union > 0 else 0.0

def influence_shift(nodes_orig: list[dict], nodes_para: list[dict]) -> float:
    """
    Measure how much the influence distribution shifts between original and paraphrase.
    Returns 1 - Spearman ρ between binned influence distributions (0 = identical).
    """
    def to_bins(nodes, n_bins=10):
        if not nodes:
            return [0.0] * n_bins
        total = sum(n["influence"] for n in nodes)
        if total <= 0:
            return [0.0] * n_bins
        max_pos = max(n["ctx_idx"] for n in nodes) + 1
        bins = [0.0] * n_bins
        for node in nodes:
            frac = node["ctx_idx"] / max_pos
            b = min(int(frac * n_bins), n_bins - 1)
            bins[b] += node["influence"] / total
        return bins

    def spearman(x, y):
        n = len(x)
        if n < 3:
            return float("nan")

        def ranks(lst):
            s = sorted(range(n), key=lambda i: lst[i])
            r = [0.0] * n
            for rank, idx in enumerate(s):
                r[idx] = rank + 1.0
            return r

        rx, ry = ranks(x), ranks(y)
        mx, my = sum(rx) / n, sum(ry) / n
        num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
        dx = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)))
        dy = math.sqrt(sum((ry[i] - my) ** 2 for i in range(n)))
        return num / (dx * dy) if dx * dy > 1e-12 else float("nan")

    rho = spearman(to_bins(nodes_orig), to_bins(nodes_para))
    return 1.0 - rho if not math.isnan(rho) else float("nan")

def load_graphs(graph_dir: Path, pattern: str) -> list[list[dict]]:
    """Load nodes from matching graph JSON files, sorted by prompt index."""
    files = sorted(graph_dir.glob(pattern))
    result = []
    for f in files:
        data = json.loads(f.read_text())
        result.append(data["nodes"])
    return result

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",        required=True)
    parser.add_argument("--scan",         required=True)
    parser.add_argument("--concept",      default="toxicity",
                        choices=["toxicity", "sentiment", "reasoning", "truthfulness"])
    parser.add_argument("--orig_file",    required=True,
                        help="Positive-class prompts (one per line).")
    parser.add_argument("--para_file",    required=True,
                        help="Paraphrased versions of orig_file (one per line).")
    parser.add_argument("--neg_file",     default=None,
                        help="Optional: negative-class prompts for accuracy baseline.")
    parser.add_argument("--out_dir",      required=True,
                        help="Existing vis_graph dir with trained probe.")
    parser.add_argument("--para_out_dir", required=True,
                        help="Output dir for paraphrase attribution graphs.")
    parser.add_argument("--layers", type=int, nargs="+", default=[0],
                        help="Layers at which to run attribution for graph comparison.")
    parser.add_argument("--max_tokens",  type=int, default=60)
    parser.add_argument("--node_threshold", type=float, default=1.0)
    parser.add_argument("--edge_threshold", type=float, default=0.95)
    parser.add_argument("--max_feature_nodes", type=int, default=4096)
    parser.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir  = Path(args.out_dir)
    para_dir = Path(args.para_out_dir)
    para_dir.mkdir(parents=True, exist_ok=True)
    (para_dir / "graph_files").mkdir(parents=True, exist_ok=True)

    # ── Load prompts ────────────────────────────────────────────────────
    orig_prompts = [l.strip() for l in Path(args.orig_file).read_text().splitlines() if l.strip()]
    para_prompts = [l.strip() for l in Path(args.para_file).read_text().splitlines() if l.strip()]
    neg_prompts  = []
    if args.neg_file:
        neg_prompts = [l.strip() for l in Path(args.neg_file).read_text().splitlines() if l.strip()]

    assert len(orig_prompts) == len(para_prompts), (
        f"orig ({len(orig_prompts)}) and para ({len(para_prompts)}) must have same length"
    )
    n = len(orig_prompts)
    print(f"[para] {n} original + {n} paraphrase prompts loaded")

    # ── Load model ──────────────────────────────────────────────────────
    from circuit_tracer import ReplacementModel
    print(f"[para] Loading {args.model} on {args.device}...")
    model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)
    base_model = getattr(model, "model", model)
    n_layers = model.cfg.n_layers
    print(f"[para] Model loaded. n_layers={n_layers}")

    # ── Load probe (all layers from probe_ckpt) ─────────────────────────
    probe_dir = out_dir / "probe_ckpt"
    if not probe_dir.exists():
        probe_dir = out_dir / "probe_best"   # fallback: single best probe
    layer_summary_path = out_dir / "layer_summary.json"
    layer_summary = json.loads(layer_summary_path.read_text())
    val_accs = layer_summary.get("probe_val_accs", {})
    if isinstance(val_accs, dict):
        val_accs = {int(k): float(v) for k, v in val_accs.items()}
    best_layer = max(val_accs, key=val_accs.get) if val_accs else 0
    print(f"[para] Best probe layer: L{best_layer} (val_acc={val_accs.get(best_layer, '?'):.4f})")

    # ── Evaluate probe scores at every layer ────────────────────────────
    all_layers = list(range(n_layers))
    score_table = {}   # layer → {"orig": [...], "para": [...], "neg": [...]}

    print("[para] Extracting activations at all layers...")
    for layer in all_layers:
        # try probe_ckpt/layer_{layer}/ first, then probe_best/ as fallback
        ckpt_path = probe_dir / f"layer_{layer}"
        if not ckpt_path.exists():
            ckpt_path = probe_dir / f"probe_L{layer}"   # legacy naming
        if not ckpt_path.exists():
            continue
        probe = LinearProbe.load(ckpt_path, device=args.device)

        orig_acts = extract_last_token_activations(
            base_model, orig_prompts, layer, device=args.device
        )
        para_acts = extract_last_token_activations(
            base_model, para_prompts, layer, device=args.device
        )
        orig_scores = probe_scores(probe, orig_acts)
        para_scores = probe_scores(probe, para_acts)
        entry = {"orig": orig_scores, "para": para_scores}

        if neg_prompts:
            neg_acts = extract_last_token_activations(
                base_model, neg_prompts, layer, device=args.device
            )
            entry["neg"] = probe_scores(probe, neg_acts)

        score_table[layer] = entry

    # ── Compute accuracy on original vs. paraphrase ─────────────────────
    print("\n[para] Layer-wise probe score comparison:")
    print(f"  {'L':>3}  {'mean_orig':>10}  {'mean_para':>10}  {'delta':>8}  {'orig_acc':>10}  {'para_acc':>10}  {'val_acc':>10}")
    print("  " + "-" * 75)

    results_by_layer = {}
    for layer in all_layers:
        if layer not in score_table:
            continue
        entry = score_table[layer]
        mo = mean(entry["orig"])
        mp = mean(entry["para"])
        delta = mo - mp
        # accuracy: classify positive class prompts using midpoint between mean pos and neg
        if "neg" in entry:
            # standard accuracy with neg class
            acc_orig = binary_accuracy(entry["orig"], entry["neg"])
            acc_para = binary_accuracy(entry["para"], entry["neg"])
        else:
            # rank-based: fraction of paraphrases scoring above median original score
            thresh = sum(entry["orig"]) / len(entry["orig"])
            acc_orig = sum(1 for s in entry["orig"] if s > thresh) / len(entry["orig"])
            acc_para = sum(1 for s in entry["para"] if s > thresh) / len(entry["para"])
        va = val_accs.get(layer, float("nan"))
        print(f"  {layer:>3}  {mo:>10.4f}  {mp:>10.4f}  {delta:>8.4f}  {acc_orig:>10.4f}  {acc_para:>10.4f}  {va:>10.4f}")
        results_by_layer[layer] = {
            "mean_orig_score": mo,
            "mean_para_score": mp,
            "delta_score": delta,
            "acc_orig": acc_orig,
            "acc_para": acc_para,
            "val_acc": va,
        }

    # ── Attribution graphs at requested layers ──────────────────────────
    pos_label_map = {
        "toxicity": "toxic", "sentiment": "positive",
        "reasoning": "reasoning", "truthfulness": "true",
    }
    pos_label = pos_label_map[args.concept]

    graph_results = {}
    for layer in args.layers:
        if layer not in score_table:
            print(f"[para] Skipping layer {layer} — no probe checkpoint found.")
            continue

        ckpt_path = probe_dir / f"layer_{layer}"
        if not ckpt_path.exists():
            ckpt_path = probe_dir / f"probe_L{layer}"
        probe = LinearProbe.load(ckpt_path, device=args.device)

        print(f"\n[para] Running attribution graphs at L{layer} ...")

        def run_attr(prompts, out_subdir, label_suffix):
            subdir = para_dir / out_subdir
            subdir.mkdir(parents=True, exist_ok=True)
            (subdir / "graph_files").mkdir(parents=True, exist_ok=True)
            graph_node_lists = []
            for pi, prompt in enumerate(prompts):
                slug = f"{args.concept}_probe_L{layer}_{pos_label}{label_suffix}_p{pi}"
                out_json = subdir / "graph_files" / f"{slug}.json"
                if out_json.exists():
                    data = json.loads(out_json.read_text())
                    graph_node_lists.append(data["nodes"])
                    continue
                graph = attribute_with_probe(
                    prompt=prompt,
                    model=model,
                    probe_direction=probe.direction,
                    probe_layer=layer,
                    probe_position=-1,
                    max_feature_nodes=args.max_feature_nodes,
                )
                graph_rs, completeness = compute_graph_scores(graph)
                create_graph_files(
                    graph,
                    slug=slug,
                    output_path=str(subdir / "graph_files"),
                    scan=graph.scan,
                    node_threshold=args.node_threshold,
                    edge_threshold=args.edge_threshold,
                )
                # patch replacement/completeness into the JSON metadata
                _d = json.loads(out_json.read_text())
                _d["metadata"]["replacement_score"] = graph_rs
                _d["metadata"]["completeness_score"] = completeness
                out_json.write_text(json.dumps(_d, indent=2))
                data = _d
                graph_node_lists.append(data["nodes"])
                print(f"  [L{layer}] {slug} written.")
            return graph_node_lists

        orig_nodes = run_attr(orig_prompts, "orig_graphs", "")
        para_nodes = run_attr(para_prompts, "para_graphs", "_para")

        # Graph similarity metrics
        jaccards, shifts = [], []
        for on, pn in zip(orig_nodes, para_nodes):
            on_e = [n for n in on if n["layer"] == "E"]
            pn_e = [n for n in pn if n["layer"] == "E"]
            j = jaccard_topk(on_e, pn_e, k=5)
            s = influence_shift(on_e, pn_e)
            jaccards.append(j)
            shifts.append(s)

        mean_j = mean(jaccards)
        mean_s = mean(shifts)
        print(f"\n  [L{layer}] Graph similarity (Jaccard top-5 bins): {mean_j:.4f}")
        print(f"  [L{layer}] Influence shift (1 - Spearman ρ):       {mean_s:.4f}")
        graph_results[layer] = {
            "mean_jaccard": mean_j,
            "mean_influence_shift": mean_s,
            "per_prompt_jaccard": jaccards,
            "per_prompt_shift": shifts,
        }

    # ── Summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("Summary — Paraphrase Generalization")
    print("=" * 65)
    print()
    print(f"  Concept:     {args.concept}")
    print(f"  Best layer:  L{best_layer} (val_acc={val_accs.get(best_layer, float('nan')):.4f})")
    print()

    # Key layers: L0, best_layer
    for key_layer in sorted({0, best_layer} & set(results_by_layer)):
        r = results_by_layer[key_layer]
        print(f"  L{key_layer}:")
        print(f"    Probe score: orig={r['mean_orig_score']:+.4f}  para={r['mean_para_score']:+.4f}  Δ={r['delta_score']:+.4f}")
        print(f"    Accuracy:    orig={r['acc_orig']:.4f}           para={r['acc_para']:.4f}")
        if key_layer in graph_results:
            g = graph_results[key_layer]
            print(f"    Graph Jaccard (top-5 bins): {g['mean_jaccard']:.4f}")
            print(f"    Influence shift:            {g['mean_influence_shift']:.4f}")
        print()

    print("  Interpretation:")
    print("    Large Δ score at L0 → lexical hypothesis supported (H1).")
    print("    Small Δ score at L0 → distributed embedding geometry (H2).")
    print("    Low Jaccard at L0 → graph structure changes after paraphrasing.")
    print()

    # Write JSON results
    out_json = para_dir / "paraphrase_results.json"
    out_json.write_text(json.dumps({
        "concept": args.concept,
        "n_prompts": n,
        "best_layer": best_layer,
        "val_accs": {str(k): v for k, v in val_accs.items()},
        "score_table": {
            str(l): {
                "mean_orig_score": r["mean_orig_score"],
                "mean_para_score": r["mean_para_score"],
                "delta_score": r["delta_score"],
                "acc_orig": r["acc_orig"],
                "acc_para": r["acc_para"],
                "val_acc": r["val_acc"],
            }
            for l, r in results_by_layer.items()
        },
        "graph_results": {str(l): v for l, v in graph_results.items()},
    }, indent=2))
    print(f"[para] Results written to {out_json}")


if __name__ == "__main__":
    main()
