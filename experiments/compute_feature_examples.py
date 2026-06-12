"""
Compute top-activating corpus examples for CLT features and write per-feature
JSON files for the circuit-tracer local server.

Run AFTER visualize_probe_graph.py. For each feature node in the specified
graph JSON(s), this script:
  1. Runs every corpus text through the model (CLT replacement model).
  2. Records which CLT features fire and at what activation value per token.
  3. Finds the top-k texts where each graph feature fires most strongly,
     plus subsampled examples across the activation distribution.
  4. Writes {graph_files_dir}/{scan}/{feature_id}.json matching the
     feature_models.Model schema the frontend expects.
  5. Patches the graph JSON's metadata.scan to './graph_data/{scan}' so
     the local server routes feature requests to these local files.

Usage:
    python experiments/compute_feature_examples.py \\
        --model        google/gemma-2-2b \\
        --scan         mntss/clt-gemma-2-2b-426k \\
        --graph_dir    vis_graph/graph_files \\
        --corpus_files pile_subset.jsonl civil_subset.jsonl orca_subset.jsonl cc_news_subset.jsonl ultrachat_subset.jsonl \\
        --top_k        20 \\
        --device       cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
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
# Cantor pairing (matches graph_models.py Node.feature_node)
# ---------------------------------------------------------------------------

def cantor_pair(x: int, y: int) -> int:
    return (x + y) * (x + y + 1) // 2 + y


# ---------------------------------------------------------------------------
# Corpus data loading
# ---------------------------------------------------------------------------

def load_corpus_sentences(
    jsonl_files: list[Path],
    max_per_file: int | None = None,
    max_total: int | None = None,
    max_text_len: int = 2000,
) -> list[str]:
    """Load texts from one or more JSONL files (each line: {"text": "..."}).

    Deduplicates across files. Truncates texts to max_text_len characters
    (important for cc_news which can have 100k-char articles).
    """
    seen: set[str] = set()
    sentences: list[str] = []

    for path in jsonl_files:
        n_added = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if max_total and len(sentences) >= max_total:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = obj.get("text", "").strip()
                if not text:
                    continue
                if max_text_len:
                    text = text[:max_text_len]
                if text not in seen:
                    seen.add(text)
                    sentences.append(text)
                    n_added += 1
                if max_per_file and n_added >= max_per_file:
                    break
        print(f"  [data] {Path(path).name}: +{n_added} texts")

    print(f"  [data] {len(sentences)} unique texts loaded total")
    return sentences


# ---------------------------------------------------------------------------
# Feature activation collection
# ---------------------------------------------------------------------------

def collect_activations_for_sentence(model, input_ids: torch.Tensor) -> dict[tuple[int,int], list[tuple[int,float]]]:
    """Run one sentence, return {(layer, feat_idx): [(pos, value), ...]}."""
    ctx = model.setup_attribution(input_ids)
    # ensure_tokenized returns 1D (seq_len,); forward needs 2D (1, seq_len)
    input_ids_2d = input_ids.unsqueeze(0) if input_ids.dim() == 1 else input_ids
    with torch.no_grad():
        with ctx.install_hooks(model):
            model.forward(input_ids_2d, stop_at_layer=model.cfg.n_layers)

    act_mat = ctx.activation_matrix
    if act_mat._nnz() == 0:
        return {}

    layers, positions, feat_indices = act_mat.indices()
    values = act_mat.values()

    result: dict[tuple[int,int], list[tuple[int,float]]] = defaultdict(list)
    for l, p, f, v in zip(
        layers.tolist(), positions.tolist(), feat_indices.tolist(), values.tolist()
    ):
        result[(int(l), int(f))].append((int(p), float(v)))
    return result


def compute_top_examples(
    model,
    sentences: list[str],
    target_features: set[tuple[int,int]],
    device: str,
    top_k: int = 10,
    n_subsample_intervals: int = 5,
    batch_size: int = 1,
) -> dict[tuple[int,int], list[dict]]:
    """
    For each (layer, feat_idx) in target_features, collect activating examples
    sorted descending by max activation. Returns up to top_k + n_subsample_intervals*5
    examples per feature so the caller can split into top and subsample groups.

    Returns:
        {(layer, feat_idx): [{"sentence": str, "tokens": list[str],
                               "acts": list[float], "max_act": float}, ...]}
        sorted descending by max_act
    """
    tokenizer = getattr(model, "tokenizer", None) or model.model.tokenizer
    max_store = top_k + n_subsample_intervals * 5

    # {(layer, feat_idx): [(max_val, sent_idx, acts_list, tokens)]}
    best: dict[tuple[int,int], list] = defaultdict(list)
    n_total = len(sentences)

    for sent_idx, sentence in enumerate(sentences):
        if sent_idx % 50 == 0:
            print(f"  [{sent_idx}/{n_total}] collecting activations...", flush=True)

        input_ids = model.ensure_tokenized(sentence)  # (1, seq_len) or (seq_len,)
        ids_1d = input_ids[0] if input_ids.dim() == 2 else input_ids  # (seq_len,)
        token_strs = [tokenizer.decode([t]) for t in ids_1d.tolist()]
        n_pos = ids_1d.shape[0]

        acts_by_feat = collect_activations_for_sentence(model, ids_1d)

        for (layer, feat_idx), pos_acts in acts_by_feat.items():
            if (layer, feat_idx) not in target_features:
                continue
            acts_list = [0.0] * n_pos
            for pos, val in pos_acts:
                if pos < n_pos:
                    acts_list[pos] = val
            max_val = max(acts_list)
            best[(layer, feat_idx)].append((max_val, sent_idx, acts_list, token_strs))

    # Sort descending; keep top_k + extras for subsampling
    result = {}
    for key in target_features:
        entries = sorted(best.get(key, []), key=lambda x: -x[0])[:max_store]
        result[key] = [
            {
                "sentence": sentences[sent_idx],
                "tokens": token_strs,
                "acts": acts_list,
                "max_act": max_val,
            }
            for max_val, sent_idx, acts_list, token_strs in entries
        ]
    return result


# ---------------------------------------------------------------------------
# Write per-feature JSON
# ---------------------------------------------------------------------------

def _make_fe_examples(examples: list[dict]):
    from circuit_tracer.frontend.feature_models import Example
    return [
        Example(
            tokens_acts_list=ex["acts"],
            train_token_ind=ex["acts"].index(max(ex["acts"])) if ex["acts"] else 0,
            is_repeated_datapoint=False,
            tokens=ex["tokens"],
        )
        for ex in examples
    ]


def write_feature_json(
    layer: int,
    feat_idx: int,
    all_examples: list[dict],
    scan: str,
    output_dir: Path,
    all_max_acts: list[float],
    n_sentences: int,
    top_k: int = 10,
    n_subsample_intervals: int = 5,
) -> None:
    """Write one feature's data as feature_models.Model JSON.

    all_examples is sorted descending by max_act. Splits into:
      - "top": first top_k examples
      - "subsample interval N": evenly spaced chunks from the remaining examples
    """
    from circuit_tracer.frontend.feature_models import Model, ExamplesQuantile

    feature_id = cantor_pair(layer, feat_idx)

    top_examples = all_examples[:top_k]
    rest = all_examples[top_k:]

    quantiles = [ExamplesQuantile(quantile_name="top", examples=_make_fe_examples(top_examples))]

    if rest and n_subsample_intervals > 0:
        interval_size = max(1, len(rest) // n_subsample_intervals)
        for i in range(n_subsample_intervals):
            chunk = rest[i * interval_size : (i + 1) * interval_size]
            if chunk:
                quantiles.append(ExamplesQuantile(
                    quantile_name=f"subsample interval {i + 1}",
                    examples=_make_fe_examples(chunk),
                ))

    act_vals = [v for ex in all_examples for v in ex["acts"] if v > 0]
    act_min = min(act_vals) if act_vals else 0.0
    act_max = max(act_vals) if act_vals else 1.0

    model_data = Model(
        transcoder_id=scan,
        index=feature_id,
        examples_quantiles=quantiles,
        top_logits=[],
        bottom_logits=[],
        act_min=act_min,
        act_max=act_max,
        quantile_values=[0.0, 0.25, 0.5, 0.75, 1.0],
        histogram=[0.0] * 20,
        activation_frequency=len(all_examples) / max(n_sentences, 1),
    )

    out_path = output_dir / f"{feature_id}.json"
    out_path.write_text(model_data.model_dump_json(indent=2))


# ---------------------------------------------------------------------------
# Patch graph JSON scan URL
# ---------------------------------------------------------------------------

def patch_graph_scan(json_path: str, scan: str) -> None:
    """Change metadata.scan to './graph_data/{scan}' so the local server
    routes feature-detail requests to our local per-feature JSON files."""
    with open(json_path) as f:
        data = json.load(f)
    data["metadata"]["scan"] = f"./graph_data/{scan}"
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compute corpus-based activated examples for CLT features",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model",     required=True)
    parser.add_argument("--scan",      required=True,
                        help="CLT scan id, e.g. mntss/clt-gemma-2-2b-426k")
    parser.add_argument("--graph_dir", required=True,
                        help="Directory containing the graph JSON files")
    parser.add_argument("--corpus_files", nargs="+", required=True,
                        help="One or more JSONL files (each line: {\"text\": \"...\"}). "
                             "E.g. pile_subset.jsonl civil_subset.jsonl orca_subset.jsonl")
    parser.add_argument("--top_k",     type=int, default=20,
                        help="Number of top-activating examples per feature")
    parser.add_argument("--n_subsample_intervals", type=int, default=5,
                        help="Number of subsample interval groups below the top")
    parser.add_argument("--max_per_file", type=int, default=None,
                        help="Max texts to load per JSONL file")
    parser.add_argument("--max_total",   type=int, default=None,
                        help="Max total texts to load across all files")
    parser.add_argument("--max_text_len", type=int, default=2000,
                        help="Truncate texts to this many characters (guards against very long articles)")
    parser.add_argument("--device",    default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    graph_dir = Path(args.graph_dir)
    scan = args.scan

    # Feature output directory: graph_dir/{scan}/
    feat_out_dir = graph_dir / scan
    feat_out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[feat] Feature JSONs → {feat_out_dir}/")

    # ------------------------------------------------------------------
    # 1. Load corpus
    # ------------------------------------------------------------------
    corpus_paths = [Path(p) for p in args.corpus_files]
    sentences = load_corpus_sentences(
        corpus_paths,
        max_per_file=args.max_per_file,
        max_total=args.max_total,
        max_text_len=args.max_text_len,
    )

    # ------------------------------------------------------------------
    # 2. Collect all unique (layer, feat_idx) from every graph JSON
    # ------------------------------------------------------------------
    graph_jsons = sorted(graph_dir.glob("*.json"))
    graph_jsons = [p for p in graph_jsons if p.name != "graph-metadata.json"]
    print(f"[feat] Found {len(graph_jsons)} graph JSON files")

    target_features: set[tuple[int,int]] = set()
    for gj in graph_jsons:
        with open(gj) as f:
            data = json.load(f)
        for node in data.get("nodes", []):
            if node.get("feature_type") == "cross layer transcoder":
                parts = node["node_id"].split("_")
                if len(parts) >= 2:
                    target_features.add((int(parts[0]), int(parts[1])))

    print(f"[feat] Unique CLT features across all graphs: {len(target_features)}")

    # ------------------------------------------------------------------
    # 3. Load model
    # ------------------------------------------------------------------
    from circuit_tracer import ReplacementModel
    print(f"[feat] Loading {args.model} on {args.device}...")
    model = ReplacementModel.from_pretrained(args.model, scan, device=args.device)
    print("[feat] Model loaded")

    # ------------------------------------------------------------------
    # 4. Compute examples (top + subsample pool)
    # ------------------------------------------------------------------
    print(f"\n[feat] Computing examples for {len(target_features)} features "
          f"over {len(sentences)} texts (top_k={args.top_k}, "
          f"subsample_intervals={args.n_subsample_intervals})...")
    examples_by_feat = compute_top_examples(
        model, sentences, target_features,
        device=args.device,
        top_k=args.top_k,
        n_subsample_intervals=args.n_subsample_intervals,
    )
    print(f"[feat] Done. Features with ≥1 example: "
          f"{sum(1 for v in examples_by_feat.values() if v)}")

    # ------------------------------------------------------------------
    # 5. Write per-feature JSON files
    # ------------------------------------------------------------------
    all_max_acts = [
        ex["max_act"]
        for entries in examples_by_feat.values()
        for ex in entries
    ]
    written = 0
    for (layer, feat_idx) in target_features:
        all_examples = examples_by_feat.get((layer, feat_idx), [])
        write_feature_json(
            layer, feat_idx, all_examples, scan,
            feat_out_dir, all_max_acts, len(sentences),
            top_k=args.top_k,
            n_subsample_intervals=args.n_subsample_intervals,
        )
        written += 1

    print(f"[feat] Wrote {written} feature JSON files → {feat_out_dir}/")

    # ------------------------------------------------------------------
    # 6. Patch graph JSONs to route feature requests to local server
    # ------------------------------------------------------------------
    for gj in graph_jsons:
        patch_graph_scan(str(gj), scan)
    print(f"[feat] Patched scan URL in {len(graph_jsons)} graph JSON files")
    print(f"\nNow restart the local server and click any feature node — "
          f"activated examples will appear in the panel.")


if __name__ == "__main__":
    main()
