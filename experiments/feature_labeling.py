"""
Feature Labeling via Decoder Logit Lens + Top-Activating Examples

Follows Anthropic's attribution graphs methodology:
  - Input features  : fire on specific tokens  → label from top-activating examples
  - Output features : promote specific tokens  → label from W_U @ d_j (logit lens)
  - Middle features : need both

For each core circuit feature (from circuit_consistency checkpoint):

  1. Decoder logit lens:
       promoted  = top-K tokens of  (W_U @ d_j)
       suppressed = top-K tokens of -(W_U @ d_j)
     where d_j = net decoder direction summed to probe_layer.

  2. Top-activating examples:
       Load from vis_graph/graph_files/{scan}/{cantor_id}.json
       (already computed by compute_feature_examples.py)

  3. Combine into a per-feature label card and save to:
       vis_graph/feature_labeling/feature_cards.json   (machine-readable)
       vis_graph/feature_labeling/feature_cards.txt    (human-readable report)

Usage (local, no GPU required if you have the model cached):
    python experiments/feature_labeling.py \\
        --model      google/gemma-2-2b \\
        --scan       mntss/clt-gemma-2-2b-426k \\
        --probe      vis_graph/probe_best \\
        --consistency_dir  vis_graph/circuit_consistency \\
        --graph_files_dir  vis_graph/graph_files \\
        --alignment_dir    vis_graph/decoder_alignment \\
        --out_dir    vis_graph/feature_labeling \\
        --min_freq   0.25 \\
        --top_k_logits 15 \\
        --top_k_examples 5 \\
        --device     cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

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
# Cantor pairing (matches compute_feature_examples.py)
# ---------------------------------------------------------------------------

def cantor_pair(x: int, y: int) -> int:
    return (x + y) * (x + y + 1) // 2 + y


# ---------------------------------------------------------------------------
# Net decoder direction (same as decoder_alignment.py)
# ---------------------------------------------------------------------------

def get_net_decoder(
    clt, enc_layer: int, feat_idx: int, device: str, probe_layer: int
) -> torch.Tensor:
    dec_slice = clt._get_decoder_vectors(
        enc_layer,
        torch.tensor([feat_idx], dtype=torch.long)
    )[0]  # (n_output_layers, d_model)

    if probe_layer >= enc_layer:
        n_relevant = probe_layer - enc_layer + 1
        dec_slice = dec_slice[:n_relevant]

    return dec_slice.sum(dim=0).float().to(device)


# ---------------------------------------------------------------------------
# Logit lens
# ---------------------------------------------------------------------------

def compute_logit_lens(
    W_U: torch.Tensor,          # (d_model, vocab_size)
    tokenizer,
    d_j: torch.Tensor,          # (d_model,)
    top_k: int = 15,
) -> dict:
    """
    Compute the tokens most promoted and suppressed by feature j's decoder.

    W_U @ d_j gives the direct logit effect of d_j on each vocabulary token.
    Positive = promoted, negative = suppressed.
    """
    with torch.no_grad():
        logits = W_U.T @ d_j.to(W_U.device)   # (vocab_size,)

    top_vals, top_ids   = logits.topk(top_k)
    bot_vals, bot_ids   = (-logits).topk(top_k)

    promoted   = [(tokenizer.decode([t.item()]), round(v.item(), 4))
                  for t, v in zip(top_ids, top_vals)]
    suppressed = [(tokenizer.decode([t.item()]), round(v.item(), 4))
                  for t, v in zip(bot_ids, bot_vals)]

    return {"promoted": promoted, "suppressed": suppressed}


# ---------------------------------------------------------------------------
# Load top-activating examples from feature JSON
# ---------------------------------------------------------------------------

def load_feature_examples(
    graph_files_dir: Path,
    scan: str,
    enc_layer: int,
    feat_idx: int,
    top_k: int = 5,
) -> list[dict]:
    """
    Load pre-computed top-activating examples for a feature.
    Returns list of {sentence, max_act, tokens, acts} dicts.
    """
    feature_id = cantor_pair(enc_layer, feat_idx)
    path = graph_files_dir / scan / f"{feature_id}.json"
    if not path.exists():
        return []

    data = json.loads(path.read_text())
    examples = []
    for q in data.get("examples_quantiles", []):
        if q.get("quantile_name") == "top":
            for ex in q.get("examples", [])[:top_k]:
                tokens = ex.get("tokens", [])
                acts   = ex.get("tokens_acts_list", [])
                max_act = max(acts) if acts else 0.0
                # Find the peak token
                peak_pos = acts.index(max_act) if acts else 0
                peak_tok = tokens[peak_pos] if peak_pos < len(tokens) else ""
                # Build sentence from tokens (strip BOS)
                sentence = "".join(t.lstrip("\u2581") for t in tokens[1:]).strip()
                examples.append({
                    "sentence":  sentence,
                    "peak_token": peak_tok,
                    "max_act":   round(max_act, 4),
                    "tokens":    tokens,
                    "acts":      [round(a, 4) for a in acts],
                })
    return examples[:top_k]


# ---------------------------------------------------------------------------
# Auto-label heuristic (following Anthropic's criteria)
# ---------------------------------------------------------------------------

def auto_label(
    logit_lens: dict,
    examples: list[dict],
    diff_attr: dict | None,
    cos_sim: float,
) -> str:
    """
    Heuristic label assignment:
      - If top examples all peak on the same token → 'input: <token>'
      - If promoted tokens are narrow (few similar tokens) → 'output: say <token>'
      - If differential attribution is large → add '(discriminating)'
      - Otherwise → 'abstract'
    """
    label_parts = []

    # Input feature: do examples cluster around one peak token?
    if examples:
        peak_toks = [ex["peak_token"].strip() for ex in examples if ex["peak_token"].strip()]
        if peak_toks:
            most_common = max(set(peak_toks), key=peak_toks.count)
            frac = peak_toks.count(most_common) / len(peak_toks)
            if frac >= 0.5:
                label_parts.append(f"input: '{most_common}'")

    # Output feature: are the top promoted tokens narrow?
    promoted = logit_lens.get("promoted", [])
    if promoted:
        top_promoted_str = ", ".join(f"'{t}'" for t, _ in promoted[:5])
        # Narrow = top token has much higher score than 5th
        if len(promoted) >= 5:
            gap = promoted[0][1] - promoted[4][1]
            if gap > 2.0:
                label_parts.append(f"output: say '{promoted[0][0].strip()}'")
            else:
                label_parts.append(f"output: promotes [{top_promoted_str}]")
        else:
            label_parts.append(f"output: promotes [{top_promoted_str}]")

    # Discriminating?
    if diff_attr and abs(diff_attr.get("mean_delta", 0.0)) > 0.5:
        sign = "+" if diff_attr["mean_delta"] > 0 else "-"
        label_parts.append(f"discriminating({sign}δ={abs(diff_attr['mean_delta']):.2f})")

    if not label_parts:
        return "abstract"

    return " | ".join(label_parts)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Feature labeling via logit lens + top-activating examples",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model",            required=True)
    parser.add_argument("--scan",             required=True)
    parser.add_argument("--probe",            required=True)
    parser.add_argument("--consistency_dir",  default="vis_graph/circuit_consistency")
    parser.add_argument("--graph_files_dir",  default="vis_graph/graph_files")
    parser.add_argument("--alignment_dir",    default="vis_graph/decoder_alignment")
    parser.add_argument("--out_dir",          default="vis_graph/feature_labeling")
    parser.add_argument("--min_freq",   type=float, default=0.25)
    parser.add_argument("--top_k_logits",  type=int, default=15)
    parser.add_argument("--top_k_examples", type=int, default=5)
    parser.add_argument("--device",          default="cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load probe
    # ------------------------------------------------------------------
    from cta.probe import LinearProbe
    probe = LinearProbe.load(args.probe, device=args.device)
    probe_dir   = probe.direction.float().to(args.device)
    probe_dir   = F.normalize(probe_dir, dim=0)
    probe_layer = probe.layer
    print(f"[label] Probe layer={probe_layer}  val_acc={probe.val_accuracy}")

    # ------------------------------------------------------------------
    # 2. Load model (for W_U and tokenizer)
    # ------------------------------------------------------------------
    from circuit_tracer import ReplacementModel
    print(f"[label] Loading {args.model} on {args.device}...")
    model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)
    tokenizer = model.tokenizer
    # W_U: (d_model, vocab_size) — the unembedding matrix
    W_U = model.unembed.W_U.float().to(args.device)  # (d_model, vocab_size)
    clt = model.transcoders
    print(f"[label] W_U shape: {W_U.shape}")

    # ------------------------------------------------------------------
    # 3. Load core features
    # ------------------------------------------------------------------
    cc = json.loads((Path(args.consistency_dir) / "circuit_consistency.json").read_text())
    core_features = [
        (f["enc_layer"], f["feat_idx"], f["frequency"])
        for f in cc["top_features"]["all"]
        if f["frequency"] >= args.min_freq
    ]
    print(f"[label] Core features (freq >= {args.min_freq:.0%}): {len(core_features)}")

    # ------------------------------------------------------------------
    # 4. Load diff_attr
    # ------------------------------------------------------------------
    ar = json.loads((Path(args.alignment_dir) / "alignment_results.json").read_text())
    diff_attr_map = {}
    for key_str, v in ar.get("diff_attr", {}).items():
        parts = key_str.split("_")
        diff_attr_map[(int(parts[0]), int(parts[1]))] = v

    alignment_map = {
        (r["enc_layer"], r["feat_idx"]): r
        for r in ar.get("alignment_results", [])
    }

    # ------------------------------------------------------------------
    # 5. Build feature cards
    # ------------------------------------------------------------------
    feature_cards = []

    for enc_layer, feat_idx, freq in core_features:
        print(f"  [label] L{enc_layer:2d} F{feat_idx:6d}  freq={freq:.2f}", flush=True)

        # Net decoder direction
        d_j = get_net_decoder(clt, enc_layer, feat_idx, args.device, probe_layer)

        # Logit lens
        logit_lens = compute_logit_lens(W_U, tokenizer, d_j, top_k=args.top_k_logits)

        # Top-activating examples
        examples = load_feature_examples(
            Path(args.graph_files_dir), args.scan,
            enc_layer, feat_idx,
            top_k=args.top_k_examples,
        )

        # Alignment stats
        al = alignment_map.get((enc_layer, feat_idx), {})
        cos_sim  = al.get("cos_sim", 0.0)
        norm_dj  = al.get("norm_dj", 0.0)

        # Diff attr
        da = diff_attr_map.get((enc_layer, feat_idx))

        # Auto label
        label = auto_label(logit_lens, examples, da, cos_sim)

        card = {
            "enc_layer":   enc_layer,
            "feat_idx":    feat_idx,
            "freq_all":    freq,
            "cos_sim":     round(cos_sim, 4),
            "norm_dj":     round(norm_dj, 4),
            "delta":       round(da["mean_delta"], 4) if da else None,
            "abs_delta":   round(abs(da["mean_delta"]), 4) if da else None,
            "auto_label":  label,
            "logit_lens":  logit_lens,
            "examples":    examples,
        }
        feature_cards.append(card)

    # Sort by |delta| descending (most discriminating first)
    feature_cards.sort(key=lambda x: x["abs_delta"] or 0.0, reverse=True)

    # ------------------------------------------------------------------
    # 6. Save JSON
    # ------------------------------------------------------------------
    (out_dir / "feature_cards.json").write_text(json.dumps(feature_cards, indent=2))
    print(f"\n[label] Saved feature_cards.json ({len(feature_cards)} features)")

    # ------------------------------------------------------------------
    # 7. Save human-readable report
    # ------------------------------------------------------------------
    lines = []
    lines.append("=" * 80)
    lines.append("FEATURE LABEL REPORT")
    lines.append(f"Probe layer: {probe_layer}   Min freq: {args.min_freq:.0%}")
    lines.append("=" * 80)
    lines.append("")

    for c in feature_cards:
        lines.append(f"L{c['enc_layer']:2d} F{c['feat_idx']:6d}  "
                     f"freq={c['freq_all']:.2f}  "
                     f"cos={c['cos_sim']:+.4f}  "
                     f"δ={c['delta']:+.3f}" if c['delta'] is not None
                     else f"L{c['enc_layer']:2d} F{c['feat_idx']:6d}  "
                          f"freq={c['freq_all']:.2f}  cos={c['cos_sim']:+.4f}  δ=N/A")
        lines.append(f"  AUTO LABEL: {c['auto_label']}")

        lines.append(f"  PROMOTED:   " +
                     "  ".join(f"'{t}'({v:+.2f})" for t, v in c["logit_lens"]["promoted"][:8]))
        lines.append(f"  SUPPRESSED: " +
                     "  ".join(f"'{t}'({v:+.2f})" for t, v in c["logit_lens"]["suppressed"][:8]))

        if c["examples"]:
            lines.append(f"  TOP EXAMPLES (peak token → sentence):")
            for ex in c["examples"][:args.top_k_examples]:
                lines.append(f"    [{ex['max_act']:.2f}] '{ex['peak_token'].strip()}' → "
                              f"{ex['sentence'][:80]}")
        else:
            lines.append(f"  TOP EXAMPLES: (none found)")

        lines.append("")

    report = "\n".join(lines)
    (out_dir / "feature_cards.txt").write_text(report)
    print(f"[label] Saved feature_cards.txt")

    # Print to stdout
    print("\n" + report)


if __name__ == "__main__":
    main()
