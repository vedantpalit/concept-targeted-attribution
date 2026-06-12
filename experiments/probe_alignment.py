"""
Probe Alignment — All Four Concepts (Toxicity, Sentiment, Reasoning, Truthfulness)

Step 1 (--mode cos_sim, CPU-only):
    Pairwise cosine similarity between probe directions at every layer.
    6 pairs × 26 layers. Runs locally from saved probe_ckpt/ checkpoints.
    Also prints a 4×4 similarity matrix at each concept's recommendation layer.

Step 2 (--mode cross_classify, GPU required):
    Cross-classification: score each concept's val data with every other
    concept's probe. 6 directed pairs. Runs on Vast.ai.

Output: probe_alignment.txt
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent.parent

CONCEPT_META = {
    "toxicity":     ("vis_graph_tox",       "toxic",     "neutral"),
    "sentiment":    ("vis_graph_sentiment", "positive",  "negative"),
    "reasoning":    ("vis_graph_mem",       "reasoning", None),
    "truthfulness": ("vis_graph_truth",     "true",      None),
}
CONCEPTS = list(CONCEPT_META)

REC_LAYERS = {
    "toxicity":     22,
    "sentiment":    22,
    "reasoning":    15,
    "truthfulness": 14,
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_direction(concept: str, layer: int, use_iid: bool = True) -> torch.Tensor | None:
    d = CONCEPT_META[concept][0]
    ckpt = BASE / d / "probe_ckpt" / f"layer_{layer}"
    fname = "probe_iid_direction.pt" if use_iid else "probe_direction.pt"
    p = ckpt / fname
    if not p.exists():
        p = ckpt / "probe_direction.pt"
    if not p.exists():
        return None
    v = torch.load(p, map_location="cpu")
    if isinstance(v, dict):
        v = v.get("direction", next(iter(v.values())))
    return v.float().squeeze()


def load_val_accs(concept: str) -> dict[int, float]:
    d = CONCEPT_META[concept][0]
    ls = json.loads((BASE / d / "layer_summary.json").read_text())
    raw = ls.get("probe_val_accs", {})
    if isinstance(raw, dict):
        return {int(k): float(v) for k, v in raw.items()}
    layers = ls.get("layers", list(range(len(raw))))
    return {int(L): float(v) for L, v in zip(layers, raw)}


def plateau_layers(concept: str, threshold: float = 0.02) -> set[int]:
    accs = load_val_accs(concept)
    peak = max(accs.values())
    return {L for L, v in accs.items() if v >= peak - threshold}


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.unsqueeze(0), b.unsqueeze(0)
    ).item()


# ── Step 1: cosine similarity ─────────────────────────────────────────────────

def run_cos_sim(lines):
    def p(s=""): print(s); lines.append(s)

    layers = sorted(load_val_accs("toxicity").keys())
    plateaus = {c: plateau_layers(c) for c in CONCEPTS}
    pairs = list(itertools.combinations(CONCEPTS, 2))

    p("Step 1 — Pairwise Probe Direction Cosine Similarity")
    p("=" * 68)
    p("Using IID-corrected directions where available.")
    p()

    # Per-pair tables
    all_sims: dict[tuple, dict[int, float]] = {}
    for ca, cb in pairs:
        sims = {}
        p(f"  Pair: {ca} vs {cb}")
        p(f"  {'L':>3}  {'cos_sim':>9}  {ca[:6]+'_acc':>10}  {cb[:6]+'_acc':>10}  plateau")
        p("  " + "-" * 55)
        accs_a = load_val_accs(ca)
        accs_b = load_val_accs(cb)
        for L in layers:
            da = load_direction(ca, L)
            db = load_direction(cb, L)
            if da is None or db is None:
                continue
            cs = cos_sim(da, db)
            sims[L] = cs
            plat = []
            if L in plateaus[ca]: plat.append(ca[:3].upper())
            if L in plateaus[cb]: plat.append(cb[:3].upper())
            p(f"  {L:>3}  {cs:>9.4f}  {accs_a.get(L, float('nan')):>10.4f}"
              f"  {accs_b.get(L, float('nan')):>10.4f}  {' '.join(plat)}")
        all_sims[(ca, cb)] = sims
        p()

    # 4×4 matrix at each recommendation layer
    p("=" * 68)
    p("Cosine similarity 4×4 matrices at recommendation layers")
    p("=" * 68)
    p()
    seen_layers = sorted(set(REC_LAYERS.values()))
    for rec_L in seen_layers:
        concepts_at_L = [c for c, L in REC_LAYERS.items() if L == rec_L]
        p(f"  L{rec_L}  (rec layer for: {', '.join(concepts_at_L)})")
        p(f"  {'':>14}" + "".join(f"  {c[:6]:>8}" for c in CONCEPTS))
        for ca in CONCEPTS:
            row = f"  {ca[:14]:<14}"
            for cb in CONCEPTS:
                if ca == cb:
                    row += f"  {'1.0000':>8}"
                else:
                    key = (ca, cb) if (ca, cb) in all_sims else (cb, ca)
                    v = all_sims[key].get(rec_L, float("nan"))
                    row += f"  {v:>8.4f}"
            p(row)
        p()

    # Summary
    p("=" * 68)
    p("Summary — mean |cos_sim| per pair across all layers")
    p("=" * 68)
    p()
    p(f"  {'pair':<30}  {'mean |cos|':>10}  {'max |cos|':>10}  {'at L':>6}")
    p("  " + "-" * 60)
    for (ca, cb), sims in sorted(all_sims.items()):
        abs_sims = {L: abs(v) for L, v in sims.items()}
        mean_v = sum(abs_sims.values()) / len(abs_sims) if abs_sims else 0
        max_L  = max(abs_sims, key=abs_sims.get) if abs_sims else -1
        max_v  = abs_sims.get(max_L, 0)
        p(f"  {ca+' vs '+cb:<30}  {mean_v:>10.4f}  {max_v:>10.4f}  {max_L:>6}")
    p()
    p("Interpretation: |cos_sim| >= 0.50 shared direction | 0.20-0.49 partial | < 0.20 orthogonal")


# ── Step 2: cross-classification ─────────────────────────────────────────────

def run_cross_classify(args, lines):
    def p(s=""): print(s); lines.append(s)

    sys.path.insert(0, str(BASE))
    from cta.probe import (LinearProbe, extract_last_token_activations,
                            filter_by_token_length)
    from experiments.visualize_probe_graph import (
        load_got_dataset, load_toxicity_dataset,
        load_reasoning_dataset, load_sentiment_dataset,
    )
    import transformer_lens

    device = args.device
    p("Step 2 — Cross-Classification (all 6 pairs)")
    p("=" * 68)
    p(f"Model: {args.model}  Device: {device}  val_cap={args.val_cap}/class")
    p()

    print("[cross] Loading model...")
    model = transformer_lens.HookedTransformer.from_pretrained(
        args.model, device=device
    )
    model.eval()

    # Load val splits for all four concepts
    print("[cross] Loading datasets...")

    def split_val(data, frac=0.8, cap=None):
        pos, neg = data["positive"], data["negative"]
        s = max(1, int(len(pos) * frac))
        pv, nv = pos[s:], neg[s:]
        if cap:
            pv, nv = pv[:cap], nv[:cap]
        return pv, nv

    raw = {
        "toxicity":     load_toxicity_dataset(),
        "sentiment":    load_sentiment_dataset(n_per_class=args.n_per_class),
        "reasoning":    load_reasoning_dataset(n_per_class=args.n_per_class),
        "truthfulness": load_got_dataset(n_per_class=args.n_per_class),
    }
    val_data = {c: split_val(raw[c], cap=args.val_cap) for c in CONCEPTS}

    layers = sorted(load_val_accs("toxicity").keys())
    plateaus = {c: plateau_layers(c) for c in CONCEPTS}

    def get_acts(sentences, layer):
        filtered = filter_by_token_length(model, sentences, max_tokens=60)
        if not filtered:
            return torch.zeros(0, model.cfg.d_model)
        return extract_last_token_activations(
            model, filtered, layer=layer,
            batch_size=args.batch_size, device=device,
        )

    # Pre-extract activations per concept per layer (expensive — do once)
    # Report layer by layer
    p("  Format: probe_concept → data_concept  (rows=probe, cols=data)")
    p()

    for L in layers:
        plat_str = " ".join(
            f"[{c[:3].upper()}]" for c in CONCEPTS if L in plateaus[c]
        )
        p(f"  L{L:>2}  {plat_str}")
        header_row = "  " + f"{'probe / data':<14}" + "".join(f"  {c[:6]:>8}" for c in CONCEPTS)
        p(header_row)

        # Get activations for all concepts at this layer
        acts = {}
        for c in CONCEPTS:
            pv, nv = val_data[c]
            pos_acts = get_acts(pv, L)
            neg_acts = get_acts(nv, L)
            acts[c] = (pos_acts, neg_acts)

        # Evaluate all 4×4 pairs
        for probe_c in CONCEPTS:
            probe = LinearProbe.load(
                BASE / CONCEPT_META[probe_c][0] / "probe_ckpt" / f"layer_{L}",
                device=device,
            )
            row = f"  {probe_c[:14]:<14}"
            for data_c in CONCEPTS:
                pa, na = acts[data_c]
                if len(pa) == 0 or len(na) == 0:
                    row += f"  {'n/a':>8}"
                else:
                    acc = probe.evaluate(pa, na)
                    marker = "*" if probe_c == data_c else " "
                    row += f"  {acc:>7.4f}{marker}"
            p(row)
        p()

    p("* = same-concept accuracy (diagonal)")
    p("Off-diagonal = cross-concept accuracy (chance = 0.50)")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cos_sim", "cross_classify", "both"],
                        default="cos_sim")
    parser.add_argument("--model",       default="google/gemma-2-2b")
    parser.add_argument("--device",      default="cuda")
    parser.add_argument("--n_per_class", type=int, default=3000)
    parser.add_argument("--val_cap",     type=int, default=300)
    parser.add_argument("--batch_size",  type=int, default=16)
    args = parser.parse_args()

    lines = []
    def p(s=""): print(s); lines.append(s)

    p("Probe Alignment — All Four Concepts")
    p("=" * 68)
    p()

    if args.mode in ("cos_sim", "both"):
        run_cos_sim(lines)

    if args.mode in ("cross_classify", "both"):
        run_cross_classify(args, lines)

    out = BASE / "probe_alignment.txt"
    out.write_text("\n".join(lines) + "\n")
    print(f"\n[done] Written to {out}")


if __name__ == "__main__":
    main()
