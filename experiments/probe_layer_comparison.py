"""
Probe Layer Comparison — Feature Overlap Across Iso-Accuracy Layers

For each concept, pairs of layers whose val_acc lies within ACC_THRESHOLD of
each other are compared by Jaccard similarity of their CLT feature sets.

A CLT feature is identified by (clt_layer, feature_index), independent of
token position (ctx_idx) — same feature recurring at different positions is
one identity.

Questions answered:
  1. Which layer pairs share similar accuracy AND similar feature sets?
     (redundant representations → pick either)
  2. Which layer pairs share similar accuracy but different feature sets?
     (different mechanisms → the deeper one is preferred because it uses
     more abstract, later-layer CLT features)
  3. Where does the accuracy plateau start? The earliest layer in that
     plateau whose feature set is stable is the recommended probe layer.

Output: probe_layer_comparison.txt
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from collections import defaultdict

BASE = Path(__file__).resolve().parent.parent
ACC_THRESHOLD = 0.02   # 2 percentage points

CONCEPT_CONFIGS = {
    "toxicity":     ("vis_graph_tox",       "toxic",     "neutral"),
    "sentiment":    ("vis_graph_sentiment", "positive",  "negative"),
    "reasoning":    ("vis_graph_mem",       "reasoning", None),
    "truthfulness": ("vis_graph_truth",     "true",      None),
}

# ── Helpers ──────────────────────────────────────────────────────────────────

def load_val_accs(concept: str) -> dict[int, float]:
    d = CONCEPT_CONFIGS[concept][0]
    ls = json.loads((BASE / d / "layer_summary.json").read_text())
    raw = ls.get("probe_val_accs", {})
    if isinstance(raw, dict):
        return {int(k): float(v) for k, v in raw.items()}
    layers = ls.get("layers", list(range(len(raw))))
    return {int(L): float(v) for L, v in zip(layers, raw)}

def load_feature_set(concept: str, layer: int) -> set[tuple[str, int]] | None:
    """
    Return the set of (clt_layer, feature_index) for the single-prompt
    positive-class graph at this layer.  Returns None if file missing.
    Excludes embedding nodes (layer='E') and the logit target node.
    """
    d, pos_label, _ = CONCEPT_CONFIGS[concept]
    gdir = BASE / d / "graph_files"
    f = gdir / f"{concept}_probe_L{layer}_{pos_label}.json"
    if not f.exists():
        return None
    nodes = json.loads(f.read_text())["nodes"]
    return {
        (str(n["layer"]), int(n["feature"]))
        for n in nodes
        if n["layer"] not in ("E",) and not n.get("is_target_logit", False)
    }

def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0

def mean_clt_depth(features: set[tuple[str, int]]) -> float:
    depths = []
    for layer_str, _ in features:
        try:
            depths.append(int(layer_str))
        except ValueError:
            pass
    return sum(depths) / len(depths) if depths else 0.0

# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    lines = []
    def p(s=""):
        print(s); lines.append(s)

    p("Probe Layer Comparison — Feature Overlap Across Iso-Accuracy Layers")
    p("=" * 68)
    p(f"ACC_THRESHOLD = {ACC_THRESHOLD:.0%}  (layers within this band are compared)")
    p()

    for concept in ["toxicity", "sentiment", "reasoning", "truthfulness"]:
        val_accs = load_val_accs(concept)
        layers = sorted(val_accs)

        # Load feature sets
        feat = {}
        for L in layers:
            fs = load_feature_set(concept, L)
            if fs is not None:
                feat[L] = fs

        p(f"{'─'*68}")
        p(f"CONCEPT: {concept.upper()}")
        p(f"{'─'*68}")
        p()

        # ── 1. Val-acc + feature-set size per layer ───────────────────────
        p(f"  {'L':>3}  {'val_acc':>8}  {'n_feats':>8}  {'mean_clt_depth':>15}  {'n_feats_change':>16}")
        p("  " + "-" * 56)
        prev_fs = None
        for L in layers:
            va = val_accs.get(L, float("nan"))
            fs = feat.get(L)
            n = len(fs) if fs else 0
            depth = mean_clt_depth(fs) if fs else float("nan")
            change = ""
            if prev_fs is not None and fs is not None:
                delta = len(fs) - len(prev_fs)
                j = jaccard(fs, prev_fs)
                change = f"Δ={delta:+d}  J(L-1)={j:.3f}"
            p(f"  {L:>3}  {va:>8.4f}  {n:>8}  {depth:>15.2f}  {change}")
            prev_fs = fs
        p()

        # ── 2. Iso-accuracy pairs (within ACC_THRESHOLD) ──────────────────
        p(f"  Pairs within {ACC_THRESHOLD:.0%} accuracy:")
        p(f"  {'L_a':>4}  {'L_b':>4}  {'acc_a':>7}  {'acc_b':>7}  {'Jaccard':>8}  {'shared':>7}  {'only_a':>7}  {'only_b':>7}  verdict")
        p("  " + "-" * 90)

        pair_count = 0
        for i, La in enumerate(layers):
            for Lb in layers[i+1:]:
                if abs(val_accs[La] - val_accs[Lb]) > ACC_THRESHOLD:
                    continue
                if La not in feat or Lb not in feat:
                    continue
                fa, fb = feat[La], feat[Lb]
                j = jaccard(fa, fb)
                shared = len(fa & fb)
                only_a = len(fa - fb)
                only_b = len(fb - fa)

                # Verdict
                if j >= 0.50:
                    verdict = "redundant (same circuit)"
                elif j >= 0.20:
                    verdict = "partial overlap"
                else:
                    verdict = "different circuits"

                p(f"  {La:>4}  {Lb:>4}  {val_accs[La]:>7.4f}  {val_accs[Lb]:>7.4f}"
                  f"  {j:>8.3f}  {shared:>7}  {only_a:>7}  {only_b:>7}  {verdict}")
                pair_count += 1

        if pair_count == 0:
            p("  (no pairs within threshold)")
        p()

        # ── 3. Plateau detection + recommendation ─────────────────────────
        peak_acc = max(val_accs.values())
        plateau_layers = [L for L in layers if val_accs[L] >= peak_acc - ACC_THRESHOLD and L in feat]
        p(f"  Accuracy plateau (within {ACC_THRESHOLD:.0%} of peak {peak_acc:.4f}):")
        p(f"    Layers in plateau: {plateau_layers}")

        # Load belief_curve decision layer
        belief_layer = None
        bc_path = BASE / CONCEPT_CONFIGS[concept][0] / "belief_curve.json"
        if bc_path.exists():
            bc = json.loads(bc_path.read_text())
            belief_layer = bc.get("decision_layer")
        if belief_layer is not None:
            p(f"    Belief-curve decision layer: L{belief_layer}")

        # Detect circuit cumulativity: is the earliest plateau a subset of later ones?
        if len(plateau_layers) >= 2:
            earliest = plateau_layers[0]
            fa_early = feat.get(earliest, set())
            n_later_contain_all = sum(
                1 for L in plateau_layers[1:]
                if fa_early and fa_early.issubset(feat.get(L, set()))
            )
            cumulative = n_later_contain_all == len(plateau_layers) - 1
            if cumulative:
                p(f"    ★ Circuit is CUMULATIVE: L{earliest}'s {len(fa_early)} features")
                p(f"      are a strict subset of ALL later plateau layers.")
                p(f"      Each deeper layer adds features but drops none.")
            else:
                p(f"    Circuit is NOT strictly cumulative (some features lost with depth).")

        # Find where consecutive plateau Jaccard first stabilises (J > 0.90)
        first_stable = None
        for i in range(len(plateau_layers) - 1):
            La, Lb = plateau_layers[i], plateau_layers[i + 1]
            if La in feat and Lb in feat:
                j = jaccard(feat[La], feat[Lb])
                if j >= 0.90 and first_stable is None:
                    first_stable = La

        # Recommendation logic:
        # 1. belief_curve layer in plateau → use it (causally meaningful)
        # 2. else: first stable-Jaccard layer in plateau
        # 3. else: last plateau layer (deepest, richest features)
        if belief_layer is not None and belief_layer in plateau_layers:
            rec = belief_layer
            reason = "belief-curve decision layer (causally meaningful) is in the accuracy plateau"
        elif first_stable is not None:
            rec = first_stable
            reason = f"first layer where consecutive plateau Jaccard ≥ 0.90 (circuit stabilised)"
        elif plateau_layers:
            rec = plateau_layers[-1]
            reason = "deepest plateau layer (richest feature set, no stable Jaccard found)"
        else:
            rec = max(val_accs, key=val_accs.get)
            reason = "highest accuracy layer (no plateau found)"

        p(f"")
        p(f"    ► RECOMMENDATION: use L{rec}")
        p(f"      Reason: {reason}")
        if belief_layer is not None and belief_layer not in plateau_layers:
            p(f"      Note: belief-curve layer L{belief_layer} is NOT in the 2% plateau")
            p(f"      (val_acc={val_accs.get(belief_layer, float('nan')):.4f} vs peak {peak_acc:.4f}).")
            p(f"      Consider it anyway for causal interpretability.")
        p()

    p("=" * 68)
    p("Summary — Which probe layer to use?")
    p("=" * 68)
    p()
    p("  Rule: among layers within ACC_THRESHOLD of peak accuracy,")
    p("  prefer the EARLIEST if circuit Jaccards between plateau layers")
    p("  are high (same circuit, lower depth = simpler), or the layer")
    p("  where Jaccard first stabilises (circuit has converged).")
    p()
    p("  Jaccard interpretation:")
    p("    >= 0.50 → same circuit, either layer is equivalent")
    p("    0.20–0.49 → partial overlap, different emphasis")
    p("    <  0.20 → genuinely different circuits at similar accuracy")
    p("             → deeper layer preferred (more abstract features)")

    out = BASE / "probe_layer_comparison.txt"
    out.write_text("\n".join(lines) + "\n")
    print(f"\n[done] Written to {out}")

if __name__ == "__main__":
    main()
