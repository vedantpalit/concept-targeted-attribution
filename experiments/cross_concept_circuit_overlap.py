"""
Cross-Concept Circuit Overlap — All Four Concepts × All Layers

For each of the 6 concept pairs × 26 layers, pools CLT features across
available multi-prompt graphs (p0–p9, single-prompt fallback) and computes:

  jaccard          |A∩B| / |A∪B|
  overlap_coef     |A∩B| / min(|A|,|B|)   (size-fair)
  weighted_jaccard sum(min(w_a,w_b)) / sum(max(w_a,w_b))
  r_excl / t_excl  |X only| / |X|          (circuit exclusivity)
  depth_shared     mean CLT depth of shared features
  depth_*_only     mean CLT depth of concept-exclusive features

Feature identity: (clt_layer, feature_index), pooled over token positions.
Exclusions: embedding nodes ('E'), target logits, feature index < 0.

Output: cross_concept_circuit_overlap.txt
"""

from __future__ import annotations

import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

CONCEPT_META = {
    "toxicity":     ("vis_graph_tox",       "toxic"),
    "sentiment":    ("vis_graph_sentiment", "positive"),
    "reasoning":    ("vis_graph_mem",       "reasoning"),
    "truthfulness": ("vis_graph_truth",     "true"),
}
CONCEPTS = list(CONCEPT_META)

REC_LAYERS = {
    "toxicity":     22,
    "sentiment":    22,
    "reasoning":    15,
    "truthfulness": 14,
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_feature_weights(path: Path) -> dict[tuple[str, int], float]:
    nodes = json.loads(path.read_text())["nodes"]
    weights: dict[tuple[str, int], float] = defaultdict(float)
    for n in nodes:
        if n["layer"] in ("E",):
            continue
        if n.get("is_target_logit", False):
            continue
        feat_idx = int(n["feature"])
        if feat_idx < 0:
            continue
        key = (str(n["layer"]), feat_idx)
        weights[key] += abs(float(n.get("influence", 0.0)))
    return dict(weights)


def pooled_weights(concept: str, layer: int) -> dict[tuple[str, int], float]:
    d, pos_label = CONCEPT_META[concept]
    gdir = BASE / d / "graph_files"

    pattern = re.compile(
        rf"^{concept}_probe_L{layer}_{pos_label}_p(\d+)\.json$"
    )
    multi = [f for f in gdir.iterdir() if pattern.match(f.name)]

    if multi:
        combined: dict[tuple[str, int], float] = defaultdict(float)
        for f in sorted(multi):
            for k, v in load_feature_weights(f).items():
                combined[k] += v
        return dict(combined)

    single = gdir / f"{concept}_probe_L{layer}_{pos_label}.json"
    if single.exists():
        return load_feature_weights(single)
    return {}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def overlap_coef(a: set, b: set) -> float:
    denom = min(len(a), len(b))
    return len(a & b) / denom if denom else 0.0


def weighted_jaccard(wa: dict, wb: dict) -> float:
    all_keys = set(wa) | set(wb)
    num = sum(min(wa.get(k, 0.0), wb.get(k, 0.0)) for k in all_keys)
    den = sum(max(wa.get(k, 0.0), wb.get(k, 0.0)) for k in all_keys)
    return num / den if den else 0.0


def mean_clt_depth(features: set) -> float:
    depths = []
    for layer_str, _ in features:
        try:
            depths.append(int(layer_str))
        except ValueError:
            pass
    return sum(depths) / len(depths) if depths else 0.0


def depth_buckets(features: set) -> dict[str, int]:
    b = {"L0": 0, "L1-4": 0, "L5-9": 0, "L10+": 0}
    for layer_str, _ in features:
        try:
            d = int(layer_str)
            if d == 0:      b["L0"]    += 1
            elif d <= 4:    b["L1-4"]  += 1
            elif d <= 9:    b["L5-9"]  += 1
            else:           b["L10+"]  += 1
        except ValueError:
            pass
    return b


def load_val_accs(concept: str) -> dict[int, float]:
    d = CONCEPT_META[concept][0]
    ls = json.loads((BASE / d / "layer_summary.json").read_text())
    raw = ls.get("probe_val_accs", {})
    if isinstance(raw, dict):
        return {int(k): float(v) for k, v in raw.items()}
    layers_list = ls.get("layers", list(range(len(raw))))
    return {int(L): float(v) for L, v in zip(layers_list, raw)}


def plateau_layers(concept: str, threshold: float = 0.02) -> set[int]:
    accs = load_val_accs(concept)
    peak = max(accs.values())
    return {L for L, v in accs.items() if v >= peak - threshold}


def _has_multi(concept: str, layer: int) -> bool:
    d, pos_label = CONCEPT_META[concept]
    gdir = BASE / d / "graph_files"
    pat = re.compile(rf"^{concept}_probe_L{layer}_{pos_label}_p0\.json$")
    return any(pat.match(f.name) for f in gdir.iterdir())


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    lines = []
    def p(s=""): print(s); lines.append(s)

    layers = sorted(load_val_accs("toxicity").keys())
    plateaus = {c: plateau_layers(c) for c in CONCEPTS}
    pairs = list(itertools.combinations(CONCEPTS, 2))

    p("Cross-Concept Circuit Overlap — All Four Concepts × All Layers")
    p("=" * 68)
    p("Feature: (clt_layer, feature_index), pooled over positions.")
    p("Pooling: union across p0–p9 (summed influence) where available.")
    p("Exclusions: embedding nodes, target logits, feature index < 0.")
    p()

    # ── Per-pair per-layer tables ─────────────────────────────────────────────
    pair_data: dict[tuple, dict[int, dict]] = {}

    for ca, cb in pairs:
        accs_a = load_val_accs(ca)
        accs_b = load_val_accs(cb)

        p(f"{'─'*68}")
        p(f"PAIR: {ca.upper()} vs {cb.upper()}")
        p(f"{'─'*68}")
        p(f"  {'L':>3}  {ca[:5]+'_n':>7}  {cb[:5]+'_n':>7}  {'shared':>7}"
          f"  {'jacc':>7}  {'ovlp':>7}  {'wt_j':>7}"
          f"  {'a_ex':>6}  {'b_ex':>6}  {'d_sh':>5}  {'d_ao':>5}  {'d_bo':>5}  notes")
        p("  " + "-" * 100)

        layer_data = {}
        for L in layers:
            wa = pooled_weights(ca, L)
            wb = pooled_weights(cb, L)
            if not wa and not wb:
                continue

            fa, fb = set(wa), set(wb)
            shared_s = fa & fb
            a_only   = fa - fb
            b_only   = fb - fa

            j   = jaccard(fa, fb)
            oc  = overlap_coef(fa, fb)
            wj  = weighted_jaccard(wa, wb)
            aex = len(a_only) / len(fa) if fa else 0.0
            bex = len(b_only) / len(fb) if fb else 0.0
            dsh = mean_clt_depth(shared_s)
            dao = mean_clt_depth(a_only)
            dbo = mean_clt_depth(b_only)

            notes = []
            if L in plateaus[ca]: notes.append(ca[:3].upper())
            if L in plateaus[cb]: notes.append(cb[:3].upper())
            if _has_multi(ca, L) or _has_multi(cb, L): notes.append("m")

            p(f"  {L:>3}  {len(fa):>7}  {len(fb):>7}  {len(shared_s):>7}"
              f"  {j:>7.4f}  {oc:>7.4f}  {wj:>7.4f}"
              f"  {aex:>6.3f}  {bex:>6.3f}  {dsh:>5.2f}  {dao:>5.2f}  {dbo:>5.2f}"
              f"  {' '.join(notes)}")

            layer_data[L] = dict(
                a_feats=len(fa), b_feats=len(fb), shared=len(shared_s),
                jaccard=j, overlap_coef=oc, weighted_jaccard=wj,
                a_excl=aex, b_excl=bex,
                depth_shared=dsh, depth_a_only=dao, depth_b_only=dbo,
                shared_set=shared_s, a_only_set=a_only, b_only_set=b_only,
                accs_a=accs_a.get(L), accs_b=accs_b.get(L),
            )
        pair_data[(ca, cb)] = layer_data
        p()

    # ── 4×4 overlap matrices at recommendation layers ─────────────────────────
    p("=" * 68)
    p("Overlap coefficient 4×4 matrices at recommendation layers")
    p("(overlap_coef = |A∩B| / min(|A|,|B|) — size-fair)")
    p("=" * 68)
    p()

    seen_rec = sorted(set(REC_LAYERS.values()))
    for rec_L in seen_rec:
        rec_concepts = [c for c, L in REC_LAYERS.items() if L == rec_L]
        p(f"  L{rec_L}  (rec layer for: {', '.join(rec_concepts)})")
        p(f"  {'':>14}" + "".join(f"  {c[:6]:>8}" for c in CONCEPTS))
        for ca in CONCEPTS:
            row = f"  {ca[:14]:<14}"
            for cb in CONCEPTS:
                if ca == cb:
                    row += f"  {'  1.000':>8}"
                    continue
                key = (ca, cb) if (ca, cb) in pair_data else (cb, ca)
                v = pair_data[key].get(rec_L, {}).get("overlap_coef", float("nan"))
                row += f"  {v:>8.4f}"
            p(row)
        p()

    # ── Weighted Jaccard matrices ─────────────────────────────────────────────
    p("Weighted Jaccard 4×4 matrices at recommendation layers")
    p("(weights = summed influence across pooled prompts)")
    p()
    for rec_L in seen_rec:
        rec_concepts = [c for c, L in REC_LAYERS.items() if L == rec_L]
        p(f"  L{rec_L}  (rec layer for: {', '.join(rec_concepts)})")
        p(f"  {'':>14}" + "".join(f"  {c[:6]:>8}" for c in CONCEPTS))
        for ca in CONCEPTS:
            row = f"  {ca[:14]:<14}"
            for cb in CONCEPTS:
                if ca == cb:
                    row += f"  {'  1.000':>8}"
                    continue
                key = (ca, cb) if (ca, cb) in pair_data else (cb, ca)
                v = pair_data[key].get(rec_L, {}).get("weighted_jaccard", float("nan"))
                row += f"  {v:>8.4f}"
            p(row)
        p()

    # ── CLT depth breakdown at rec layers for each pair ───────────────────────
    p("=" * 68)
    p("CLT depth breakdown of shared features at recommendation layers")
    p("=" * 68)
    p()
    for ca, cb in pairs:
        # Use each concept's own rec layer
        for rec_L, owner in [(REC_LAYERS[ca], ca), (REC_LAYERS[cb], cb)]:
            d = pair_data[(ca, cb)].get(rec_L, {})
            if not d:
                continue
            shared_s = d.get("shared_set", set())
            if not shared_s:
                continue
            bk = depth_buckets(shared_s)
            total = sum(bk.values())
            if total == 0:
                continue
            p(f"  {ca} vs {cb}  @ L{rec_L} ({owner} rec layer):"
              f"  {total} shared  mean_depth={d['depth_shared']:.2f}"
              f"  excl_a={d['a_excl']:.2f}  excl_b={d['b_excl']:.2f}")
            for bucket, cnt in bk.items():
                bar = "█" * int(20 * cnt / total)
                p(f"    {bucket:>5}: {cnt:>5} ({100*cnt/total:>5.1f}%)  {bar}")
        p()

    # ── Summary table ─────────────────────────────────────────────────────────
    p("=" * 68)
    p("Summary — mean metrics across all layers per pair")
    p("=" * 68)
    p()
    p(f"  {'pair':<26}  {'jacc':>7}  {'ovlp':>7}  {'wt_j':>7}  {'a_ex':>7}  {'b_ex':>7}")
    p("  " + "-" * 70)
    for (ca, cb), layer_data in sorted(pair_data.items()):
        if not layer_data:
            continue
        def _m(key): return sum(d[key] for d in layer_data.values()) / len(layer_data)
        p(f"  {ca+' vs '+cb:<26}"
          f"  {_m('jaccard'):>7.4f}  {_m('overlap_coef'):>7.4f}"
          f"  {_m('weighted_jaccard'):>7.4f}"
          f"  {_m('a_excl'):>7.3f}  {_m('b_excl'):>7.3f}")
    p()
    p("Metrics: jacc=Jaccard  ovlp=overlap_coef  wt_j=weighted_Jaccard")
    p("         a_ex/b_ex = fraction of each concept's features unique to it")
    p()
    p("Combined with probe direction cosine similarity (Step 1) and")
    p("cross-classification (Step 2), this completes the three-way comparison.")

    out = BASE / "cross_concept_circuit_overlap.txt"
    out.write_text("\n".join(lines) + "\n")
    print(f"\n[done] Written to {out}")


if __name__ == "__main__":
    main()
