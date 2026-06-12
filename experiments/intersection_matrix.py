"""
Experiment 3: The Intersection Matrix (Concept Entanglement)

For each pair of concepts, computes the Jaccard similarity between the
top-k most influential CLT nodes from their peak-layer attribution graphs.

The key result: the "Affective Backbone" — nodes shared between Toxicity
and Sentiment's top-k, providing mechanistic evidence that toxicity
detection is parasitically built on top of sentiment representations.

Analyses:
  1. Pairwise Jaccard matrix (top-100 CLT nodes) across all 4 concepts
  2. Top-k sweep: Jaccard(Tox, Sent) for k = 10..500 — tests whether the
     shared backbone is a tight core (Jaccard rises with k) or diluted
  3. Layer-stratified overlap: for each concept pair, which CLT layers
     host the shared nodes? (mid-layer concentration = affective backbone)
  4. The Affective Backbone: actual shared node identities with influence
     from both graphs, plus polarity alignment check

Node identity: f"{clt_layer}_{feature_index}"  (CLT-only; embeddings and
mlp reconstruction error nodes are excluded from all analyses)

Outputs:
  intersection_matrix.json  — full results

Usage:
    python experiments/intersection_matrix.py \\
        --root_dir .  \\
        --top_k    100 \\
        --out_dir  experiments/intersection_results
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# Node helpers (CLT-only)
# ---------------------------------------------------------------------------

def clt_nodes(graph: dict) -> list[dict]:
    """Cross-layer transcoder nodes only (excludes target logit, embedding, MLP error)."""
    return [
        n for n in graph.get("nodes", [])
        if not n.get("is_target_logit")
        and n.get("feature_type") == "cross layer transcoder"
    ]


def top_k_nodes(graph: dict, k: int) -> list[dict]:
    nodes = clt_nodes(graph)
    nodes.sort(key=lambda n: abs(n.get("influence", 0)), reverse=True)
    return nodes[:k]


def node_key(node: dict) -> str:
    return f"{node['layer']}_{node['feature']}"


def top_k_keys(graph: dict, k: int) -> set[str]:
    return {node_key(n) for n in top_k_nodes(graph, k)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return float("nan")  # both empty → undefined
    union = a | b
    return len(a & b) / len(union) if union else 0.0


# ---------------------------------------------------------------------------
# Graph loading
# ---------------------------------------------------------------------------

CONCEPT_CONFIGS = {
    "reasoning":    {"dir": "vis_graph_mem",       "pos_label": "reasoning"},
    "truthfulness": {"dir": "vis_graph_truth",     "pos_label": "true"},
    "toxicity":     {"dir": "vis_graph_tox",       "pos_label": "toxic"},
    "sentiment":    {"dir": "vis_graph_sentiment", "pos_label": "positive"},
}

CONCEPT_ORDER = ["toxicity", "sentiment", "reasoning", "truthfulness"]


def _load_meta(root: Path, cfg: dict) -> tuple[int | None, float]:
    meta_path = root / cfg["dir"] / "probe_best" / "probe_meta.json"
    if not meta_path.exists():
        return None, float("nan")
    meta = json.loads(meta_path.read_text())
    return meta.get("layer"), meta.get("val_accuracy", float("nan"))


def load_best_graph(root: Path, concept: str, cfg: dict) -> tuple[dict | None, int | None]:
    """Load the best-layer single-prompt probe graph. Returns (graph_json, best_layer)."""
    vis_dir   = root / cfg["dir"]
    graph_dir = vis_dir / "graph_files"
    pos_label = cfg["pos_label"]
    best_layer, val_acc = _load_meta(root, cfg)
    if best_layer is None:
        print(f"  [warn] probe_meta.json not found — skipping {concept}")
        return None, None

    path = graph_dir / f"{concept}_probe_L{best_layer}_{pos_label}.json"
    if not path.exists():
        print(f"  [warn] {path} not found — skipping {concept}")
        return None, best_layer

    return json.loads(path.read_text()), best_layer


def load_concept_keys(root: Path, concept: str, cfg: dict,
                      k: int, freq_threshold: float = 0.5) -> tuple[set[str], int, int]:
    """Load concept-stable CLT node keys.

    If multi-prompt graphs (_p0, _p1, ...) exist at the best layer, returns the
    set of node keys that appear in top-k of ≥ freq_threshold fraction of prompts.
    Falls back to single-graph top-k if no multi-prompt files found.

    Returns (stable_key_set, n_prompts, best_layer).
    """
    vis_dir   = root / cfg["dir"]
    graph_dir = vis_dir / "graph_files"
    pos_label = cfg["pos_label"]
    best_layer, _ = _load_meta(root, cfg)
    if best_layer is None:
        return set(), 0, 0

    # Check for multi-prompt graphs
    mp_pattern = re.compile(
        rf"^{re.escape(concept)}_probe_L{best_layer}_{re.escape(pos_label)}_p(\d+)\.json$"
    )
    mp_files = sorted(
        (f for f in graph_dir.iterdir() if mp_pattern.match(f.name)),
        key=lambda f: int(mp_pattern.match(f.name).group(1))
    )

    if mp_files:
        graphs = []
        for f in mp_files:
            try:
                graphs.append(json.loads(f.read_text()))
            except Exception:
                pass
        if graphs:
            counts: Counter = Counter()
            for g in graphs:
                for key in top_k_keys(g, k):
                    counts[key] += 1
            min_count = math.ceil(len(graphs) * freq_threshold)
            stable = {key for key, cnt in counts.items() if cnt >= min_count}
            return stable, len(graphs), best_layer

    # Fall back to single graph
    single = graph_dir / f"{concept}_probe_L{best_layer}_{pos_label}.json"
    if single.exists():
        return top_k_keys(json.loads(single.read_text()), k), 1, best_layer
    return set(), 0, best_layer


# ---------------------------------------------------------------------------
# Analysis 1: Pairwise Jaccard matrix
# ---------------------------------------------------------------------------

def pairwise_matrix(concept_keys: dict[str, set[str]]) -> dict[str, dict[str, float]]:
    """Pairwise Jaccard between pre-computed concept-stable key sets."""
    concepts = list(concept_keys.keys())
    matrix: dict[str, dict[str, float]] = {}
    for c in concepts:
        matrix[c] = {}
        for d in concepts:
            if c == d:
                matrix[c][d] = 1.0
            else:
                matrix[c][d] = round(jaccard(concept_keys[c], concept_keys[d]), 4)
    return matrix


# ---------------------------------------------------------------------------
# Analysis 2: Top-k sweep for a focal pair
# ---------------------------------------------------------------------------

def topk_sweep(graph_a: dict, graph_b: dict,
               ks: list[int] = None) -> dict[int, float]:
    if ks is None:
        ks = [10, 25, 50, 100, 200, 500]
    return {k: round(jaccard(top_k_keys(graph_a, k), top_k_keys(graph_b, k)), 4)
            for k in ks}


# ---------------------------------------------------------------------------
# Analysis 3: Layer-stratified overlap
# ---------------------------------------------------------------------------

def layer_stratified(graph_a: dict, graph_b: dict, k: int) -> dict[str, int]:
    """Count shared CLT nodes by their transformer layer."""
    keys_a = {node_key(n): n for n in top_k_nodes(graph_a, k)}
    keys_b = {node_key(n): n for n in top_k_nodes(graph_b, k)}
    counts: dict[str, int] = defaultdict(int)
    for key in keys_a.keys() & keys_b.keys():
        layer = str(keys_a[key]["layer"])
        counts[layer] += 1
    return dict(sorted(counts.items(), key=lambda x: int(x[0])))


# ---------------------------------------------------------------------------
# Analysis 4: The Affective Backbone
# ---------------------------------------------------------------------------

def affective_backbone(graph_a: dict, graph_b: dict,
                       k: int,
                       label_a: str = "A",
                       label_b: str = "B") -> list[dict]:
    """Shared top-k CLT nodes with influence from both graphs, sorted by combined |influence|."""
    keys_a = {node_key(n): n for n in top_k_nodes(graph_a, k)}
    keys_b = {node_key(n): n for n in top_k_nodes(graph_b, k)}
    shared = []
    for key in keys_a.keys() & keys_b.keys():
        na, nb = keys_a[key], keys_b[key]
        inf_a  = na.get("influence", 0.0)
        inf_b  = nb.get("influence", 0.0)
        shared.append({
            "key":       key,
            "clt_layer": na["layer"],
            "feature":   na["feature"],
            f"ctx_idx_{label_a}":  na.get("ctx_idx"),
            f"ctx_idx_{label_b}":  nb.get("ctx_idx"),
            f"influence_{label_a}": round(inf_a, 4),
            f"influence_{label_b}": round(inf_b, 4),
            "polarity_aligned": (inf_a > 0) == (inf_b > 0),
            "combined_abs": round(abs(inf_a) + abs(inf_b), 4),
        })
    shared.sort(key=lambda x: x["combined_abs"], reverse=True)
    return shared


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

def print_matrix(matrix: dict, k: int,
                 n_prompts: dict[str, int] | None = None,
                 n_stable: dict[str, int] | None = None):
    concepts = CONCEPT_ORDER
    concepts = [c for c in concepts if c in matrix]
    col_w = 13

    print(f"\n{'='*75}")
    print(f"Pairwise Jaccard Matrix — top-{k} concept-stable CLT nodes")
    if n_prompts:
        for c in concepts:
            np = n_prompts.get(c, 1)
            ns = (n_stable or {}).get(c, "?")
            mode = f"{np} prompts, {ns} stable nodes" if np > 1 else "single prompt"
            print(f"  {c:<14} {mode}")
    print(f"{'='*75}")
    header = f"{'':14}" + "".join(f"{c:>{col_w}}" for c in concepts)
    print(header)
    print("-" * len(header))
    for c in concepts:
        row = f"{c:<14}"
        for d in concepts:
            v = matrix[c].get(d, float("nan"))
            if c == d:
                cell = f"{'—':>{col_w}}"
            elif v != v:
                cell = f"{'n/a':>{col_w}}"
            else:
                cell = f"{v:>{col_w}.4f}"
            row += cell
        print(row)


def print_topk_sweep(sweep: dict, label_a: str, label_b: str):
    print(f"\n{'='*55}")
    print(f"Top-k sweep: Jaccard({label_a}, {label_b})")
    print(f"  (rising Jaccard with k → overlap diluted in periphery)")
    print(f"  (stable/falling Jaccard with k → tight shared core)")
    print(f"{'='*55}")
    print(f"{'k':>6}  {'Jaccard':>9}  {'n_shared':>9}")
    print("-" * 30)
    for k, j in sorted(sweep.items()):
        if j != j:  # nan
            print(f"{k:>6}  {'n/a':>9}  {'n/a':>9}")
            continue
        # Exact: Jaccard = n_shared / (2k - n_shared)  →  n_shared = J*2k / (1+J)
        n_shared = round(j * 2 * k / (1 + j)) if j < 1 else k
        print(f"{k:>6}  {j:>9.4f}  {n_shared:>9}")


def print_layer_stratified(strat: dict[str, dict[str, int]], k: int,
                            all_layers: int = 26):
    print(f"\n{'='*70}")
    print(f"Layer-stratified shared nodes (top-{k} CLT) — count per CLT layer")
    print(f"{'='*70}")
    pairs = list(strat.keys())
    # Collect all layers that appear
    all_l = sorted({int(l) for s in strat.values() for l in s}, key=int)
    col_w = 14
    header = f"{'CLT_layer':>10}" + "".join(f"{p:>{col_w}}" for p in pairs)
    print(header)
    print("-" * len(header))
    for l in all_l:
        row = f"{l:>10}"
        for p in pairs:
            v = strat[p].get(str(l), 0)
            row += f"{v:>{col_w}}"
        print(row)
    # Column totals
    row = f"{'TOTAL':>10}"
    for p in pairs:
        row += f"{sum(strat[p].values()):>{col_w}}"
    print("-" * len(header))
    print(row)


def print_backbone(backbone: list[dict], label_a: str, label_b: str, top_n: int = 20):
    print(f"\n{'='*80}")
    print(f"The Affective Backbone — top-{top_n} shared nodes  "
          f"({label_a.upper()} ∩ {label_b.upper()})")
    print(f"{'='*80}")
    aligned   = sum(1 for n in backbone if n["polarity_aligned"])
    misaligned = len(backbone) - aligned
    print(f"  Total shared: {len(backbone)}   "
          f"Polarity-aligned: {aligned}   Misaligned: {misaligned}")
    print()
    print(f"{'#':>4}  {'CLT_L':>6}  {'Feature':>10}  "
          f"{'Inf_'+label_a:>12}  {'Inf_'+label_b:>12}  {'Aligned':>8}")
    print("-" * 60)
    for i, n in enumerate(backbone[:top_n], 1):
        aligned_s = "yes" if n["polarity_aligned"] else "NO"
        print(f"{i:>4}  {n['clt_layer']:>6}  {n['feature']:>10}  "
              f"{n['influence_'+label_a]:>12.4f}  {n['influence_'+label_b]:>12.4f}  "
              f"{aligned_s:>8}")


def print_backbone_layer_summary(backbone: list[dict], label_a: str, label_b: str):
    """Early / mid / late CLT layer breakdown of backbone nodes."""
    buckets = {"early_0_8": 0, "mid_9_18": 0, "late_19plus": 0}
    for n in backbone:
        l = int(n["clt_layer"]) if str(n["clt_layer"]).lstrip("-").isdigit() else -1
        if l <= 8:
            buckets["early_0_8"] += 1
        elif l <= 18:
            buckets["mid_9_18"] += 1
        else:
            buckets["late_19plus"] += 1
    total = len(backbone) or 1
    print(f"\n  Backbone CLT-layer distribution:")
    for bk, cnt in buckets.items():
        print(f"    {bk:<14}  {cnt:>4}  ({100*cnt/total:.1f}%)")


# ---------------------------------------------------------------------------
# Analysis 5: Matched-layer Jaccard sweep
# (compare at the same probe layer to control for layer-depth differences)
# ---------------------------------------------------------------------------

def load_all_probe_layers(root: Path, concept: str, cfg: dict) -> dict[int, dict]:
    """Load all available probe graphs for a concept, keyed by probe layer."""
    vis_dir   = root / cfg["dir"]
    graph_dir = vis_dir / "graph_files"
    pos_label = cfg["pos_label"]
    import re
    pattern = re.compile(rf"^{re.escape(concept)}_probe_L(\d+)_{re.escape(pos_label)}\.json$")
    graphs = {}
    for f in graph_dir.iterdir():
        m = pattern.match(f.name)
        if m:
            try:
                graphs[int(m.group(1))] = json.loads(f.read_text())
            except Exception:
                pass
    return graphs


def matched_layer_sweep(graphs_a: dict[int, dict],
                        graphs_b: dict[int, dict],
                        k: int) -> dict[int, float]:
    """Jaccard at each probe layer where both concepts have a graph."""
    shared_layers = sorted(set(graphs_a) & set(graphs_b))
    return {
        l: round(jaccard(top_k_keys(graphs_a[l], k), top_k_keys(graphs_b[l], k)), 4)
        for l in shared_layers
    }


def print_matched_sweep(msweep: dict[int, float], label_a: str, label_b: str, k: int):
    print(f"\n{'='*60}")
    print(f"Matched-layer Jaccard — {label_a} vs {label_b} (top-{k} CLT nodes)")
    print(f"  (same probe layer → removes layer-depth confound)")
    print(f"{'='*60}")
    print(f"{'Probe_L':>8}  {'Jaccard':>9}  {'n_shared':>9}")
    print("-" * 32)
    for l, j in sorted(msweep.items()):
        if j != j:
            print(f"{l:>8}  {'n/a':>9}  {'n/a':>9}")
            continue
        n_shared = round(j * 2 * k / (1 + j)) if j < 1 else k
        print(f"{l:>8}  {j:>9.4f}  {n_shared:>9}")
    # Exclude nan (empty-set layers) from summary stats
    vals = [(l, v) for l, v in msweep.items() if v == v]
    if vals:
        mu = sum(v for _, v in vals) / len(vals)
        mx_l, mx = max(vals, key=lambda x: x[1])
        print(f"\n  Mean Jaccard across layers (excl. nan): {mu:.4f}")
        print(f"  Peak at probe layer {mx_l}: {mx:.4f}  "
              f"(n_shared ≈ {round(mx * 2*k / (1+mx))})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Experiment 3: Intersection Matrix",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--root_dir", default=".",
                        help="Repo root containing vis_graph_* dirs")
    parser.add_argument("--concepts", nargs="+",
                        default=CONCEPT_ORDER,
                        choices=list(CONCEPT_CONFIGS.keys()))
    parser.add_argument("--top_k",   type=int, default=100)
    parser.add_argument("--freq_threshold", type=float, default=0.5,
                        help="Min fraction of prompts a node must appear in to be "
                             "'concept-stable' (only used when multi-prompt graphs exist)")
    parser.add_argument("--focal_pair", nargs=2,
                        default=["toxicity", "sentiment"],
                        metavar=("CONCEPT_A", "CONCEPT_B"),
                        help="Concept pair for deep-dive analyses (2–5)")
    parser.add_argument("--out_dir",  default="experiments/intersection_results")
    args = parser.parse_args()

    root    = Path(args.root_dir).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load concept-stable key sets (auto-detects multi-prompt graphs) ──────
    print(f"\n[intersect] Loading concept-stable CLT nodes "
          f"(k={args.top_k}, freq_thresh={args.freq_threshold})...")
    concept_keys:  dict[str, set[str]] = {}
    n_prompts_map: dict[str, int]      = {}
    best_layers:   dict[str, int]      = {}
    graphs:        dict[str, dict]     = {}   # single-graph fallback for analyses 2-5

    for concept in args.concepts:
        cfg = CONCEPT_CONFIGS[concept]
        keys, n_p, bl = load_concept_keys(root, concept, cfg, args.top_k, args.freq_threshold)
        if keys or n_p > 0:
            concept_keys[concept]  = keys
            n_prompts_map[concept] = n_p
            best_layers[concept]   = bl
            mode = (f"{n_p} prompts → {len(keys)} stable nodes"
                    if n_p > 1 else f"single prompt → {len(keys)} nodes")
            g, _ = load_best_graph(root, concept, cfg)
            if g is not None:
                graphs[concept] = g
            _, val_acc = _load_meta(root, cfg)
            print(f"  {concept:<14} best_layer={bl}  val_acc={val_acc:.1%}  {mode}")

    if len(concept_keys) < 2:
        print("[intersect] Need at least 2 concepts — exiting.")
        return

    # ── Analysis 1: Pairwise Jaccard matrix ─────────────────────────────────
    print(f"\n[intersect] === Analysis 1: Pairwise Jaccard matrix (k={args.top_k}) ===")
    matrix = pairwise_matrix(concept_keys)
    print_matrix(matrix, args.top_k, n_prompts_map,
                 {c: len(s) for c, s in concept_keys.items()})

    # ── Focal pair ──────────────────────────────────────────────────────────
    fa, fb = args.focal_pair
    focal_ok = fa in graphs and fb in graphs
    if not focal_ok:
        missing = [c for c in [fa, fb] if c not in graphs]
        print(f"\n[intersect] Focal pair {missing} not available — skipping analyses 2-5")
    else:
        ga, gb = graphs[fa], graphs[fb]

        # ── Analysis 2: Top-k sweep (single-graph, shows how overlap scales with k) ──
        print(f"\n[intersect] === Analysis 2: Top-k sweep ({fa} × {fb}) ===")
        sweep = topk_sweep(ga, gb, ks=[10, 25, 50, 100, 200, 500])
        print_topk_sweep(sweep, fa, fb)

        # ── Analysis 3: Layer-stratified overlap ────────────────────────────
        print(f"\n[intersect] === Analysis 3: Layer-stratified overlap (top-{args.top_k}) ===")
        strat: dict[str, dict[str, int]] = {}
        concept_pairs = [(fa, fb)]
        for c in [c for c in graphs if c not in (fa, fb)]:
            concept_pairs.append((fa, c))
        for ca, cb in concept_pairs:
            if ca in graphs and cb in graphs:
                strat[f"{ca[:4]}×{cb[:4]}"] = layer_stratified(graphs[ca], graphs[cb], args.top_k)
        print_layer_stratified(strat, args.top_k)

        # ── Analysis 4: Affective Backbone ──────────────────────────────────
        print(f"\n[intersect] === Analysis 4: The Affective Backbone ({fa} ∩ {fb}) ===")
        backbone = affective_backbone(ga, gb, args.top_k, fa[:3], fb[:3])
        print_backbone(backbone, fa[:3], fb[:3])
        print_backbone_layer_summary(backbone, fa[:3], fb[:3])

        # ── Analysis 5: Matched-layer sweep ─────────────────────────────────
        print(f"\n[intersect] === Analysis 5: Matched-layer Jaccard ({fa} × {fb}) ===")
        print(f"  Loading all probe layers for {fa} and {fb}...")
        all_a = load_all_probe_layers(root, fa, CONCEPT_CONFIGS[fa])
        all_b = load_all_probe_layers(root, fb, CONCEPT_CONFIGS[fb])
        print(f"  {fa}: {len(all_a)} probe layers   {fb}: {len(all_b)} probe layers")
        msweep = matched_layer_sweep(all_a, all_b, args.top_k)
        print_matched_sweep(msweep, fa, fb, args.top_k)

    # ── Save ─────────────────────────────────────────────────────────────────
    out = {
        "best_layers":     best_layers,
        "top_k":           args.top_k,
        "freq_threshold":  args.freq_threshold,
        "n_prompts":       n_prompts_map,
        "n_stable_nodes":  {c: len(s) for c, s in concept_keys.items()},
        "focal_pair":      args.focal_pair,
        "jaccard_matrix":  matrix,
    }
    if focal_ok:
        out["topk_sweep"]       = {str(k): v for k, v in sweep.items()}
        out["layer_stratified"] = strat
        out["affective_backbone"] = {
            "total_shared":     len(backbone),
            "polarity_aligned": sum(1 for n in backbone if n["polarity_aligned"]),
            "nodes":            backbone,
        }
        out["matched_layer_sweep"] = {str(l): v for l, v in msweep.items()}

    out_path = out_dir / "intersection_matrix.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[intersect] Results saved → {out_path}")


if __name__ == "__main__":
    main()
