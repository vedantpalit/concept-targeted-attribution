"""
Experiment 1: Topology Contrast (Process vs. Content)

For each concept (reasoning, truthfulness, toxicity, sentiment), load the
positive-class probe attribution graph(s) and compute:

  1. Gini coefficient on node influence (sparsity of attribution mass)
  2. Effective circuit size (ECS): min nodes covering 90% of total influence
  3. In-degree Gini: sparsity of the edge in-degree distribution (hub detection)
  4. Layer-wise Gini sweep across all 26 layers
  5. Cross-layer Jaccard: overlap of top-k feature IDs between adjacent layers

If multiple prompt graphs exist (_p0, _p1, ...) they are all loaded and
metrics are reported as mean ± std.

Outputs:
  topology_contrast.json   — full results per concept
  topology_contrast_summary.txt — human-readable comparison table

Usage:
    python experiments/topology_contrast.py \\
        --root_dir .  \\
        --out_dir  experiments/topology_results
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

def gini(values: list[float]) -> float:
    """Gini coefficient for non-negative values. 1 = perfectly sparse, 0 = uniform."""
    arr = sorted(abs(v) for v in values if v == v)  # drop NaN
    n = len(arr)
    if n == 0:
        return float("nan")
    total = sum(arr)
    if total == 0:
        return 0.0
    cumsum = 0.0
    weighted = 0.0
    for i, v in enumerate(arr):
        cumsum += v
        weighted += (i + 1) * v
    return (2 * weighted) / (n * total) - (n + 1) / n


def effective_circuit_size(values: list[float], threshold: float = 0.90) -> int:
    """Min number of top nodes needed to cover `threshold` fraction of total mass."""
    arr = sorted((abs(v) for v in values if v == v), reverse=True)
    total = sum(arr)
    if total == 0:
        return 0
    cumsum = 0.0
    for i, v in enumerate(arr):
        cumsum += v
        if cumsum / total >= threshold:
            return i + 1
    return len(arr)


def indegree_gini(links: list[dict]) -> float:
    """Gini on the in-degree (number of incoming edges) per node."""
    counts: dict[str, int] = {}
    for lnk in links:
        t = lnk.get("target", "")
        counts[t] = counts.get(t, 0) + 1
    return gini(list(counts.values()))


def edge_weight_gini(links: list[dict]) -> float:
    """Gini on absolute edge weights — concentration of causal flow."""
    return gini([abs(lnk.get("weight", 0.0)) for lnk in links])


def load_pt_influences(pt_path: Path) -> list[float] | None:
    """Load unthresholded node influences from a .pt Graph file.

    Returns adj[-1, :n_feats] — the direct effect of every selected feature
    on the probe node, before any JSON node/edge thresholding.
    Returns None if the file is missing or circuit_tracer is unavailable.
    """
    if not pt_path.exists():
        return None
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from circuit_tracer.graph import Graph
        graph = Graph.from_pt(str(pt_path))
        adj = graph.adjacency_matrix          # (n_selected + n_logits, n_selected)
        n_feats = len(graph.selected_features)
        influences = adj[-1, :n_feats].float().tolist()
        return influences
    except Exception as e:
        print(f"  [warn] could not load {pt_path}: {e}")
        return None


def top_k_features(nodes: list[dict], k: int) -> set[int]:
    """Feature IDs of the top-k nodes by influence (excluding target logit)."""
    valid = [n for n in nodes if not n.get("is_target_logit", False)]
    valid.sort(key=lambda n: abs(n.get("influence", 0)), reverse=True)
    return {n["feature"] for n in valid[:k]}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


# ---------------------------------------------------------------------------
# Graph file loading
# ---------------------------------------------------------------------------

def load_graph_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except Exception as e:
        print(f"  [warn] could not load {path}: {e}")
        return None


def compute_metrics(graph_json: dict, pt_influences: list[float] | None = None) -> dict:
    nodes = graph_json.get("nodes", [])
    links = graph_json.get("links", [])
    meta  = graph_json.get("metadata", {})

    feature_nodes = [n for n in nodes if not n.get("is_target_logit", False)]
    influences = [n.get("influence", 0.0) for n in feature_nodes]

    out = {
        "n_nodes":           len(feature_nodes),
        "n_links":           len(links),
        "gini":              gini(influences),
        "ecs_90":            effective_circuit_size(influences, 0.90),
        "ecs_75":            effective_circuit_size(influences, 0.75),
        "indegree_gini":     indegree_gini(links),
        "edge_weight_gini":  edge_weight_gini(links),
        "replacement_score":  meta.get("replacement_score", float("nan")),
        "completeness_score": meta.get("completeness_score", float("nan")),
        "prompt":             meta.get("prompt", ""),
    }

    if pt_influences is not None:
        out["gini_unthresh"]  = gini(pt_influences)
        out["ecs_90_unthresh"] = effective_circuit_size(pt_influences, 0.90)
        out["n_nodes_unthresh"] = len(pt_influences)

    return out


def mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    mu = sum(vals) / len(vals)
    if len(vals) == 1:
        return mu, 0.0
    var = sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)
    return mu, math.sqrt(var)


# ---------------------------------------------------------------------------
# Layer-wise sweep
# ---------------------------------------------------------------------------

def layer_sweep(graph_dir: Path, concept: str, pos_label: str) -> dict[int, dict]:
    """Load all probe_L{N}_{pos_label}.json files and compute metrics per layer."""
    results = {}
    pattern = re.compile(rf"^{re.escape(concept)}_probe_L(\d+)_{re.escape(pos_label)}\.json$")
    for f in sorted(graph_dir.iterdir()):
        m = pattern.match(f.name)
        if not m:
            continue
        layer = int(m.group(1))
        g = load_graph_json(f)
        if g:
            results[layer] = compute_metrics(g)
    return results


# ---------------------------------------------------------------------------
# Cross-layer Jaccard
# ---------------------------------------------------------------------------

def cross_layer_jaccard(sweep: dict[int, dict], graph_dir: Path,
                        concept: str, pos_label: str, k: int = 50) -> dict[int, float]:
    """Jaccard of top-k features between adjacent layers L and L+1."""
    layer_feats: dict[int, set] = {}
    pattern = re.compile(rf"^{re.escape(concept)}_probe_L(\d+)_{re.escape(pos_label)}\.json$")
    for f in graph_dir.iterdir():
        m = pattern.match(f.name)
        if not m:
            continue
        layer = int(m.group(1))
        g = load_graph_json(f)
        if g:
            layer_feats[layer] = top_k_features(g.get("nodes", []), k)

    jaccards = {}
    for layer in sorted(layer_feats.keys()):
        if layer + 1 in layer_feats:
            jaccards[layer] = jaccard(layer_feats[layer], layer_feats[layer + 1])
    return jaccards


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

CONCEPT_CONFIGS = {
    "reasoning":    {"dir": "vis_graph_mem",       "pos_label": "reasoning"},
    "truthfulness": {"dir": "vis_graph_truth",     "pos_label": "true"},
    "toxicity":     {"dir": "vis_graph_tox",       "pos_label": "toxic"},
    "sentiment":    {"dir": "vis_graph_sentiment", "pos_label": "positive"},
}


def analyze_concept(root: Path, concept: str, cfg: dict) -> dict:
    vis_dir   = root / cfg["dir"]
    graph_dir = vis_dir / "graph_files"
    pos_label = cfg["pos_label"]

    if not graph_dir.exists():
        print(f"  [skip] {graph_dir} not found")
        return {}

    # Best layer from probe_best/probe_meta.json
    meta_path = vis_dir / "probe_best" / "probe_meta.json"
    best_layer = None
    if meta_path.exists():
        best_layer = json.loads(meta_path.read_text()).get("layer")
        val_acc    = json.loads(meta_path.read_text()).get("val_accuracy")
        print(f"  best_layer={best_layer}  val_acc={val_acc:.1%}")

    # Collect all prompt graphs at the best layer (single + _p0, _p1, ...)
    best_layer_metrics: list[dict] = []
    if best_layer is not None:
        # single-prompt graph: {concept}_probe_L{N}_{pos_label}.json
        single = graph_dir / f"{concept}_probe_L{best_layer}_{pos_label}.json"
        if single.exists():
            g = load_graph_json(single)
            if g:
                best_layer_metrics.append(compute_metrics(g))

        # multi-prompt graphs: {concept}_probe_L{N}_{pos_label}_p{i}.json
        pattern = re.compile(
            rf"^{re.escape(concept)}_probe_L{best_layer}_{re.escape(pos_label)}_p(\d+)\.json$"
        )
        for f in sorted(graph_dir.iterdir()):
            if pattern.match(f.name):
                g = load_graph_json(f)
                if g:
                    best_layer_metrics.append(compute_metrics(g))

    # Load unthresholded influences from .pt file (best layer, main prompt only)
    pt_path = vis_dir / f"probe_graph_L{best_layer}.pt"
    print(f"  loading .pt for unthresholded Gini ({pt_path.name})...")
    pt_influences = load_pt_influences(pt_path) if best_layer is not None else None
    if pt_influences is None:
        print(f"  [warn] .pt not found or failed to load — unthresholded metrics skipped")

    # Re-compute metrics for first graph with pt_influences attached
    if best_layer_metrics and pt_influences is not None:
        # Reload and recompute first graph with pt data
        single = graph_dir / f"{concept}_probe_L{best_layer}_{pos_label}.json"
        if single.exists():
            g = load_graph_json(single)
            if g:
                best_layer_metrics[0] = compute_metrics(g, pt_influences)

    if not best_layer_metrics:
        print(f"  [warn] no graphs found at best layer={best_layer}")

    # Aggregate across prompts (mean ± std)
    def agg(key):
        vals = [m[key] for m in best_layer_metrics if not math.isnan(m.get(key, float("nan")))]
        return mean_std(vals)

    aggregated = {}
    for key in ["n_nodes", "gini", "ecs_90", "ecs_75", "indegree_gini",
                "edge_weight_gini", "gini_unthresh", "ecs_90_unthresh",
                "n_nodes_unthresh", "replacement_score", "completeness_score"]:
        mu, sd = agg(key)
        aggregated[key] = {"mean": mu, "std": sd, "n": len(best_layer_metrics)}

    # Layer-wise Gini sweep
    print(f"  running layer-wise sweep...")
    sweep = layer_sweep(graph_dir, concept, pos_label)
    sweep_out = {
        str(l): {
            "gini":              m["gini"],
            "ecs_90":            m["ecs_90"],
            "n_nodes":           m["n_nodes"],
            "indegree_gini":     m.get("indegree_gini",     float("nan")),
            "replacement_score": m.get("replacement_score", float("nan")),
            "completeness_score":m.get("completeness_score",float("nan")),
        }
        for l, m in sorted(sweep.items())
    }

    # Cross-layer Jaccard
    print(f"  computing cross-layer Jaccard (k=50)...")
    jac = cross_layer_jaccard(sweep, graph_dir, concept, pos_label, k=50)

    return {
        "concept":     concept,
        "best_layer":  best_layer,
        "n_prompts":   len(best_layer_metrics),
        "metrics":     aggregated,
        "layer_sweep": sweep_out,
        "jaccard_k50": {str(l): v for l, v in sorted(jac.items())},
    }


def print_summary(results: dict):
    concepts = list(results.keys())
    if not concepts:
        return

    print("\n" + "=" * 100)
    print(f"{'Concept':<14} {'BestL':>5}  {'Gini':>6}  {'Gini-UT':>8}  {'ECS-90':>7}  "
          f"{'ECS-UT':>7}  {'EdgeG':>6}  {'InDegG':>7}  {'Nodes':>6}  {'RS':>6}")
    print("-" * 100)
    for c, r in results.items():
        if not r:
            continue
        m   = r["metrics"]
        g   = m["gini"]["mean"]
        gut = m.get("gini_unthresh",   {}).get("mean", float("nan"))
        e90 = m["ecs_90"]["mean"]
        eut = m.get("ecs_90_unthresh", {}).get("mean", float("nan"))
        ewg = m.get("edge_weight_gini",{}).get("mean", float("nan"))
        idg = m["indegree_gini"]["mean"]
        nn  = m["n_nodes"]["mean"]
        rs  = m["replacement_score"]["mean"]
        bl  = r["best_layer"]
        np_ = r["n_prompts"]
        gut_s = f"{gut:>8.3f}" if gut == gut else f"{'n/a':>8}"
        eut_s = f"{eut:>7.0f}" if eut == eut else f"{'n/a':>7}"
        ewg_s = f"{ewg:>6.3f}" if ewg == ewg else f"{'n/a':>6}"
        print(f"{c:<14} {bl:>5}  {g:>6.3f}  {gut_s}  {e90:>7.0f}  "
              f"{eut_s}  {ewg_s}  {idg:>7.3f}  {nn:>6.0f}  {rs:>6.3f}"
              + (f"  (n={np_})" if np_ > 1 else ""))
    print("=" * 100)

    # Layer-wise Gini at a glance
    print("\nLayer-wise mean Gini (sampled at layers 0, 5, 10, 15, 20, 25):")
    sample_layers = [0, 5, 10, 15, 20, 25]
    header = f"{'':14}" + "".join(f"  L{l:<3}" for l in sample_layers)
    print(header)
    for c, r in results.items():
        if not r:
            continue
        sweep = r.get("layer_sweep", {})
        row = f"{c:<14}"
        for l in sample_layers:
            v = sweep.get(str(l), {}).get("gini", float("nan"))
            row += f"  {v:>4.2f}" if v == v else "   n/a"
        print(row)

    # Cross-layer Jaccard summary (mean across all adjacent pairs)
    print("\nMean cross-layer Jaccard (top-50 feature overlap between adjacent layers):")
    for c, r in results.items():
        if not r:
            continue
        jac_vals = list(r.get("jaccard_k50", {}).values())
        if jac_vals:
            mu = sum(jac_vals) / len(jac_vals)
            print(f"  {c:<14} {mu:.3f}")


def main():
    parser = argparse.ArgumentParser(
        description="Experiment 1: Topology Contrast",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--root_dir",  default=".",
                        help="Repo root containing vis_graph_* directories")
    parser.add_argument("--concepts",  nargs="+",
                        default=list(CONCEPT_CONFIGS.keys()),
                        choices=list(CONCEPT_CONFIGS.keys()),
                        help="Which concepts to analyze")
    parser.add_argument("--out_dir",   default="experiments/topology_results")
    args = parser.parse_args()

    root    = Path(args.root_dir).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for concept in args.concepts:
        cfg = CONCEPT_CONFIGS[concept]
        print(f"\n[topology] === {concept} ===")
        all_results[concept] = analyze_concept(root, concept, cfg)

    print_summary(all_results)

    out_path = out_dir / "topology_contrast.json"
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\n[topology] Full results → {out_path}")


if __name__ == "__main__":
    main()
