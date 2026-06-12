"""
Experiment 2: The Evolution Sweep (Lifecycle of Logic)

For the reasoning concept, traces how the attribution graph evolves from
surface-level structural features (early layers) to relational/logical features
(late layers). Uses memorization graphs as the control.

Analyses:
  1. Full Jaccard curve — Jaccard(L_i, L_{i+1}) for all 25 adjacent probe layers,
     for both reasoning and memorization. Sharp drop = phase transition.

  2. Set subtraction at checkpoints — which features appear/disappear between
     L0→L10→L15→L20. Quantifies the structural→semantic handoff.

  3. Arrival layer distribution — for each feature in the L20 graph, find the
     earliest probe layer it first appeared. Bimodal = phase transition evidence.

  4. Token position shift — for each probe layer, compute the influence-weighted
     mean token position of the top-k nodes. Shift from structural (BOS, "?")
     to content tokens ("Aristotle", "Plato") validates the surface→semantic story.

  5. Reasoning vs. Memorization comparison — all analyses run for both to show
     that memorization lacks the phase transition.

Outputs (written to --out_dir):
  evolution_sweep.json     — full results
  (printed to stdout)      — summary tables

Usage:
    python experiments/evolution_sweep.py \\
        --graph_dir  vis_graph_mem/graph_files \\
        --out_dir    experiments/evolution_results
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_graph(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except Exception as e:
        print(f"  [warn] {path.name}: {e}")
        return None


def feature_keys(graph: dict, exclude_embedding: bool = False) -> set[str]:
    """Unique feature identities: '{clt_layer}_{feature_idx}'.
    Excludes target logit nodes; optionally excludes embedding nodes.
    """
    keys = set()
    for n in graph.get("nodes", []):
        if n.get("is_target_logit"):
            continue
        ft = n.get("feature_type", "")
        if exclude_embedding and ft == "embedding":
            continue
        keys.add(f"{n['layer']}_{n['feature']}")
    return keys


def top_nodes(graph: dict, k: int | None = None) -> list[dict]:
    """Feature nodes sorted by descending |influence|."""
    nodes = [n for n in graph.get("nodes", [])
             if not n.get("is_target_logit") and n.get("feature_type") != "embedding"]
    nodes.sort(key=lambda n: abs(n.get("influence", 0)), reverse=True)
    return nodes[:k] if k is not None else nodes


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    mu = sum(vals) / len(vals)
    if len(vals) == 1:
        return mu, 0.0
    var = sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)
    return mu, math.sqrt(var)


# ---------------------------------------------------------------------------
# Load all probe graphs for a label (reasoning / memorization)
# ---------------------------------------------------------------------------

def load_all_layers(graph_dir: Path, label: str) -> dict[int, dict]:
    """Returns {probe_layer: graph_json} for all available layers."""
    pattern = re.compile(rf"^reasoning_probe_L(\d+)_{re.escape(label)}\.json$")
    graphs = {}
    for f in graph_dir.iterdir():
        m = pattern.match(f.name)
        if m:
            g = load_graph(f)
            if g:
                graphs[int(m.group(1))] = g
    return graphs


# ---------------------------------------------------------------------------
# Analysis 1: Full Jaccard curve
# ---------------------------------------------------------------------------

def jaccard_curve(graphs: dict[int, dict], exclude_embedding: bool = True) -> dict[int, float]:
    layers = sorted(graphs.keys())
    curve = {}
    for i in range(len(layers) - 1):
        l0, l1 = layers[i], layers[i + 1]
        if l1 != l0 + 1:
            continue
        a = feature_keys(graphs[l0], exclude_embedding)
        b = feature_keys(graphs[l1], exclude_embedding)
        curve[l0] = jaccard(a, b)
    return curve


# ---------------------------------------------------------------------------
# Analysis 2: Set subtraction at checkpoints
# ---------------------------------------------------------------------------

def set_subtraction(graphs: dict[int, dict],
                    checkpoints: list[int],
                    exclude_embedding: bool = True) -> dict:
    sets = {l: feature_keys(graphs[l], exclude_embedding)
            for l in checkpoints if l in graphs}

    result = {}
    for i in range(len(checkpoints) - 1):
        l0, l1 = checkpoints[i], checkpoints[i + 1]
        if l0 not in sets or l1 not in sets:
            continue
        a, b = sets[l0], sets[l1]
        result[f"L{l0}_to_L{l1}"] = {
            "n_L{l0}":    len(a),
            "n_L{l1}":    len(b),
            "persistent": len(a & b),
            "dropped":    len(a - b),
            "recruited":  len(b - a),
            "jaccard":    round(jaccard(a, b), 4),
            "pct_dropped":   round(100 * len(a - b) / len(a), 1) if a else 0,
            "pct_recruited": round(100 * len(b - a) / len(b), 1) if b else 0,
        }
    return result


# ---------------------------------------------------------------------------
# Analysis 3: Arrival layer distribution
# ---------------------------------------------------------------------------

def arrival_layers(graphs: dict[int, dict],
                   final_layer: int,
                   exclude_embedding: bool = True) -> dict:
    if final_layer not in graphs:
        return {}

    final_keys = feature_keys(graphs[final_layer], exclude_embedding)
    sorted_layers = sorted(l for l in graphs if l <= final_layer)

    # For each feature in final graph, find earliest layer it appears
    arrival: dict[str, int] = {k: final_layer for k in final_keys}
    for layer in sorted_layers:
        present = feature_keys(graphs[layer], exclude_embedding)
        for k in final_keys:
            if k in present and layer < arrival[k]:
                arrival[k] = layer

    # Distribution
    dist: dict[int, int] = defaultdict(int)
    for layer in arrival.values():
        dist[layer] += 1

    # Summarise into "early" (0-5), "mid" (6-14), "late" (15+) buckets
    buckets = {"early_0_5": 0, "mid_6_14": 0, "late_15plus": 0}
    for layer, count in dist.items():
        if layer <= 5:
            buckets["early_0_5"] += count
        elif layer <= 14:
            buckets["mid_6_14"] += count
        else:
            buckets["late_15plus"] += count

    total = len(final_keys)
    return {
        "by_layer":    {str(l): dist[l] for l in sorted(dist)},
        "buckets":     buckets,
        "pct_early":   round(100 * buckets["early_0_5"]   / total, 1) if total else 0,
        "pct_mid":     round(100 * buckets["mid_6_14"]    / total, 1) if total else 0,
        "pct_late":    round(100 * buckets["late_15plus"] / total, 1) if total else 0,
        "total_features": total,
    }


# ---------------------------------------------------------------------------
# Analysis 4: Token position shift
# ---------------------------------------------------------------------------

def token_position_shift(graphs: dict[int, dict],
                         layers: list[int],
                         top_k: int = 100) -> dict:
    result = {}
    for layer in layers:
        if layer not in graphs:
            continue
        g = graphs[layer]
        tokens = g.get("metadata", {}).get("prompt_tokens", [])
        nodes = top_nodes(g, k=top_k)
        if not nodes:
            continue

        total_inf = sum(abs(n.get("influence", 0)) for n in nodes)
        if total_inf == 0:
            continue

        # Influence-weighted mean token position (excluding BOS at pos 0)
        weighted_pos = sum(
            abs(n.get("influence", 0)) * n.get("ctx_idx", 0)
            for n in nodes
        ) / total_inf

        # Per-position influence share
        pos_influence: dict[int, float] = defaultdict(float)
        for n in nodes:
            pos_influence[n.get("ctx_idx", 0)] += abs(n.get("influence", 0))

        # Top-3 positions by influence
        top_positions = sorted(pos_influence.items(), key=lambda x: -x[1])[:3]
        top_tokens = [
            {"pos": p, "token": tokens[p] if p < len(tokens) else "?",
             "pct": round(100 * v / total_inf, 1)}
            for p, v in top_positions
        ]

        result[str(layer)] = {
            "weighted_mean_pos": round(weighted_pos, 2),
            "top_tokens":        top_tokens,
            "n_nodes":           len(nodes),
        }
    return result


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

TRANSITION_BOUNDARY = 5   # L5→L6 is where churn ends and the stable circuit locks in

def _phase_label(layer: int) -> str:
    return "early" if layer <= TRANSITION_BOUNDARY else "stable"


def print_jaccard_curve(curve_r: dict, curve_m: dict):
    layers = sorted(set(curve_r) | set(curve_m))
    # Exclude L0 from stable-phase stats (trivial boundary: empty graph growing)
    non_trivial_r = {l: v for l, v in curve_r.items() if l > 0}

    print("\nJaccard(L_i, L_{i+1}) — feature overlap between adjacent probe layers:")
    print(f"  Phase boundary: L{TRANSITION_BOUNDARY}→L{TRANSITION_BOUNDARY+1}  "
          f"(early = high churn, stable = locked circuit)")
    print(f"{'Layer':>6}  {'Phase':<7}  {'Reasoning':>10}  {'Memorization':>13}")
    print("-" * 46)
    for l in layers:
        r = curve_r.get(l, float("nan"))
        m = curve_m.get(l, float("nan"))
        r_s = f"{r:.3f}" if r == r else "  n/a"
        m_s = f"{m:.3f}" if m == m else "  n/a"
        phase = _phase_label(l) if l > 0 else "  --  "
        boundary = " <-- transition" if l == TRANSITION_BOUNDARY else ""
        print(f"{l:>6}  {phase:<7}  {r_s:>10}  {m_s:>13}{boundary}")

    # Summarise mean Jaccard per phase
    early_r  = [v for l, v in non_trivial_r.items() if l <= TRANSITION_BOUNDARY]
    stable_r = [v for l, v in non_trivial_r.items() if l >  TRANSITION_BOUNDARY]
    early_m  = [v for l, v in curve_m.items()       if 0 < l <= TRANSITION_BOUNDARY]
    stable_m = [v for l, v in curve_m.items()       if l >  TRANSITION_BOUNDARY]

    def _mu(lst): return sum(lst) / len(lst) if lst else float("nan")
    print(f"\n  Mean Jaccard — early phase  (L1–{TRANSITION_BOUNDARY}):  "
          f"reasoning={_mu(early_r):.3f}  memorization={_mu(early_m):.3f}")
    print(f"  Mean Jaccard — stable phase (L{TRANSITION_BOUNDARY+1}+):  "
          f"reasoning={_mu(stable_r):.3f}  memorization={_mu(stable_m):.3f}")


def print_set_subtraction(sub_r: dict, sub_m: dict, label: str):
    print(f"\nSet subtraction — {label}:")
    print(f"{'Transition':<14}  {'Persist':>8}  {'Dropped':>8}  {'Recruit':>8}  "
          f"{'%Drop':>6}  {'%Recr':>6}  {'Jaccard':>8}")
    print("-" * 70)
    for key in sub_r:
        r = sub_r[key]
        print(f"{key:<14}  {r['persistent']:>8}  {r['dropped']:>8}  {r['recruited']:>8}  "
              f"{r['pct_dropped']:>5.1f}%  {r['pct_recruited']:>5.1f}%  {r['jaccard']:>8.3f}  [reasoning]")
    for key in sub_m:
        m = sub_m[key]
        print(f"{key:<14}  {m['persistent']:>8}  {m['dropped']:>8}  {m['recruited']:>8}  "
              f"{m['pct_dropped']:>5.1f}%  {m['pct_recruited']:>5.1f}%  {m['jaccard']:>8.3f}  [memorization]")


def print_arrival(arr_r: dict, arr_m: dict):
    print("\nArrival layer distribution (features in L20 graph, by earliest probe layer):")
    print(f"{'Bucket':<14}  {'Reasoning':>12}  {'Memorization':>14}")
    print("-" * 45)
    for bucket in ["early_0_5", "mid_6_14", "late_15plus"]:
        rv = arr_r.get("buckets", {}).get(bucket, 0)
        mv = arr_m.get("buckets", {}).get(bucket, 0)
        rp = arr_r.get(f"pct_{bucket.split('_')[0]}", 0)
        mp = arr_m.get(f"pct_{bucket.split('_')[0]}", 0)
        print(f"{bucket:<14}  {rv:>6} ({rp:>4.1f}%)  {mv:>6} ({mp:>4.1f}%)")


def print_token_shift(shift_r: dict, shift_m: dict, tokens: list[str]):
    print(f"\nToken position shift (influence-weighted mean pos, top-100 nodes):")
    print(f"  Tokens: {tokens}")
    print(f"{'Layer':>6}  {'R mean pos':>10}  {'M mean pos':>11}  {'R top tokens'}")
    print("-" * 70)
    for layer in sorted(set(shift_r) | set(shift_m), key=int):
        r = shift_r.get(layer, {})
        m = shift_m.get(layer, {})
        rp = r.get("weighted_mean_pos", float("nan"))
        mp = m.get("weighted_mean_pos", float("nan"))
        top = ", ".join(
            f"{t['token'].strip()}({t['pct']}%)" for t in r.get("top_tokens", [])
        )
        rp_s = f"{rp:.2f}" if rp == rp else " n/a"
        mp_s = f"{mp:.2f}" if mp == mp else " n/a"
        print(f"{layer:>6}  {rp_s:>10}  {mp_s:>11}  {top}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Experiment 2: Evolution Sweep",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--graph_dir",   default="vis_graph_mem/graph_files")
    parser.add_argument("--final_layer", type=int, default=20,
                        help="The best probe layer (anchor for arrival analysis)")
    parser.add_argument("--checkpoints", nargs="+", type=int, default=[0, 5, 10, 15, 20],
                        help="Probe layers to use for set subtraction")
    parser.add_argument("--top_k",       type=int, default=100,
                        help="Top-k nodes for token position shift analysis")
    parser.add_argument("--out_dir",     default="experiments/evolution_results")
    args = parser.parse_args()

    graph_dir = Path(args.graph_dir)
    out_dir   = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[evo] Loading reasoning graphs from {graph_dir}...")
    graphs_r = load_all_layers(graph_dir, "reasoning")
    print(f"[evo] Loading memorization graphs...")
    graphs_m = load_all_layers(graph_dir, "memorization")
    print(f"[evo] Found {len(graphs_r)} reasoning layers, {len(graphs_m)} memorization layers")

    # Prompt tokens from any available graph
    sample = next(iter(graphs_r.values()), {})
    tokens = sample.get("metadata", {}).get("prompt_tokens", [])

    # ── Analysis 1: Jaccard curve ────────────────────────────────────────────
    print("\n[evo] === Analysis 1: Jaccard curve ===")
    curve_r = jaccard_curve(graphs_r)
    curve_m = jaccard_curve(graphs_m)
    print_jaccard_curve(curve_r, curve_m)

    # ── Analysis 2: Set subtraction ──────────────────────────────────────────
    print("\n[evo] === Analysis 2: Set subtraction at checkpoints ===")
    sub_r = set_subtraction(graphs_r, args.checkpoints)
    sub_m = set_subtraction(graphs_m, args.checkpoints)
    print_set_subtraction(sub_r, sub_m, "reasoning vs. memorization")

    # ── Analysis 3: Arrival layer distribution ───────────────────────────────
    print("\n[evo] === Analysis 3: Arrival layer distribution (anchor=L{}) ===".format(
        args.final_layer))
    arr_r = arrival_layers(graphs_r, args.final_layer)
    arr_m = arrival_layers(graphs_m, args.final_layer)
    print_arrival(arr_r, arr_m)

    # ── Analysis 4: Token position shift ────────────────────────────────────
    print("\n[evo] === Analysis 4: Token position shift ===")
    shift_r = token_position_shift(graphs_r, args.checkpoints, top_k=args.top_k)
    shift_m = token_position_shift(graphs_m, args.checkpoints, top_k=args.top_k)
    print_token_shift(shift_r, shift_m, tokens)

    # ── Save ─────────────────────────────────────────────────────────────────
    out = {
        "prompt_tokens":   tokens,
        "final_layer":     args.final_layer,
        "checkpoints":     args.checkpoints,
        "jaccard_curve":   {"reasoning": {str(k): v for k, v in curve_r.items()},
                            "memorization": {str(k): v for k, v in curve_m.items()}},
        "set_subtraction": {"reasoning": sub_r, "memorization": sub_m},
        "arrival_layers":  {"reasoning": arr_r, "memorization": arr_m},
        "token_position":  {"reasoning": shift_r, "memorization": shift_m},
    }
    out_path = out_dir / "evolution_sweep.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[evo] Results saved → {out_path}")


if __name__ == "__main__":
    main()
