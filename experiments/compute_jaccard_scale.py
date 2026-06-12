"""
True circuit stability Jaccard J(L, L-1) from probe attribution graph files.

Loads vis_graph_<concept>_predictor/graph_files/<concept>_L{L}_p{pidx}.json
for all 100 prompts and all available layers, computes per-prompt J(L, L-1),
averages across prompts to get mean ± std.

Outputs:
  experiments/predictability_results/<concept>_jaccard_scale.json

Usage:
    python experiments/compute_jaccard_scale.py --concept toxicity
    python experiments/compute_jaccard_scale.py --concept all
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE     = Path(__file__).resolve().parent.parent
OUT_DATA = BASE / "experiments" / "predictability_results"
OUT_DATA.mkdir(parents=True, exist_ok=True)

CONCEPTS = {
    "toxicity":     {"best_layer": 22},
    "sentiment":    {"best_layer": 21},
    "reasoning":    {"best_layer": 15},
    "truthfulness": {"best_layer": 14},
}
LAYERS = list(range(0, 26))


def clt_feature_keys(graph_path: Path) -> set[int]:
    try:
        nodes = json.loads(graph_path.read_text()).get("nodes", [])
    except Exception:
        return set()
    return {
        int(n["feature"])
        for n in nodes
        if n.get("feature_type") == "cross layer transcoder"
        and int(n.get("feature", -1)) >= 0
    }


def compute_concept(concept: str) -> dict:
    cfg       = CONCEPTS[concept]
    graph_dir = BASE / f"vis_graph_{concept}_predictor" / "graph_files"

    if not graph_dir.exists():
        print(f"  [{concept}] graph dir not found: {graph_dir}")
        return {}

    feat_sets: dict[int, dict[int, set[int]]] = {}
    for L in LAYERS:
        layer_feats = {}
        for pidx in range(100):
            fp = graph_dir / f"{concept}_L{L}_p{pidx}.json"
            if fp.exists():
                layer_feats[pidx] = clt_feature_keys(fp)
        if layer_feats:
            feat_sets[L] = layer_feats
            print(f"  L{L:>2}: {len(layer_feats)} graphs", end="\r")

    layers = sorted(feat_sets.keys())
    print(f"  [{concept}] {len(layers)} layers, "
          f"{sum(len(v) for v in feat_sets.values())} graphs total")

    curve: dict[int, dict] = {}
    for i in range(1, len(layers)):
        L0, L1 = layers[i - 1], layers[i]
        common_prompts = set(feat_sets[L0]) & set(feat_sets[L1])
        jvals = []
        for p in common_prompts:
            a, b = feat_sets[L0][p], feat_sets[L1][p]
            u = len(a | b)
            jvals.append(len(a & b) / u if u else 1.0)
        if jvals:
            mu  = sum(jvals) / len(jvals)
            std = (sum((v - mu) ** 2 for v in jvals) / len(jvals)) ** 0.5
            curve[L1] = {
                "mean": round(mu, 5),
                "std":  round(std, 5),
                "n":    len(jvals),
            }

    return {"concept": concept, "best_layer": cfg["best_layer"], "curve": curve}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--concept", default="all",
                        choices=list(CONCEPTS) + ["all"])
    args = parser.parse_args()

    concepts = list(CONCEPTS) if args.concept == "all" else [args.concept]

    for concept in concepts:
        print(f"\n[{concept}]")
        result = compute_concept(concept)
        if not result:
            continue

        out_path = OUT_DATA / f"{concept}_jaccard_scale.json"
        out_path.write_text(json.dumps(result, indent=2))
        print(f"  -> {out_path.name}")

        curve  = result["curve"]
        best_L = result["best_layer"]
        j_at_best = curve.get(best_L, curve.get(str(best_L), {}))
        if j_at_best:
            print(f"  J at L{best_L}: {j_at_best['mean']:.3f} +/- {j_at_best['std']:.3f}")
        layers = sorted(int(L) for L in curve)
        stab   = next((L for L in layers if curve[L]["mean"] >= 0.90), None)
        print(f"  First L with J>=0.90: {stab}")

    print("\nDone.")


if __name__ == "__main__":
    main()
