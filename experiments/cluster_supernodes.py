"""
Post-process a saved attribution graph JSON: fetch Neuronpedia pos_str tokens
(the tokens each CLT feature most strongly writes toward) for each feature node,
cluster features by TF-IDF of those tokens, and write the cluster assignments as
supernodes back into the graph JSON so they appear automatically in the viewer.

The script is idempotent: any existing supernodes in the graph JSON are replaced.
Neuronpedia responses are cached to disk so reruns cost zero API calls.

Usage:
    python experiments/cluster_supernodes.py \\
        --graph_json vis_graph/graph_files/truthfulness_probe_L16.json \\
        --neuronpedia_model gemma-2-2b \\
        --neuronpedia_set gemmascope-transcoder-16k \\
        [--cache_dir .neuronpedia_cache] \\
        [--distance_threshold 0.6] \\
        [--top_k_tokens 20] \\
        [--delay 0.5] \\
        [--out_json path/to/output.json]   # defaults to overwriting input

    # Process every graph JSON in a directory:
    for f in vis_graph/graph_files/*.json; do
        python experiments/cluster_supernodes.py \\
            --graph_json "$f" \\
            --neuronpedia_model gemma-2-2b
    done
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import requests
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer


NEURONPEDIA_API = "https://www.neuronpedia.org/api/feature"


# ---------------------------------------------------------------------------
# Neuronpedia fetch with disk cache + rate limiting
# ---------------------------------------------------------------------------

def fetch_feature(
    model: str,
    layer: int,
    feature_set: str,
    feat_idx: int,
    cache_dir: Path,
    delay: float,
) -> dict | None:
    """Return Neuronpedia feature data, hitting the cache first."""
    cache_path = cache_dir / f"{model}__{layer}__{feature_set}__{feat_idx}.json"

    if cache_path.exists():
        return json.loads(cache_path.read_text())

    url = f"{NEURONPEDIA_API}/{model}/{layer}-{feature_set}/{feat_idx}"

    for attempt in range(5):
        try:
            resp = requests.get(url, timeout=15)
        except requests.RequestException as exc:
            print(f"    network error: {exc}")
            return None

        if resp.status_code == 200:
            data = resp.json()
            cache_path.write_text(json.dumps(data))
            time.sleep(delay)
            return data

        if resp.status_code == 404:
            # Feature genuinely absent from Neuronpedia — cache a sentinel.
            cache_path.write_text(json.dumps(None))
            return None

        if resp.status_code == 429:
            wait = delay * (2 ** attempt)
            print(f"    rate-limited; waiting {wait:.1f}s (attempt {attempt + 1}/5)")
            time.sleep(wait)
            continue

        print(f"    HTTP {resp.status_code} — aborting")
        return None

    print(f"    gave up after 5 attempts")
    return None


def pos_tokens(feature_data: dict, top_k: int) -> list[str]:
    """Extract and clean the top-k positively-associated tokens."""
    tokens = []
    for raw in feature_data.get("pos_str", [])[:top_k]:
        cleaned = raw.lstrip("▁").strip().lower()
        if cleaned:
            tokens.append(cleaned)
    return tokens


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def cluster_by_token_bags(
    token_bags: dict[str, list[str]],
    distance_threshold: float,
) -> dict[str, int]:
    """
    Cluster node_ids by TF-IDF of their token bags.

    Returns a mapping node_id -> cluster_label (int).
    Nodes with empty token bags are assigned label -1.
    """
    node_ids = list(token_bags.keys())
    docs = [" ".join(token_bags[nid]) for nid in node_ids]

    valid_idx = [i for i, d in enumerate(docs) if d.strip()]
    if len(valid_idx) < 2:
        return {nid: (0 if docs[i].strip() else -1)
                for i, nid in enumerate(node_ids)}

    valid_ids = [node_ids[i] for i in valid_idx]
    valid_docs = [docs[i] for i in valid_idx]

    X = TfidfVectorizer(min_df=1).fit_transform(valid_docs).toarray().astype(float)
    norms = np.linalg.norm(X, axis=1)
    nonzero = norms > 0
    valid_ids = [nid for nid, nz in zip(valid_ids, nonzero) if nz]
    X = X[nonzero]
    X = X / norms[nonzero, np.newaxis]

    if len(valid_ids) < 2:
        return {nid: 0 for nid in valid_ids} | {
            nid: -1 for nid in node_ids if nid not in valid_ids
        }

    labels = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="cosine",
        linkage="average",
    ).fit_predict(X)

    result: dict[str, int] = {}
    for nid, label in zip(valid_ids, labels.tolist()):
        result[nid] = int(label)
    for nid in node_ids:
        if nid not in result:
            result[nid] = -1
    return result


def cluster_label(node_ids: list[str], token_bags: dict[str, list[str]]) -> str:
    """Derive a human-readable label from the most common tokens in a cluster."""
    all_tokens: list[str] = []
    for nid in node_ids:
        all_tokens.extend(token_bags.get(nid, []))
    if not all_tokens:
        return "misc"
    top3 = [tok for tok, _ in Counter(all_tokens).most_common(3)]
    return " / ".join(top3)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cluster graph features via Neuronpedia tokens and write supernodes",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--graph_json", required=True,
                        help="Graph JSON produced by create_graph_files")
    parser.add_argument("--neuronpedia_model", required=True,
                        help="Neuronpedia model slug, e.g. 'gemma-2-2b'")
    parser.add_argument("--neuronpedia_set", default="gemmascope-transcoder-16k",
                        help="Neuronpedia transcoder set name")
    parser.add_argument("--cache_dir", default=".neuronpedia_cache",
                        help="Directory for cached Neuronpedia API responses")
    parser.add_argument("--distance_threshold", type=float, default=0.6,
                        help="Cosine distance threshold for agglomerative clustering")
    parser.add_argument("--top_k_tokens", type=int, default=20,
                        help="How many pos_str tokens to use per feature")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Seconds between uncached Neuronpedia requests")
    parser.add_argument("--out_json", default=None,
                        help="Output path (default: overwrite input file)")
    args = parser.parse_args()

    graph_path = Path(args.graph_json)
    out_path = Path(args.out_json) if args.out_json else graph_path
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load graph JSON
    # ------------------------------------------------------------------
    print(f"\n[cluster] Loading {graph_path.name}")
    graph_data = json.loads(graph_path.read_text())

    feature_nodes = [
        n for n in graph_data["nodes"]
        if n["feature_type"] == "cross layer transcoder"
    ]
    print(f"[cluster] {len(feature_nodes)} CLT feature nodes")

    # node_id format: "layer_featidx_pos" — parse layer and feat_idx from it.
    # Multiple nodes can share the same (layer, feat_idx) at different positions;
    # fetch once and share the token bag.
    unique: dict[tuple[int, int], list[str]] = defaultdict(list)
    for n in feature_nodes:
        parts = n["node_id"].split("_")      # ["layer", "featidx", "pos"]
        layer, feat_idx = int(parts[0]), int(parts[1])
        unique[(layer, feat_idx)].append(n["node_id"])

    # ------------------------------------------------------------------
    # 2. Fetch Neuronpedia pos_str tokens
    # ------------------------------------------------------------------
    print(f"[cluster] Fetching {len(unique)} unique features from Neuronpedia "
          f"(cached responses skipped)...\n")

    token_bags: dict[str, list[str]] = {}

    for i, ((layer, feat_idx), node_ids) in enumerate(sorted(unique.items())):
        print(f"  [{i + 1:>3}/{len(unique)}]  L{layer} F{feat_idx:<6}", end="  ")
        data = fetch_feature(
            args.neuronpedia_model, layer, args.neuronpedia_set,
            feat_idx, cache_dir, delay=args.delay,
        )
        if data:
            tokens = pos_tokens(data, args.top_k_tokens)
            print(f"→  {tokens[:6]}")
        else:
            tokens = []
            print("→  (not in Neuronpedia)")

        for nid in node_ids:
            token_bags[nid] = tokens

    # ------------------------------------------------------------------
    # 3. Cluster
    # ------------------------------------------------------------------
    print(f"\n[cluster] Clustering (cosine distance threshold = "
          f"{args.distance_threshold})...")

    labels = cluster_by_token_bags(token_bags, args.distance_threshold)

    by_cluster: dict[int, list[str]] = defaultdict(list)
    for nid, label in labels.items():
        by_cluster[label].append(nid)

    # ------------------------------------------------------------------
    # 4. Build supernodes list and print summary
    # ------------------------------------------------------------------
    print(f"\n[cluster] {len(by_cluster)} clusters:\n")
    supernodes: list[list[str]] = []

    for label in sorted(by_cluster):
        nids = by_cluster[label]
        name = cluster_label(nids, token_bags) if label != -1 else "misc"
        print(f"  [{label:>3}]  '{name}'  ({len(nids)} nodes)")
        for nid in nids:
            print(f"           {nid}  {token_bags[nid][:4]}")
        supernodes.append([name] + nids)

    # ------------------------------------------------------------------
    # 5. Write supernodes back into the graph JSON
    # ------------------------------------------------------------------
    graph_data["qParams"]["supernodes"] = supernodes
    out_path.write_text(json.dumps(graph_data, indent=2))
    print(f"\n[cluster] Supernodes written → {out_path}")


if __name__ == "__main__":
    main()
