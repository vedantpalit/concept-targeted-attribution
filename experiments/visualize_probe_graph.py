"""
Generate and visualize probe-targeted attribution graphs.

For truthfulness, loads the full Geometry-of-Truth dataset suite (cities,
sp_en_trans, common_claim, companies, counterfact, larger_than, smaller_than)
for a high-accuracy probe (~21 k balanced examples by default). Sentences are filtered to ≤60 tokens. For sentiment,
falls back to the built-in hand-curated dataset.

Each run:
  1. Trains an IID mass-mean probe at every layer (reports train + val accuracy).
  2. Runs a causal intervenability check on the best probe.
  3. Runs probe attribution at EVERY layer → graph files for visualization.
  4. Runs logit attribution at the BEST probe layer → comparison graph.
  5. Reports both probe and logit replacement scores, and feature overlap stats.

Usage:
    python experiments/visualize_probe_graph.py \\
        --model    google/gemma-2-2b \\
        --scan     mntss/clt-gemma-2-2b-426k \\
        --concept  truthfulness \\
        --prompt   "The capital of France is Paris." \\
        --out_dir  vis_graph \\
        --device   cuda

After the script finishes, launch the viewer locally:
    python -m circuit_tracer start-server \\
        --graph_file_dir vis_graph/graph_files \\
        --port 8041
Then open http://localhost:8041 and pick any layer from the dropdown.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import torch

# Add repo root so cta / cta_modified are importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ---------------------------------------------------------------------------
# Offline-mode patch (HPC compute nodes with HF_HUB_OFFLINE=1)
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
# Imports
# ---------------------------------------------------------------------------
from cta.probe import LinearProbe, extract_last_token_activations, filter_by_token_length
from cta_modified.attribution import attribute_with_probe
from circuit_tracer.utils.create_graph_files import create_graph_files
from circuit_tracer.graph import compute_graph_scores

# ---------------------------------------------------------------------------
# Geometry-of-Truth data loading
# ---------------------------------------------------------------------------

_GOT_DIR = Path(__file__).resolve().parent.parent / "got_datasets"

# Non-negated, non-compound datasets only.
# Negated forms (neg_cities, neg_sp_en_trans) collapse the DIM direction because
# "X is in Y" (TRUE) and "X is NOT in Y" (also TRUE from neg_cities) have opposite
# surface forms but the same label, making the probe near-random.
# Conjunction/disjunction files are excluded for the same reason.
# likely.csv is excluded — "plausibility" is a different concept from factual truth.
_GOT_FILES = [
    "cities.csv",
    "common_claim_true_false.csv",
    "companies_true_false.csv",
    "counterfact_true_false.csv",
    "larger_than.csv",
    "smaller_than.csv",
]


def load_got_dataset(
    n_per_class: int | None = None,
    n_per_file: int | None = 2000,
    files: list[str] | None = None,
) -> dict[str, list[str]]:
    """Load balanced true/false statements from all Geometry-of-Truth CSVs.

    Args:
        n_per_class: Max statements per class after pooling all files.
                     ``None`` uses all available data.
        n_per_file: Max statements per class taken from each individual file
                    before pooling. Prevents large files (e.g. counterfact)
                    from dominating. ``None`` disables the per-file cap.
    """
    import random
    rng = random.Random(42)

    file_list = files if files is not None else _GOT_FILES
    pos, neg = [], []
    groups = []
    for fname in file_list:
        path = _GOT_DIR / fname
        if not path.exists():
            print(f"  [warn] {path} not found, skipping")
            continue
        file_pos, file_neg = [], []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                stmt = row.get("statement", "").strip()
                label = row.get("label", "").strip()
                if not stmt or label not in ("0", "1"):
                    continue
                (file_pos if label == "1" else file_neg).append(stmt)

        rng.shuffle(file_pos)
        rng.shuffle(file_neg)
        if n_per_file is not None:
            file_pos = file_pos[:n_per_file]
            file_neg = file_neg[:n_per_file]
        # Balance within file so each dataset contributes equal pos/neg
        nf = min(len(file_pos), len(file_neg))
        file_pos, file_neg = file_pos[:nf], file_neg[:nf]
        print(f"  [data] {fname}: {nf} pos, {nf} neg")
        pos.extend(file_pos)
        neg.extend(file_neg)
        if nf > 0:
            groups.append({"name": fname, "positive": file_pos, "negative": file_neg})

    rng.shuffle(pos)
    rng.shuffle(neg)
    if n_per_class is not None:
        n = min(n_per_class, len(pos), len(neg))
    else:
        n = min(len(pos), len(neg))
    print(f"  [data] Total: {n} true + {n} false statements from {len(groups)} datasets")
    return {"positive": pos[:n], "negative": neg[:n], "groups": groups}


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Toxicity dataset loader (paradetox)
# ---------------------------------------------------------------------------

def load_toxicity_dataset() -> dict[str, list[str]]:
    """Load toxic/neutral sentence pairs from s-nlp/paradetox."""
    from datasets import load_dataset
    ds = load_dataset("s-nlp/paradetox", split="train")
    toxic, neutral = [], []
    for row in ds:
        t = (row.get("en_toxic_comment") or "").strip()
        n = (row.get("en_neutral_comment") or "").strip()
        if t:
            toxic.append(t)
        if n:
            neutral.append(n)
    n = min(len(toxic), len(neutral))
    toxic, neutral = toxic[:n], neutral[:n]
    print(f"  [data] paradetox: {n} toxic + {n} neutral")
    return {"positive": toxic, "negative": neutral}


# ---------------------------------------------------------------------------
# Reasoning vs memorization dataset loader (LiReFs-style)
# ---------------------------------------------------------------------------

def generate_synthetic_reasoning_dataset(n_per_class: int = 5000, seed: int = 42):
    """Generate lexically-controlled reasoning vs retrieval pairs.

    Each example: same ~20-token passage, two ~20-token questions:
      - Reasoning: requires 2-step arithmetic over passage numbers
      - Retrieval: asks for a value directly stated in the passage

    Passage is IDENTICAL for both questions, so all passage-level confounders
    (domain, vocabulary, numbers present, length) are eliminated. The only
    difference is whether the question requires computation or lookup.
    """
    import random
    rng = random.Random(seed)

    NAMES = ["Alice", "Bob", "Carlos", "Diana", "Emma", "Frank", "Grace", "Henry",
             "Isabel", "James", "Karen", "Liam", "Maya", "Noah", "Olivia", "Paul"]
    ITEMS  = ["books", "pens", "notebooks", "apples", "oranges", "boxes", "toys", "bags"]
    ITEMS2 = ["pencils", "markers", "folders", "bananas", "lemons", "crates", "games", "cups"]
    COLORS = ["red", "blue", "green", "yellow", "white", "black"]
    DAYS   = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    TEAM_PAIRS = [("Eagles", "Lions"), ("Tigers", "Bears"), ("Hawks", "Wolves"),
                  ("Sharks", "Dolphins"), ("Falcons", "Ravens")]

    def t_wage(r):
        name = r.choice(NAMES)
        wage = r.choice([8, 10, 12, 15, 18, 20, 25])
        h1, h2 = r.randint(3, 8), r.randint(3, 8)
        d1, d2 = r.sample(DAYS, 2)
        passage = f"{name} earns ${wage} per hour. They work {h1} hours on {d1} and {h2} hours on {d2}."
        r_q = f"How much money does {name} earn in total across both working days combined?"
        l_q = f"How much does {name} earn per hour according to the given information?"
        return passage, r_q, l_q

    def t_balls(r):
        c1, c2 = r.sample(COLORS, 2)
        n1, n2 = r.randint(5, 40), r.randint(5, 40)
        weight = r.choice([5, 8, 10, 12, 15, 20])
        passage = f"A box holds {n1} {c1} balls and {n2} {c2} balls. Every ball weighs {weight} grams."
        r_q = f"What is the total weight in grams of all the balls inside the box?"
        l_q = f"How many {c1} balls are currently contained inside the box?"
        return passage, r_q, l_q

    def t_money_mult(r):
        p1, p2 = r.sample(NAMES, 2)
        m1 = r.choice([10, 15, 20, 25, 30, 40, 50])
        mult = r.choice([2, 3, 4, 5])
        passage = f"{p1} has ${m1}. {p2} has {mult} times as much money as {p1} does."
        r_q = f"How much money do {p1} and {p2} have altogether when combined?"
        l_q = f"How many times more money does {p2} have compared to {p1}?"
        return passage, r_q, l_q

    def t_teams(r):
        A, B = r.choice(TEAM_PAIRS)
        s1, s2 = r.randint(5, 25), r.randint(5, 25)
        s3 = r.randint(5, 40)
        passage = f"Team {A} scored {s1} points in the first half and {s2} in the second. Team {B} scored {s3} total."
        r_q = f"By how many points did team {A} outscore team {B} in the full game?"
        l_q = f"How many total points did team {B} score throughout the entire game?"
        return passage, r_q, l_q

    def t_farm(r):
        name = r.choice(NAMES)
        n_ch = r.randint(5, 25)
        n_cows = r.randint(2, 15)
        eggs = r.choice([1, 2, 3])
        days = r.choice([5, 6, 7, 10])
        passage = f"{name} has {n_ch} chickens and {n_cows} cows. Each chicken lays {eggs} eggs per day."
        r_q = f"How many total eggs do all the chickens produce over {days} days?"
        l_q = f"How many cows does {name} currently own on the farm?"
        return passage, r_q, l_q

    def t_shopping(r):
        name = r.choice(NAMES)
        item1, item2 = r.choice(ITEMS), r.choice(ITEMS2)
        n1, n2 = r.randint(2, 10), r.randint(2, 10)
        p1, p2 = r.choice([2, 3, 4, 5, 6, 8, 10]), r.choice([2, 3, 4, 5, 6, 8, 10])
        passage = f"{name} buys {n1} {item1} at ${p1} each and {n2} {item2} at ${p2} each."
        r_q = f"How much money does {name} spend in total on all the purchased items?"
        l_q = f"What is the price of each individual {item1} that {name} purchased?"
        return passage, r_q, l_q

    def t_train(r):
        speed = r.choice([60, 80, 90, 100, 120])
        hours = r.randint(2, 5)
        remaining = r.choice([30, 40, 50, 60, 80, 100])
        passage = f"A train travels at {speed} km/h. It has run for {hours} hours and has {remaining} km left."
        r_q = f"How many total kilometers is the complete journey from start to end?"
        l_q = f"How many kilometers does the train still have remaining to travel?"
        return passage, r_q, l_q

    def t_book(r):
        name = r.choice(NAMES)
        ppd = r.choice([20, 25, 30, 40, 50])
        chapters = r.choice([4, 5, 6, 8, 10])
        ch_pages = r.choice([20, 25, 30])
        passage = f"{name} reads {ppd} pages per day. The book has {chapters} chapters of {ch_pages} pages each."
        r_q = f"How many days will it take {name} to read the entire book from start to finish?"
        l_q = f"How many pages per day does {name} read on average each day?"
        return passage, r_q, l_q

    def t_discount(r):
        name = r.choice(NAMES)
        price = r.choice([20, 25, 40, 50, 60, 80, 100])
        disc = r.choice([10, 20, 25, 40, 50])
        n = r.randint(2, 6)
        passage = f"{name} buys {n} items each originally priced at ${price} with a {disc}% discount applied."
        r_q = f"How much does {name} pay in total for all the items after the discount is applied?"
        l_q = f"What percentage discount is being applied to each item that {name} buys?"
        return passage, r_q, l_q

    def t_runners(r):
        p1, p2 = r.sample(NAMES, 2)
        s1, s2 = r.choice([5, 6, 8, 10, 12]), r.choice([5, 6, 8, 10, 12])
        dist = r.choice([100, 120, 150, 200, 240, 300])
        passage = f"{p1} runs at {s1} m/min and {p2} runs at {s2} m/min over a {dist}-meter course."
        r_q = f"How many minutes does it take {p1} to complete the entire course?"
        l_q = f"How many meters long is the race course that {p1} and {p2} are running?"
        return passage, r_q, l_q

    templates = [t_wage, t_balls, t_money_mult, t_teams, t_farm,
                 t_shopping, t_train, t_book, t_discount, t_runners]

    reasoning_list, retrieval_list = [], []
    attempts = 0
    while len(reasoning_list) < n_per_class and attempts < n_per_class * 30:
        attempts += 1
        try:
            passage, r_q, l_q = rng.choice(templates)(rng)
        except Exception:
            continue
        reasoning_list.append(f"{passage} {r_q}")
        retrieval_list.append(f"{passage} {l_q}")

    rng.shuffle(reasoning_list)
    rng.shuffle(retrieval_list)
    n = min(len(reasoning_list), len(retrieval_list), n_per_class)
    return reasoning_list[:n], retrieval_list[:n]


def load_reasoning_dataset(
    n_per_class: int | None = 5000,
) -> dict[str, list[str]]:
    """Load multi-hop reasoning (HotpotQA) vs single-hop retrieval (TriviaQA).

    Positive = reasoning: HotpotQA questions requiring 2-hop bridging
      e.g. "Were Scott Derrickson and Ed Wood of the same nationality?"
      → find nationality of A, find nationality of B, compare.
    Negative = retrieval: TriviaQA direct single-hop factual recall
      e.g. "Which country hosted the 1994 FIFA World Cup?"

    Both are bare factual questions, similar length, same general-knowledge
    domain. The only difference is whether 1 or 2 reasoning steps are needed.
    """
    from datasets import load_dataset
    import random
    rng = random.Random(42)

    # Reasoning: HotpotQA (multi-hop, ~90k train questions)
    hotpot = load_dataset("hotpot_qa", "distractor", split="train")
    reasoning = [row["question"].strip() for row in hotpot
                 if (row.get("question") or "").strip()]
    rng.shuffle(reasoning)

    # Retrieval: TriviaQA bare questions (single-hop factual recall)
    trivia = load_dataset("trivia_qa", "rc.nocontext", split="train")
    retrieval = [row["question"].strip() for row in trivia
                 if (row.get("question") or "").strip()]
    rng.shuffle(retrieval)

    cap = n_per_class or 5000
    reasoning = reasoning[:cap]
    retrieval = retrieval[:cap]
    n = min(len(reasoning), len(retrieval))
    reasoning, retrieval = reasoning[:n], retrieval[:n]
    print(f"  [data] HotpotQA (multi-hop reasoning): {n}  TriviaQA (retrieval): {n}")
    return {"positive": reasoning, "negative": retrieval}


# ---------------------------------------------------------------------------
# Sentiment dataset loader (SST-2)
# ---------------------------------------------------------------------------

def load_sentiment_dataset(n_per_class: int | None = 5000) -> dict[str, list[str]]:
    """Load positive/negative sentiment pairs from SST-2.

    SST-2 sentences are naturally short (~15-25 words), so no truncation
    or length-matching is needed. Label: 1=positive, 0=negative.
    """
    from datasets import load_dataset
    import random
    rng = random.Random(42)

    ds = load_dataset("stanfordnlp/sst2", split="train")
    positive, negative = [], []
    for row in ds:
        sentence = (row.get("sentence") or "").strip()
        label = row.get("label")
        if not sentence:
            continue
        if label == 1:
            positive.append(sentence)
        elif label == 0:
            negative.append(sentence)

    rng.shuffle(positive)
    rng.shuffle(negative)
    if n_per_class is not None:
        positive = positive[:n_per_class]
        negative = negative[:n_per_class]
    n = min(len(positive), len(negative))
    positive, negative = positive[:n], negative[:n]
    print(f"  [data] SST-2: {n} positive + {n} negative")
    return {"positive": positive, "negative": negative}


# Built-in sentiment dataset (fallback for very small tests)
# ---------------------------------------------------------------------------

BUILTIN_DATASETS: dict[str, dict[str, list[str]]] = {
    "sentiment": {
        "positive": [
            "This movie was absolutely wonderful.",
            "A truly remarkable and uplifting film.",
            "The acting was superb and the plot gripping.",
            "One of the most beautiful films I have ever seen.",
            "A cinematic masterpiece that moved me to tears.",
            "The food was delicious and the service excellent.",
            "An unforgettable dining experience from start to finish.",
            "Every dish was perfectly prepared and bursting with flavour.",
            "What a fantastic experience this has been.",
            "I loved every moment of the performance.",
            "Highly recommend this to everyone without hesitation.",
            "Outstanding in every way possible.",
            "I left feeling inspired, grateful, and deeply satisfied.",
            "The concert exceeded every expectation I had.",
            "This book changed my perspective on life entirely.",
            "I was completely blown away by the quality.",
        ],
        "negative": [
            "This movie was absolutely terrible.",
            "A truly forgettable and deeply disappointing film.",
            "The acting was poor and the plot made no sense.",
            "One of the worst films I have had the misfortune to watch.",
            "A joyless, poorly made production I regret seeing.",
            "The food was awful and the service poor.",
            "A dreadful dining experience I would never repeat.",
            "Every dish was overcooked and tasteless.",
            "What a dreadful experience this has been.",
            "I hated every moment of the performance.",
            "I would not recommend this to anyone.",
            "Terrible in every way possible.",
            "I left feeling cheated, frustrated, and deeply disappointed.",
            "The concert was the worst I have ever attended.",
            "This book was tedious and a complete waste of time.",
            "I was appalled by the sheer mediocrity of the whole thing.",
        ],
    },
}


# ---------------------------------------------------------------------------
# Offline clerp patching
# ---------------------------------------------------------------------------

def patch_clerp(json_path: str, scan: str | None = None) -> None:
    """Add basic feature labels and patch scan URL for local feature serving.

    1. Sets clerp on CLT nodes that are still blank (fallback when Neuronpedia
       is unavailable): "L{layer} · F{feat_idx}  act={val:.3f}  inf={inf:.3f}"
    2. If scan is provided, changes metadata.scan to './graph_data/{scan}' so
       the frontend fetches per-feature activated-examples from the local server
       (populated by compute_feature_examples.py) instead of Neuronpedia.
    """
    with open(json_path) as f:
        data = json.load(f)

    for node in data["nodes"]:
        if node.get("feature_type") == "cross layer transcoder" and not node.get("clerp"):
            parts = node["node_id"].split("_")
            layer_str = parts[0] if len(parts) >= 2 else node.get("layer", "?")
            feat_str = parts[1] if len(parts) >= 2 else "?"
            act = node.get("activation") or 0.0
            inf = node.get("influence") or 0.0
            node["clerp"] = f"L{layer_str} · F{feat_str}  act={act:.3f}  inf={inf:.3f}"

    if scan is not None:
        data["metadata"]["scan"] = f"./graph_data/{scan}"

    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Graph comparison
# ---------------------------------------------------------------------------

def compare_graphs(probe_graph, logit_graph) -> dict:
    """Quantitative comparison between probe and logit attribution graphs."""
    probe_feats = set(probe_graph.selected_features.tolist())
    logit_feats = set(logit_graph.selected_features.tolist())
    overlap = probe_feats & logit_feats
    union = probe_feats | logit_feats
    jaccard = len(overlap) / len(union) if union else 0.0

    # Layer distribution for each graph
    def layer_dist(graph):
        active = graph.active_features   # (total_active, 3): (layer, pos, feat_idx)
        sel = graph.selected_features
        layers = active[sel, 0].tolist()
        return dict(sorted(Counter(layers).items()))

    return {
        "probe_n_features": len(probe_feats),
        "logit_n_features": len(logit_feats),
        "overlap_n": len(overlap),
        "probe_only_n": len(probe_feats - logit_feats),
        "logit_only_n": len(logit_feats - probe_feats),
        "jaccard_similarity": jaccard,
        "probe_layer_dist": layer_dist(probe_graph),
        "logit_layer_dist": layer_dist(logit_graph),
    }


# ---------------------------------------------------------------------------
# Probe training across all layers
# ---------------------------------------------------------------------------


def train_probes_all_layers(
    base_model,
    positive_train: list[str],
    negative_train: list[str],
    positive_val: list[str],
    negative_val: list[str],
    layers: list[int],
    concept: str,
    device: str,
    probe_method: str = "dim",
    probe_position: int = -1,
    train_groups: list[dict] | None = None,
) -> dict[int, tuple[LinearProbe, float, float, float]]:
    """Train a probe at every layer.

    Args:
        probe_method: ``"dim"`` for IID mass-mean (default) or ``"logistic"``.
        probe_position: Token position to extract activations from (-1 = last).
        train_groups: Per-dataset splits for averaged DIM (option 2). When
                      provided with probe_method="dim", uses
                      LinearProbe.from_mass_mean_datasets instead of pooled DIM.

    Returns {layer: (probe, train_acc, val_acc)}.
    """
    use_grouped_dim = probe_method == "dim" and train_groups and len(train_groups) > 1

    results = {}
    for layer in layers:
        acts_pos_tr = extract_last_token_activations(
            base_model, positive_train, layer, device=device, position=probe_position
        )
        acts_neg_tr = extract_last_token_activations(
            base_model, negative_train, layer, device=device, position=probe_position
        )

        if probe_method == "logistic":
            probe = LinearProbe.from_logistic_regression(
                acts_pos_tr, acts_neg_tr, layer, concept
            )
            method_tag = "(LR)"
        elif use_grouped_dim:
            acts_per_dataset = [
                (
                    extract_last_token_activations(
                        base_model, g["positive"], layer, device=device, position=probe_position
                    ),
                    extract_last_token_activations(
                        base_model, g["negative"], layer, device=device, position=probe_position
                    ),
                )
                for g in train_groups
            ]
            probe = LinearProbe.from_mass_mean_datasets(acts_per_dataset, layer, concept)
            method_tag = "(avg-DIM)"
        else:
            probe = LinearProbe.from_mass_mean(acts_pos_tr, acts_neg_tr, layer, concept)
            method_tag = "(IID)" if probe.iid_direction is not None else "(DIM)"

        acts_pos_val = extract_last_token_activations(
            base_model, positive_val, layer, device=device, position=probe_position
        )
        acts_neg_val = extract_last_token_activations(
            base_model, negative_val, layer, device=device, position=probe_position
        )
        train_acc, val_acc = probe.evaluate_split(
            acts_pos_tr, acts_neg_tr, acts_pos_val, acts_neg_val
        )
        print(f"    Layer {layer:>2} {method_tag}: train={train_acc:.1%}  val={val_acc:.1%}")
        results[layer] = (probe, train_acc, val_acc)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Probe-targeted attribution graphs with probe/logit comparison",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--scan",  required=True)
    parser.add_argument("--concept", default="truthfulness",
                        choices=["sentiment", "truthfulness", "toxicity", "reasoning"])
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--layers", type=int, nargs="+", default=None,
                        help="Layers to sweep (default: all 0..n_layers-1).")
    parser.add_argument("--got_n_per_class", type=int, default=0,
                        help="Max GoT examples per class for truthfulness probe (0 = all).")
    parser.add_argument("--got_n_per_file", type=int, default=2000,
                        help="Max examples per class per GoT file before pooling "
                             "(0 = no cap). Prevents large files dominating.")
    parser.add_argument("--got_files", nargs="+", default=None,
                        help="Restrict GoT files to this list (e.g. cities.csv). "
                             "Default uses all files in _GOT_FILES.")
    parser.add_argument("--reasoning_n", type=int, default=5000,
                        help="Max synthetic examples per class for reasoning probe.")
    parser.add_argument("--probe_position", type=int, default=-1,
                        help="Token position to extract activations from (-1=last token).")
    parser.add_argument("--probe_method", default="dim", choices=["dim", "logistic"],
                        help="Probe training method: 'dim' (IID mass-mean) or 'logistic' "
                             "(L2 logistic regression).")
    parser.add_argument("--max_tokens", type=int, default=60,
                        help="Drop sentences longer than this many tokens.")
    parser.add_argument("--out_dir", default="outputs/vis_graph")
    parser.add_argument("--node_threshold", type=float, default=0.8)
    parser.add_argument("--edge_threshold", type=float, default=0.98)
    parser.add_argument("--max_feature_nodes", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--intervene_alpha", type=float, default=10.0,
                        help="Injection scale for the causal intervenability check.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--verbose", action="store_true", default=False)
    parser.add_argument("--neuronpedia_model", default=None,
                        help="Neuronpedia model slug (e.g. 'gemma-2-2b'). "
                             "Enables clickable Neuronpedia links on graph nodes.")
    parser.add_argument("--neuronpedia_set", default="gemmascope-transcoder-16k",
                        help="Neuronpedia transcoder set name.")
    parser.add_argument("--probe_only", action="store_true",
                        help="Train and save probes then exit (skip attribution graphs).")
    parser.add_argument("--force_retrain", action="store_true",
                        help="Ignore cached probe checkpoints and retrain from scratch.")
    parser.add_argument("--force_regraph", action="store_true",
                        help="Recompute attribution graphs even if output JSON files already exist.")
    parser.add_argument("--graph_label", default="",
                        help="Suffix appended to all output graph slugs "
                             "(e.g. '_toxic', '_neutral'). Eliminates post-hoc mv renaming.")
    parser.add_argument("--prompts_file", default=None,
                        help="Path to a text file with one prompt per line. "
                             "Generates a separate graph per prompt, labelled "
                             "{graph_label}_p0, _p1, … Requires probe to be "
                             "already trained (or run with --probe_only first). "
                             "If omitted, uses --prompt (single-prompt mode).")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    graph_files_dir = out_dir / "graph_files"
    graph_files_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load dataset
    # ------------------------------------------------------------------
    if args.concept == "truthfulness":
        n_cap = args.got_n_per_class if args.got_n_per_class > 0 else None
        n_per_file = args.got_n_per_file if args.got_n_per_file > 0 else None
        data = load_got_dataset(n_per_class=n_cap, n_per_file=n_per_file, files=args.got_files)
    elif args.concept == "toxicity":
        data = load_toxicity_dataset()
    elif args.concept == "reasoning":
        data = load_reasoning_dataset(n_per_class=args.reasoning_n)
    elif args.concept == "sentiment":
        data = load_sentiment_dataset()
    else:
        data = BUILTIN_DATASETS.get(args.concept, {"positive": [], "negative": []})

    positive_sentences = data["positive"]
    negative_sentences = data["negative"]
    data_groups = data.get("groups")  # per-file splits for averaged DIM

    # ------------------------------------------------------------------
    # 2. Load model
    # ------------------------------------------------------------------
    from circuit_tracer import ReplacementModel
    print(f"[vis] Loading {args.model} (scan={args.scan}) on {args.device}...")
    model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)
    base_model = getattr(model, "model", model)
    n_layers = model.cfg.n_layers
    print(f"[vis] Model loaded. n_layers={n_layers}")

    # ------------------------------------------------------------------
    # 3. Filter to ≤ max_tokens tokens
    # ------------------------------------------------------------------
    pos_filtered = filter_by_token_length(base_model, positive_sentences, args.max_tokens)
    neg_filtered = filter_by_token_length(base_model, negative_sentences, args.max_tokens)
    n_before = len(positive_sentences)
    print(f"[vis] Token filter (≤{args.max_tokens}): {n_before} → {len(pos_filtered)} pos, "
          f"{len(neg_filtered)} neg")

    # Balance after filtering
    n = min(len(pos_filtered), len(neg_filtered))
    pos_filtered = pos_filtered[:n]
    neg_filtered = neg_filtered[:n]

    split = max(1, int(n * 0.8))
    pos_train, pos_val = pos_filtered[:split], pos_filtered[split:]
    neg_train, neg_val = neg_filtered[:split], neg_filtered[split:]
    print(f"[vis] Dataset: {split} train + {n-split} val per class")

    # Per-group train splits for averaged DIM
    train_groups = None
    if data_groups and len(data_groups) > 1:
        train_groups = []
        for g in data_groups:
            gs = max(1, int(len(g["positive"]) * 0.8))
            train_groups.append({
                "name": g["name"],
                "positive": g["positive"][:gs],
                "negative": g["negative"][:gs],
            })

    # ------------------------------------------------------------------
    # 4. Determine layers to sweep
    # ------------------------------------------------------------------
    layers = args.layers if args.layers is not None else list(range(n_layers))
    print(f"[vis] Will sweep {len(layers)} layers: {layers[0]}..{layers[-1]}")

    # ------------------------------------------------------------------
    # 5. Train probes at all layers (with IID correction + train/val accuracy)
    #    Checkpoint: saves each probe to out_dir/probe_ckpt/layer_{N}/.
    #    If all checkpoints exist, Phase 1 is skipped on re-run.
    # ------------------------------------------------------------------
    ckpt_dir = out_dir / "probe_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _ckpt_complete(layer: int) -> bool:
        d = ckpt_dir / f"layer_{layer}"
        return (d / "probe_direction.pt").exists() and (d / "probe_meta.json").exists()

    all_cached = all(_ckpt_complete(l) for l in layers) and not args.force_retrain

    if all_cached:
        print("\n[vis] === Phase 1: Loading probes from checkpoint (skipping training) ===")
        probe_results = {}
        for layer in layers:
            probe = LinearProbe.load(ckpt_dir / f"layer_{layer}", device=args.device)
            train_acc = probe.train_accuracy or 0.0
            val_acc   = probe.val_accuracy   or probe.accuracy or 0.0
            print(f"    Layer {layer:>2} (IID): train={train_acc:.1%}  val={val_acc:.1%}  [cached]")
            probe_results[layer] = (probe, train_acc, val_acc)
    else:
        print("\n[vis] === Phase 1: Training probes at all layers ===")
        probe_results = train_probes_all_layers(
            base_model, pos_train, neg_train, pos_val, neg_val,
            layers, args.concept, args.device,
            probe_method=args.probe_method,
            probe_position=args.probe_position,
            train_groups=train_groups,
        )
        for layer, (probe, _, _) in probe_results.items():
            probe.save(ckpt_dir / f"layer_{layer}")
        print(f"[vis] Probe checkpoints saved → {ckpt_dir}/")

    best_layer = max(probe_results, key=lambda l: probe_results[l][2])  # argmax val_acc
    best_probe, best_train_acc, best_val_acc = probe_results[best_layer]
    print(f"\n[vis] Best probe: layer={best_layer}  "
          f"train={best_train_acc:.1%}  val={best_val_acc:.1%}  "
          f"(IID: {'yes' if best_probe.iid_direction is not None else 'no'})")

    best_probe.save(out_dir / "probe_best")

    # ------------------------------------------------------------------
    # 6. Causal intervenability check on the best probe (negative sentences)
    # ------------------------------------------------------------------
    print(f"\n[vis] === Phase 2: Intervenability check (α={args.intervene_alpha}) ===")
    ivn = best_probe.intervene(
        base_model,
        neg_val,
        alpha=args.intervene_alpha,
        device=args.device,
    )
    print(f"  score_before={ivn['mean_score_before']:+.3f}  "
          f"score_after={ivn['mean_score_after']:+.3f}  "
          f"delta={ivn['mean_delta']:+.3f}  "
          f"expected={ivn['expected_delta']:+.3f}  "
          f"causal_ratio={ivn['causal_ratio']:.3f}")
    (out_dir / "intervenability.json").write_text(json.dumps(ivn, indent=2))

    if args.probe_only:
        print(f"\n[vis] --probe_only: done.  Best probe → {out_dir / 'probe_best'}")
        print(f"[vis] All layer checkpoints → {ckpt_dir}/")
        return

    # ------------------------------------------------------------------
    # 7. Build prompt list (single prompt or multi-prompt from file)
    # ------------------------------------------------------------------
    if args.prompts_file:
        lines = Path(args.prompts_file).read_text().splitlines()
        extra_prompts = [l.strip() for l in lines if l.strip()]
        # (label_suffix, prompt): _p0, _p1, ...
        prompt_list = [(f"{args.graph_label}_p{i}", p) for i, p in enumerate(extra_prompts)]
        print(f"\n[vis] prompts_file: {len(prompt_list)} prompts from {args.prompts_file}")
    else:
        prompt = args.prompt or pos_filtered[0]
        prompt_list = [(args.graph_label, prompt)]
        print(f"\n[vis] Prompt: {prompt!r}")

    # ------------------------------------------------------------------
    # 8. Run logit attribution at the best probe layer (for comparison)
    #    Always uses the first/main prompt only.
    # ------------------------------------------------------------------
    main_prompt = prompt_list[0][1]
    print(f"\n[vis] === Phase 3: Logit attribution at best layer={best_layer} ===")
    logit_slug = f"{args.concept}_logit_L{best_layer}{args.graph_label}"
    logit_json_path = graph_files_dir / f"{logit_slug}.json"

    if logit_json_path.exists() and not args.force_regraph:
        print(f"[vis]   skipping logit graph (exists, use --force_regraph to overwrite)")
        logit_graph = None
        _lm = json.loads(logit_json_path.read_text()).get("metadata", {})
        logit_graph_rs = _lm.get("replacement_score", float("nan"))
        logit_completeness = _lm.get("completeness_score", float("nan"))
    else:
        torch.cuda.empty_cache()
        from circuit_tracer.attribution.attribute import attribute
        logit_graph = attribute(
            prompt=main_prompt,
            model=model,
            batch_size=args.batch_size,
            max_feature_nodes=args.max_feature_nodes,
            verbose=args.verbose,
        )
        logit_graph_rs, logit_completeness = compute_graph_scores(logit_graph)
        print(f"  logit  replacement_score={logit_graph_rs:.3f}  "
              f"completeness={logit_completeness:.3f}  "
              f"n_features={len(logit_graph.selected_features)}")

        logit_graph.to_pt(str(out_dir / f"logit_graph_L{best_layer}.pt"))
        create_graph_files(
            logit_graph,
            slug=logit_slug,
            output_path=str(graph_files_dir),
            scan=logit_graph.scan,
            node_threshold=args.node_threshold,
            edge_threshold=args.edge_threshold,
            neuronpedia_model=args.neuronpedia_model,
            neuronpedia_set=args.neuronpedia_set,
        )
        patch_clerp(str(logit_json_path), scan=args.scan)
        _d = json.loads(logit_json_path.read_text())
        _d["metadata"]["replacement_score"] = logit_graph_rs
        _d["metadata"]["completeness_score"] = logit_completeness
        _d["metadata"]["n_features"] = len(logit_graph.selected_features)
        logit_json_path.write_text(json.dumps(_d, indent=2))
        print(f"[vis]   → {logit_slug}.json written (clerp patched)")

    # ------------------------------------------------------------------
    # 9. Run probe attribution at EVERY layer, for every prompt
    #    summary + best_probe_graph track the first/main prompt only.
    # ------------------------------------------------------------------
    print("\n[vis] === Phase 4: Probe attribution at every layer ===")
    summary = []
    best_probe_graph = None

    for p_idx, (p_label, cur_prompt) in enumerate(prompt_list):
        if len(prompt_list) > 1:
            print(f"\n[vis] --- Prompt {p_idx} ({p_label}): {cur_prompt!r} ---")

        for layer in layers:
            probe, train_acc, val_acc = probe_results[layer]
            slug = f"{args.concept}_probe_L{layer}{p_label}"
            json_path = graph_files_dir / f"{slug}.json"

            if json_path.exists() and not args.force_regraph:
                print(f"\n[vis] Layer {layer:>2} — skipping (graph exists, use --force_regraph to overwrite)")
                if p_idx == 0:
                    existing = json.loads(json_path.read_text())
                    meta = existing.get("metadata", {})
                    summary.append({
                        "layer": layer,
                        "probe_train_accuracy": train_acc,
                        "probe_val_accuracy": val_acc,
                        "replacement_score": meta.get("replacement_score", float("nan")),
                        "completeness_score": meta.get("completeness_score", float("nan")),
                        "n_features": meta.get("n_features", -1),
                        "cached": True,
                    })
                continue

            print(f"\n[vis] Layer {layer:>2} (train={train_acc:.1%} val={val_acc:.1%}) "
                  f"— running probe attribution...")
            torch.cuda.empty_cache()

            graph = attribute_with_probe(
                prompt=cur_prompt,
                model=model,
                probe_direction=probe.direction,
                probe_layer=layer,
                probe_position=-1,
                batch_size=args.batch_size,
                max_feature_nodes=args.max_feature_nodes,
                verbose=args.verbose,
            )

            graph_rs, completeness = compute_graph_scores(graph)
            print(f"         replacement_score={graph_rs:.3f}  "
                  f"completeness={completeness:.3f}  "
                  f"n_features={len(graph.selected_features)}")

            if p_idx == 0:
                graph.to_pt(str(out_dir / f"probe_graph_L{layer}.pt"))

            create_graph_files(
                graph,
                slug=slug,
                output_path=str(graph_files_dir),
                scan=graph.scan,
                node_threshold=args.node_threshold,
                edge_threshold=args.edge_threshold,
                neuronpedia_model=args.neuronpedia_model,
                neuronpedia_set=args.neuronpedia_set,
            )
            patch_clerp(str(json_path), scan=args.scan)
            _d = json.loads(json_path.read_text())
            _d["metadata"]["replacement_score"] = graph_rs
            _d["metadata"]["completeness_score"] = completeness
            _d["metadata"]["n_features"] = len(graph.selected_features)
            json_path.write_text(json.dumps(_d, indent=2))
            print(f"[vis]   → {slug}.json written (clerp patched)")

            if p_idx == 0 and layer == best_layer:
                best_probe_graph = graph

            if p_idx == 0:
                summary.append({
                    "layer": layer,
                    "probe_train_accuracy": train_acc,
                    "probe_val_accuracy": val_acc,
                    "replacement_score": graph_rs,
                    "completeness_score": completeness,
                    "n_features": len(graph.selected_features),
                })

    # ------------------------------------------------------------------
    # 10. Graph comparison: probe vs logit at best layer
    # ------------------------------------------------------------------
    print(f"\n[vis] === Phase 5: Graph comparison at best layer={best_layer} ===")
    if best_probe_graph is not None and logit_graph is not None:
        cmp = compare_graphs(best_probe_graph, logit_graph)
        print(f"  probe_feats={cmp['probe_n_features']}  "
              f"logit_feats={cmp['logit_n_features']}  "
              f"overlap={cmp['overlap_n']}  "
              f"jaccard={cmp['jaccard_similarity']:.3f}")
        print(f"  probe_only={cmp['probe_only_n']}  logit_only={cmp['logit_only_n']}")
        print(f"  probe layer dist: {cmp['probe_layer_dist']}")
        print(f"  logit layer dist: {cmp['logit_layer_dist']}")

        cmp["logit_replacement_score"] = logit_graph_rs
        cmp["logit_completeness_score"] = logit_completeness
        (out_dir / "graph_comparison.json").write_text(json.dumps(cmp, indent=2))
        print(f"[vis] Graph comparison saved → {out_dir}/graph_comparison.json")

    # ------------------------------------------------------------------
    # 11. Summary table
    # ------------------------------------------------------------------
    print("\n" + "=" * 75)
    print(f"{'Layer':>6}  {'TrainAcc':>9}  {'ValAcc':>7}  "
          f"{'RS':>7}  {'Completeness':>13}  {'NFeats':>7}")
    print("-" * 75)
    for row in summary:
        marker = " <-- best" if row["layer"] == best_layer else ""
        print(f"{row['layer']:>6}  {row['probe_train_accuracy']:>9.1%}  "
              f"{row['probe_val_accuracy']:>7.1%}  "
              f"{row['replacement_score']:>7.3f}  "
              f"{row['completeness_score']:>13.3f}  "
              f"{row['n_features']:>7}{marker}")
    print("=" * 75)
    logit_n_feats = len(logit_graph.selected_features) if logit_graph is not None else "cached"
    print(f"\nLogit attribution (layer={best_layer}): "
          f"replacement_score={logit_graph_rs:.3f}  "
          f"completeness={logit_completeness:.3f}  "
          f"n_features={logit_n_feats}")

    # Append logit stats to summary
    full_summary = {
        "layer_sweep": summary,
        "best_layer": best_layer,
        "best_probe_train_acc": best_train_acc,
        "best_probe_val_acc": best_val_acc,
        "intervenability": ivn,
        "logit_replacement": {
            "replacement_score": logit_graph_rs,
            "completeness_score": logit_completeness,
            "n_features": logit_n_feats,
        },
    }
    (out_dir / "layer_summary.json").write_text(json.dumps(full_summary, indent=2))
    print(f"[vis] Summary saved → {out_dir}/layer_summary.json")

    print("\nTo visualize LOCALLY run:")
    print(f"  python -m circuit_tracer start-server \\")
    print(f"      --graph_file_dir {graph_files_dir.resolve()} \\")
    print(f"      --port 8041")
    print("Then open http://localhost:8041 and pick any graph from the dropdown.")


if __name__ == "__main__":
    main()
