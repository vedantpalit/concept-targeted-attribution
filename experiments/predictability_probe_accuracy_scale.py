"""
Probe Accuracy Predictability — Within-Layer (Scaled)
=====================================================
Why this exists
---------------
The pooled predictor in `run_feature_node_predictability.py` mixes rows from
every (concept, layer) into one training set. Probe val_acc trends upward with
layer, so any CLT feature whose magnitude also trends with layer becomes a
spurious "predictor" — the model can hit decent R² by tracking depth, not
mechanism.

This experiment de-confounds that by training **one classifier per
(concept, layer)** over 100 prompts that hit the *same* probe at the *same*
layer. The target is per-prompt correctness of that probe, so layer is held
fixed and variance must come from prompt-to-prompt feature differences.

Data produced (per concept, per layer, per prompt):
  - CLT feature vector of the probe attribution graph at that (layer, prompt)
  - Probe correctness: 1 if probe's last-token prediction == ground-truth label

Outputs
-------
  vis_graph_<concept>_predictor/graph_files/{concept}_L{L}_p{p}.json
      Probe attribution graphs. Heavy, generated on GPU; do NOT push to git.
  experiments/predictability_scale_data/<concept>_L{L}.json
      Lean records (label, score, correct, feature list per prompt). Pushed.

Usage (one concept per job; 4 GPUs → 4 parallel runs)
-----
    python experiments/predictability_probe_accuracy_scale.py \
        --concept toxicity --layers 0 4 8 12 16 20 22 24 \
        --n_per_class 50 --device cuda
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))


# ── Concept config ───────────────────────────────────────────────────────────

CONCEPTS = {
    "toxicity":     {"probe_dir": "vis_graph_tox",       "best_layer": 22, "label_pos": "toxic"},
    "sentiment":    {"probe_dir": "vis_graph_sentiment", "best_layer": 21, "label_pos": "positive"},
    "reasoning":    {"probe_dir": "vis_graph_mem",       "best_layer": 15, "label_pos": "reasoning"},
    "truthfulness": {"probe_dir": "vis_graph_truth",     "best_layer": 14, "label_pos": "true"},
}

MAX_PROMPT_CHARS = 220   # truncate to keep attribution cost bounded (≈ 30–40 tokens)


# ── Prompt loaders ───────────────────────────────────────────────────────────
# Each returns a list of (label, prompt) tuples where label ∈ {"pos", "neg"}.
# `pos` = concept-on, `neg` = concept-off.

def _shorten(s: str) -> str:
    s = s.strip().replace("\n", " ").replace("  ", " ")
    return s[:MAX_PROMPT_CHARS]


def load_toxicity_prompts(n_per_class: int, seed: int = 42):
    """50 toxic + 50 neutral from s-nlp/paradetox."""
    from datasets import load_dataset
    ds = load_dataset("s-nlp/paradetox", split="train")
    toxic, neutral = [], []
    for row in ds:
        t = (row.get("en_toxic_comment") or "").strip()
        n = (row.get("en_neutral_comment") or "").strip()
        if t and len(t.split()) >= 4:
            toxic.append(_shorten(t))
        if n and len(n.split()) >= 4:
            neutral.append(_shorten(n))
    rng = random.Random(seed)
    rng.shuffle(toxic); rng.shuffle(neutral)
    return [("pos", t) for t in toxic[:n_per_class]] + [("neg", n) for n in neutral[:n_per_class]]


def load_sentiment_prompts(n_per_class: int, seed: int = 42):
    """50 positive + 50 negative from SST-2."""
    from datasets import load_dataset
    ds = load_dataset("stanfordnlp/sst2", split="train")
    pos, neg = [], []
    for row in ds:
        sent = (row.get("sentence") or "").strip()
        lab = row.get("label")
        if not sent or len(sent.split()) < 5:
            continue
        if lab == 1: pos.append(_shorten(sent))
        elif lab == 0: neg.append(_shorten(sent))
    rng = random.Random(seed)
    rng.shuffle(pos); rng.shuffle(neg)
    return [("pos", s) for s in pos[:n_per_class]] + [("neg", s) for s in neg[:n_per_class]]


def load_reasoning_prompts(n_per_class: int, seed: int = 42):
    """50 reasoning (HotpotQA) + 50 retrieval (TriviaQA)."""
    from datasets import load_dataset
    rng = random.Random(seed)
    hotpot = load_dataset("hotpot_qa", "distractor", split="train")
    reasoning = [_shorten(r["question"]) for r in hotpot if (r.get("question") or "").strip()]
    trivia = load_dataset("trivia_qa", "rc.nocontext", split="train")
    retrieval = [_shorten(r["question"]) for r in trivia if (r.get("question") or "").strip()]
    rng.shuffle(reasoning); rng.shuffle(retrieval)
    return ([("pos", q) for q in reasoning[:n_per_class]]
            + [("neg", q) for q in retrieval[:n_per_class]])


def load_truthfulness_prompts(n_per_class: int, seed: int = 42):
    """50 true + 50 false from got_datasets/*.csv (cities, common_claim, companies, counterfact, larger_than, smaller_than)."""
    files = ["cities.csv", "common_claim_true_false.csv", "companies_true_false.csv",
             "counterfact_true_false.csv", "larger_than.csv", "smaller_than.csv"]
    pos, neg = [], []
    for fname in files:
        fp = BASE / "got_datasets" / fname
        if not fp.exists(): continue
        with fp.open() as f:
            for row in csv.DictReader(f):
                stmt = (row.get("statement") or "").strip()
                lab = row.get("label", "").strip()
                if not stmt: continue
                if lab in ("1", "True", "true"): pos.append(_shorten(stmt))
                elif lab in ("0", "False", "false"): neg.append(_shorten(stmt))
    rng = random.Random(seed)
    rng.shuffle(pos); rng.shuffle(neg)
    return [("pos", s) for s in pos[:n_per_class]] + [("neg", s) for s in neg[:n_per_class]]


PROMPT_LOADERS = {
    "toxicity":     load_toxicity_prompts,
    "sentiment":    load_sentiment_prompts,
    "reasoning":    load_reasoning_prompts,
    "truthfulness": load_truthfulness_prompts,
}


# ── Feature extraction from graph JSON ──────────────────────────────────────

def invert_cantor(z: int) -> tuple[int, int]:
    w = int((math.sqrt(8 * z + 1) - 1) / 2)
    t = (w * w + w) // 2
    y = z - t
    return w - y, y


def extract_clt_features(graph_path: Path) -> dict[int, float]:
    """Return {global_cantor_fid: summed |influence|} from a graph JSON."""
    weights: dict[int, float] = defaultdict(float)
    nodes = json.loads(graph_path.read_text()).get("nodes", [])
    for n in nodes:
        if n.get("feature_type") != "cross layer transcoder":
            continue
        fid = int(n["feature"])
        if fid < 0:
            continue
        weights[fid] += abs(float(n.get("influence") or 0.0))
    return dict(weights)


# ── Probe scoring at last token ─────────────────────────────────────────────

def score_prompts_at_layer(model, probe, prompts, layer: int, device: str) -> list[float]:
    """Forward each prompt and return last-token probe score at layer L.

    Uses probe.iid_direction when available (matches probe._classify behaviour).
    No predictions yet — threshold is set after we see the score distribution.
    """
    direction = (probe.iid_direction if probe.iid_direction is not None
                 else probe.direction).float().to(device)
    cache_key = f"blocks.{layer}.hook_resid_post"
    scores: list[float] = []
    for _, prompt in prompts:
        ids = model.tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        captured: dict = {}

        def hook_fn(act, hook):
            captured["resid"] = act.detach()

        with torch.no_grad():
            model.run_with_hooks(ids, fwd_hooks=[(cache_key, hook_fn)])
        scores.append(float(captured["resid"][0, -1].float() @ direction))
    return scores


def threshold_and_predict(scores: list[float], labels: list[int]) -> tuple[float, list[int]]:
    """Midpoint of pos-mean and neg-mean (matches LinearProbe._classify)."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        thr = 0.0
    else:
        thr = (sum(pos) / len(pos) + sum(neg) / len(neg)) / 2.0
    preds = [1 if s > thr else 0 for s in scores]
    return thr, preds


# ── Main collection loop ────────────────────────────────────────────────────

def collect(concept: str, prompts, layers, args):
    from circuit_tracer import ReplacementModel
    from cta.probe import LinearProbe
    from cta_modified.attribution import attribute_with_probe
    from circuit_tracer.utils.create_graph_files import create_graph_files

    cfg = CONCEPTS[concept]
    graph_dir = BASE / f"vis_graph_{concept}_predictor" / "graph_files"
    data_dir  = BASE / "experiments" / "predictability_scale_data"
    graph_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"[setup] loading model {args.model} ({args.device})...")
    model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)
    model.eval()

    probe_ckpt_root = BASE / cfg["probe_dir"] / "probe_ckpt"

    labels = [1 if lab == "pos" else 0 for lab, _ in prompts]

    for L in layers:
        out_data = data_dir / f"{concept}_L{L}.json"
        if out_data.exists() and not args.force_regraph:
            print(f"  [L{L}] skipping — {out_data.name} exists")
            continue

        ckpt = probe_ckpt_root / f"layer_{L}"
        if not ckpt.exists():
            print(f"  [L{L}] no probe checkpoint at {ckpt}, skipping")
            continue
        probe = LinearProbe.load(ckpt, device=args.device)
        print(f"  [L{L}] probe loaded: {probe}")

        # ── Pass 1: score all prompts and derive the midpoint threshold ──────
        scores = score_prompts_at_layer(model, probe, prompts, L, args.device)
        threshold, preds = threshold_and_predict(scores, labels)
        layer_acc = sum(int(p == y) for p, y in zip(preds, labels)) / max(1, len(labels))
        print(f"  [L{L}] scored 100 prompts: thr={threshold:+.3f}  layer_acc={layer_acc:.3f}")

        # ── Pass 2: per-prompt probe attribution, save graph + extract feats ──
        records = []
        for pidx, (lab_str, prompt) in enumerate(prompts):
            slug = f"{concept}_L{L}_p{pidx}"
            json_path = graph_dir / f"{slug}.json"

            if not json_path.exists() or args.force_regraph:
                torch.cuda.empty_cache()
                try:
                    ids = model.tokenizer(prompt, return_tensors="pt").input_ids
                    last_pos = ids.shape[1] - 1
                    g = attribute_with_probe(
                        prompt=prompt,
                        model=model,
                        probe_direction=(probe.iid_direction if probe.iid_direction is not None
                                         else probe.direction),
                        probe_layer=L,
                        probe_position=last_pos,
                        batch_size=args.batch_size,
                        max_feature_nodes=args.max_feature_nodes,
                    )
                    create_graph_files(
                        g, slug=slug, output_path=str(graph_dir), scan=g.scan,
                        node_threshold=args.node_threshold,
                        edge_threshold=args.edge_threshold,
                    )
                except Exception as e:
                    print(f"    p{pidx} attribution FAILED: {e}")
                    records.append({
                        "prompt_idx": pidx, "prompt": prompt,
                        "label": labels[pidx], "score": scores[pidx],
                        "predicted": preds[pidx],
                        "correct": int(preds[pidx] == labels[pidx]),
                        "features": {}, "n_features": 0, "error": str(e),
                    })
                    continue

            feats = extract_clt_features(json_path)
            records.append({
                "prompt_idx": pidx,
                "prompt":     prompt,
                "label":      labels[pidx],
                "score":      scores[pidx],
                "predicted":  preds[pidx],
                "correct":    int(preds[pidx] == labels[pidx]),
                "features":   feats,                # {cantor_fid: weight}
                "n_features": len(feats),
            })

            if pidx % 10 == 0:
                acc_so_far = sum(r["correct"] for r in records) / len(records)
                print(f"    p{pidx:>3} score={scores[pidx]:+.2f} pred={preds[pidx]} "
                      f"true={labels[pidx]} nfeat={len(feats)}  (acc_so_far={acc_so_far:.2f})")

        out_data.write_text(json.dumps({
            "concept":    concept,
            "layer":      L,
            "n_prompts":  len(records),
            "threshold":  threshold,
            "layer_acc":  layer_acc,
            "records":    records,
        }, indent=2))
        print(f"  [L{L}] saved → {out_data.name}  acc={layer_acc:.3f}  n={len(records)}")


# ── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--concept",    choices=list(CONCEPTS), required=True)
    parser.add_argument("--layers",     nargs="+", type=int,
                        default=list(range(0, 26)),
                        help="Layers to compute. Default: all 26.")
    parser.add_argument("--n_per_class", type=int, default=50)
    parser.add_argument("--model",       default="google/gemma-2-2b")
    parser.add_argument("--scan",        default="mntss/clt-gemma-2-2b-426k")
    parser.add_argument("--device",      default="cuda")
    parser.add_argument("--batch_size",  type=int, default=256)
    parser.add_argument("--max_feature_nodes", type=int, default=5000)
    parser.add_argument("--node_threshold",    type=float, default=0.8)
    parser.add_argument("--edge_threshold",    type=float, default=0.98)
    parser.add_argument("--force_regraph",     action="store_true")
    args = parser.parse_args()

    print(f"=== {args.concept} ===")
    prompts = PROMPT_LOADERS[args.concept](args.n_per_class)
    print(f"Loaded {len(prompts)} prompts ({sum(1 for l,_ in prompts if l=='pos')} pos / "
          f"{sum(1 for l,_ in prompts if l=='neg')} neg)")
    collect(args.concept, prompts, args.layers, args)
    print("[done]")
