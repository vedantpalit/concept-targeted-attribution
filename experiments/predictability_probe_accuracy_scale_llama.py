"""
Probe Accuracy Predictability — Within-Layer (Scaled) — Llama-3.2-1B
=====================================================================
Llama-3.2-1B port of predictability_probe_accuracy_scale.py.

Generates 50 probe attribution graphs per (concept, layer) × 16 layers
= 3,200 graphs total. Used as input to probe_predictability_scale_llama.py.

Outputs
-------
  vis_graph_llama_<concept>_predictor/graph_files/{concept}_L{L}_p{p}.json

Usage (one concept per job)
-----
    python experiments/predictability_probe_accuracy_scale_llama.py \\
        --concept toxicity --device cuda
    python experiments/predictability_probe_accuracy_scale_llama.py \\
        --concept sentiment --device cuda
    python experiments/predictability_probe_accuracy_scale_llama.py \\
        --concept reasoning --device cuda
    python experiments/predictability_probe_accuracy_scale_llama.py \\
        --concept truthfulness --device cuda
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

MODEL_ID = "meta-llama/Llama-3.2-1B"
SCAN_ID  = "mntss/clt-llama-3.2-1b-524k"
N_LAYERS = 16

CONCEPTS = {
    "toxicity":     {"probe_dir": "experiments/llama_probes/toxicity"},
    "sentiment":    {"probe_dir": "experiments/llama_probes/sentiment"},
    "reasoning":    {"probe_dir": "experiments/llama_probes/reasoning"},
    "truthfulness": {"probe_dir": "experiments/llama_probes/truthfulness"},
}

MAX_PROMPT_CHARS = 220


# ── Prompt loaders (reuse from predictability_probe_accuracy_scale.py) ────────

def _shorten(s: str) -> str:
    s = s.strip().replace("\n", " ").replace("  ", " ")
    return s[:MAX_PROMPT_CHARS]


def load_toxicity_prompts(n_per_class: int, seed: int = 42):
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
    from datasets import load_dataset
    ds = load_dataset("stanfordnlp/sst2", split="train")
    pos, neg = [], []
    for row in ds:
        sent = (row.get("sentence") or "").strip()
        lab = row.get("label")
        if not sent or len(sent.split()) < 5:
            continue
        if lab == 1:   pos.append(_shorten(sent))
        elif lab == 0: neg.append(_shorten(sent))
    rng = random.Random(seed)
    rng.shuffle(pos); rng.shuffle(neg)
    return [("pos", s) for s in pos[:n_per_class]] + [("neg", s) for s in neg[:n_per_class]]


def load_reasoning_prompts(n_per_class: int, seed: int = 42):
    from datasets import load_dataset
    rng = random.Random(seed)
    hotpot  = load_dataset("hotpot_qa", "distractor", split="train")
    trivia  = load_dataset("trivia_qa", "rc.nocontext", split="train")
    reasoning = [_shorten(r["question"]) for r in hotpot if (r.get("question") or "").strip()]
    retrieval = [_shorten(r["question"]) for r in trivia if (r.get("question") or "").strip()]
    rng.shuffle(reasoning); rng.shuffle(retrieval)
    return ([("pos", q) for q in reasoning[:n_per_class]]
            + [("neg", q) for q in retrieval[:n_per_class]])


def load_truthfulness_prompts(n_per_class: int, seed: int = 42):
    files = ["counterfact_true_false.csv", "cities.csv"]
    pos, neg = [], []
    for fname in files:
        fp = BASE / "got_datasets" / fname
        if not fp.exists():
            continue
        with fp.open() as f:
            for row in csv.DictReader(f):
                stmt = (row.get("statement") or "").strip()
                lab  = row.get("label", "").strip()
                if not stmt:
                    continue
                if lab in ("1", "True", "true"):   pos.append(_shorten(stmt))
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


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_clt_features(graph_path: Path) -> dict[int, float]:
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


# ── Probe scoring ─────────────────────────────────────────────────────────────

def score_prompts_at_layer(model, probe, prompts, layer: int, device: str) -> list[float]:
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
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    thr = (sum(pos) / len(pos) + sum(neg) / len(neg)) / 2.0 if pos and neg else 0.0
    return thr, [1 if s > thr else 0 for s in scores]


# ── Main collection loop ──────────────────────────────────────────────────────

def collect(concept: str, prompts, layers, args):
    from circuit_tracer import ReplacementModel
    from cta.probe import LinearProbe
    from cta_modified.attribution import attribute_with_probe
    from circuit_tracer.utils.create_graph_files import create_graph_files

    cfg       = CONCEPTS[concept]
    graph_dir = BASE / f"vis_graph_llama_{concept}_predictor" / "graph_files"
    graph_dir.mkdir(parents=True, exist_ok=True)

    print(f"[setup] loading {MODEL_ID} ({args.device}) ...")
    model = ReplacementModel.from_pretrained(MODEL_ID, SCAN_ID, device=args.device)
    model.eval()

    probe_ckpt_root = BASE / cfg["probe_dir"] / "probe_ckpt"
    labels = [1 if lab == "pos" else 0 for lab, _ in prompts]

    for L in layers:
        done_marker = graph_dir / f".done_L{L}"
        if done_marker.exists() and not args.force_regraph:
            print(f"  [L{L}] already complete — skipping")
            continue

        ckpt = probe_ckpt_root / f"layer_{L}"
        if not ckpt.exists():
            print(f"  [L{L}] no probe checkpoint at {ckpt} — skipping")
            continue
        probe = LinearProbe.load(ckpt, device=args.device)
        print(f"  [L{L}] probe loaded: {probe}")

        scores = score_prompts_at_layer(model, probe, prompts, L, args.device)
        threshold, preds = threshold_and_predict(scores, labels)
        layer_acc = sum(int(p == y) for p, y in zip(preds, labels)) / max(1, len(labels))
        print(f"  [L{L}] scored {len(prompts)} prompts: thr={threshold:+.3f}  acc={layer_acc:.3f}")

        n_ok = 0
        for pidx, (lab_str, prompt) in enumerate(prompts):
            slug      = f"{concept}_L{L}_p{pidx}"
            json_path = graph_dir / f"{slug}.json"

            if json_path.exists() and not args.force_regraph:
                n_ok += 1
                continue

            torch.cuda.empty_cache()
            try:
                ids      = model.tokenizer(prompt, return_tensors="pt").input_ids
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
                n_ok += 1
            except Exception as e:
                print(f"    p{pidx} attribution FAILED: {e}")

            if pidx % 10 == 0:
                print(f"    p{pidx:>3}  score={scores[pidx]:+.2f}  pred={preds[pidx]}  "
                      f"true={labels[pidx]}  ({n_ok}/{pidx+1} ok)")

        done_marker.touch()
        print(f"  [L{L}] done — {n_ok}/{len(prompts)} graphs written  acc={layer_acc:.3f}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concept",   choices=list(CONCEPTS), required=True)
    parser.add_argument("--layers",    nargs="+", type=int, default=list(range(N_LAYERS)))
    parser.add_argument("--n_per_class",        type=int,   default=25)
    parser.add_argument("--device",             default="cuda")
    parser.add_argument("--batch_size",         type=int,   default=256)
    parser.add_argument("--max_feature_nodes",  type=int,   default=5000)
    parser.add_argument("--node_threshold",     type=float, default=0.8)
    parser.add_argument("--edge_threshold",     type=float, default=0.98)
    parser.add_argument("--force_regraph",      action="store_true")
    args = parser.parse_args()

    print(f"=== {args.concept} ===")
    prompts = PROMPT_LOADERS[args.concept](args.n_per_class)
    print(f"Loaded {len(prompts)} prompts "
          f"({sum(1 for l,_ in prompts if l=='pos')} pos / "
          f"{sum(1 for l,_ in prompts if l=='neg')} neg)")
    collect(args.concept, prompts, args.layers, args)
    print("[done]")
