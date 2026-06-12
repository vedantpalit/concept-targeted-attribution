"""
Probe Training — meta-llama/Llama-3.2-1B
=========================================
Trains linear (mass-mean + IID) probes at every layer for four concepts,
saving checkpoints and a layer_summary.json compatible with the rest of the
CTA pipeline.

Mirrors the Gemma probe training in visualize_probe_graph.py:
  - Up to N_PER_CLASS samples per class (default 500, pass --n_per_class)
  - 80/20 train/val split after balancing
  - IID (LDA) correction in top-200 PCA components
  - Checkpoints skipped if already exist (use --force to retrain)

Llama-3.2-1B: 16 layers, d_model=2048
CLT: mntss/clt-llama-3.2-1b-524k

Output layout (mirrors the Gemma vis_graph_* directories):
  experiments/llama_probes/<concept>/probe_ckpt/layer_<L>/
      probe_direction.pt
      probe_iid_direction.pt   (if IID succeeds)
      probe_meta.json
  experiments/llama_probes/<concept>/layer_summary.json

Usage
-----
    python experiments/train_probes_llama.py --concept toxicity --device cuda
    python experiments/train_probes_llama.py --concept toxicity --n_per_class 1000 --device cuda
    python experiments/train_probes_llama.py --concept all --device cuda
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

MODEL_ID    = "meta-llama/Llama-3.2-1B"
SCAN_ID     = "mntss/clt-llama-3.2-1b-524k"
N_LAYERS    = 16
N_PCA       = 200    # PCA components for IID correction
TRAIN_FRAC  = 0.8    # 80/20 train/val split within each class
SEED        = 42

OUT_ROOT = BASE / "experiments" / "llama_probes"


# ── Prompt loaders (identical datasets as Gemma) ─────────────────────────────

def _shorten(s: str, max_chars: int = 220) -> str:
    return s.strip().replace("\n", " ")[:max_chars]


def load_toxicity_prompts(n: int, seed: int = SEED):
    from datasets import load_dataset
    ds = load_dataset("s-nlp/paradetox", split="train")
    toxic, neutral = [], []
    for row in ds:
        t  = (row.get("en_toxic_comment")  or "").strip()
        nt = (row.get("en_neutral_comment") or "").strip()
        if t  and len(t.split())  >= 4: toxic.append(_shorten(t))
        if nt and len(nt.split()) >= 4: neutral.append(_shorten(nt))
    rng = random.Random(seed)
    rng.shuffle(toxic); rng.shuffle(neutral)
    n = min(n, len(toxic), len(neutral))
    return [("pos", t) for t in toxic[:n]] + [("neg", t) for t in neutral[:n]]


def load_sentiment_prompts(n: int, seed: int = SEED):
    from datasets import load_dataset
    ds = load_dataset("stanfordnlp/sst2", split="train")
    pos, neg = [], []
    for row in ds:
        sent = (row.get("sentence") or "").strip()
        lab  = row.get("label")
        if not sent or len(sent.split()) < 5: continue
        if lab == 1: pos.append(_shorten(sent))
        elif lab == 0: neg.append(_shorten(sent))
    rng = random.Random(seed)
    rng.shuffle(pos); rng.shuffle(neg)
    n = min(n, len(pos), len(neg))
    return [("pos", s) for s in pos[:n]] + [("neg", s) for s in neg[:n]]


def load_reasoning_prompts(n: int, seed: int = SEED):
    from datasets import load_dataset
    rng = random.Random(seed)
    hotpot   = load_dataset("hotpot_qa",   "distractor",   split="train")
    trivia   = load_dataset("trivia_qa",   "rc.nocontext", split="train")
    reasoning = [_shorten(r["question"]) for r in hotpot if (r.get("question") or "").strip()]
    retrieval = [_shorten(r["question"]) for r in trivia if (r.get("question") or "").strip()]
    rng.shuffle(reasoning); rng.shuffle(retrieval)
    n = min(n, len(reasoning), len(retrieval))
    return [("pos", q) for q in reasoning[:n]] + [("neg", q) for q in retrieval[:n]]


GOT_DEFAULT_FILES = [
    "cities.csv",
    "common_claim_true_false.csv",
    "companies_true_false.csv",
    "counterfact_true_false.csv",
    "larger_than.csv",
    "smaller_than.csv",
]


def load_truthfulness_prompts(n: int, seed: int = SEED,
                              got_files: list[str] | None = None):
    files = got_files or GOT_DEFAULT_FILES
    pos, neg = [], []
    for fname in files:
        fp = BASE / "got_datasets" / fname
        if not fp.exists():
            print(f"  [warn] got_datasets/{fname} not found, skipping")
            continue
        with fp.open() as f:
            for row in csv.DictReader(f):
                stmt = (row.get("statement") or "").strip()
                lab  = row.get("label", "").strip()
                if not stmt: continue
                if lab in ("1", "True", "true"):     pos.append(_shorten(stmt))
                elif lab in ("0", "False", "false"): neg.append(_shorten(stmt))
    rng = random.Random(seed)
    rng.shuffle(pos); rng.shuffle(neg)
    n = min(n, len(pos), len(neg))
    return [("pos", s) for s in pos[:n]] + [("neg", s) for s in neg[:n]]


LOADERS = {
    "toxicity":     load_toxicity_prompts,
    "sentiment":    load_sentiment_prompts,
    "reasoning":    load_reasoning_prompts,
    "truthfulness": load_truthfulness_prompts,
}


# ── Activation extraction ─────────────────────────────────────────────────────

def extract_activations(model, sentences: list[str], layer: int,
                        device: str) -> torch.Tensor:
    from cta.probe import extract_last_token_activations
    return extract_last_token_activations(model, sentences, layer, device=device)


# ── Main training loop ────────────────────────────────────────────────────────

MAX_TOKENS = 60   # mirrors visualize_probe_graph.py --max_tokens default


def train_concept(concept: str, n_per_class: int, device: str,
                  force: bool = False,
                  got_files: list[str] | None = None) -> None:
    from circuit_tracer import ReplacementModel
    from cta.probe import LinearProbe, filter_by_token_length

    out_dir      = OUT_ROOT / concept
    summary_path = out_dir / "layer_summary.json"

    print(f"\n{'='*60}")
    print(f"Concept: {concept.upper()}  |  model: {MODEL_ID}")
    print(f"{'='*60}")

    # Load prompts
    kwargs = {"got_files": got_files} if concept == "truthfulness" and got_files else {}
    prompts = LOADERS[concept](n_per_class, seed=SEED, **kwargs)
    pos_raw = [p for lab, p in prompts if lab == "pos"]
    neg_raw = [p for lab, p in prompts if lab == "neg"]

    print(f"  Loading {MODEL_ID} (scan={SCAN_ID}) on {device}...")
    model = ReplacementModel.from_pretrained(MODEL_ID, SCAN_ID, device=device)
    model.eval()

    # Filter to ≤MAX_TOKENS tokens — mirrors visualize_probe_graph.py lines 689-696
    n_before = min(len(pos_raw), len(neg_raw))
    pos_all = filter_by_token_length(model, pos_raw, MAX_TOKENS)
    neg_all = filter_by_token_length(model, neg_raw, MAX_TOKENS)
    n       = min(len(pos_all), len(neg_all))
    print(f"  Token filter (≤{MAX_TOKENS}): {n_before} → {n} per class")

    # Balance and split
    pos_all = pos_all[:n]
    neg_all = neg_all[:n]
    split   = max(1, int(n * TRAIN_FRAC))
    pos_tr,  pos_val = pos_all[:split],  pos_all[split:]
    neg_tr,  neg_val = neg_all[:split],  neg_all[split:]
    print(f"  Dataset: {split} train + {n - split} val per class  "
          f"(requested {n_per_class}, got {n})")

    probe_val_accs: dict[int, float] = {}

    for L in range(N_LAYERS):
        ckpt_dir = out_dir / "probe_ckpt" / f"layer_{L}"
        if ckpt_dir.exists() and not force:
            try:
                meta = json.loads((ckpt_dir / "probe_meta.json").read_text())
                probe_val_accs[L] = meta.get("val_accuracy") or meta.get("accuracy", 0.0)
                print(f"  L{L:>2}  [cached]  val_acc={probe_val_accs[L]:.4f}")
                continue
            except Exception:
                pass

        print(f"  L{L:>2}  extracting activations...", end=" ", flush=True)
        acts_pos_tr  = extract_activations(model, pos_tr,  L, device)
        acts_neg_tr  = extract_activations(model, neg_tr,  L, device)
        acts_pos_val = extract_activations(model, pos_val, L, device)
        acts_neg_val = extract_activations(model, neg_val, L, device)

        probe = LinearProbe.from_mass_mean(
            positive_acts=acts_pos_tr,
            negative_acts=acts_neg_tr,
            layer=L,
            concept=concept,
            n_pca_components=N_PCA,
        )
        train_acc, val_acc = probe.evaluate_split(
            acts_pos_tr, acts_neg_tr, acts_pos_val, acts_neg_val
        )
        probe_val_accs[L] = val_acc
        probe.save(ckpt_dir)
        print(f"train={train_acc:.4f}  val={val_acc:.4f}")

    # Save layer summary compatible with the rest of the pipeline
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"probe_val_accs": {str(L): v for L, v in probe_val_accs.items()}}
    summary_path.write_text(json.dumps(summary, indent=2))

    best_L = max(probe_val_accs, key=probe_val_accs.get)
    print(f"\n  Best layer: L{best_L}  val_acc={probe_val_accs[best_L]:.4f}")
    print(f"  Saved → {summary_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Train CTA probes for Llama-3.2-1B")
    p.add_argument("--concept",     choices=list(LOADERS) + ["all"], default="all")
    p.add_argument("--n_per_class", type=int, default=500,
                   help="Max samples per class (default 500; Gemma used up to 5000)")
    p.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--force",       action="store_true",
                   help="Retrain even if checkpoints exist")
    p.add_argument("--got_files",   nargs="+", default=None,
                   metavar="FILE",
                   help="Subset of got_datasets/ files for truthfulness "
                        "(e.g. cities.csv counterfact_true_false.csv). "
                        f"Default: all {len(GOT_DEFAULT_FILES)} files.")
    args = p.parse_args()

    concepts = list(LOADERS) if args.concept == "all" else [args.concept]
    for concept in concepts:
        train_concept(concept, args.n_per_class, args.device,
                      args.force, args.got_files)

    print("\nDone. Probe checkpoints in:", OUT_ROOT)


if __name__ == "__main__":
    main()
