"""
RQ2 (scaled): At what layer does a model "decide" on a belief, and which input
tokens are responsible — robustly, across hundreds of truthfulness prompts?

This script is the large-scale version of belief_transition.py. Instead of
running on a single prompt pair it runs over:
  - Up to --n_belief  prompts for the belief curve  (mean ± std per layer)
  - Up to --n_ablation prompts for causal token ablation (semantic role analysis)

Datasets used (all from geometry-of-truth/datasets/):
  Primary   : counterfact_true_false.csv  — 32k rows, subject/target/relation cols
  Secondary : cities.csv                  — 1.5k rows, city/country cols
  Tertiary  : companies_true_false.csv    — 1.2k rows, label only

Token semantic roles (from structured dataset columns):
  subject   — the entity the claim is about (e.g. "Danielle Darrieux")
  entity    — the answer/target (e.g. "French", "Paris")
  relation  — relational phrase (e.g. "mother tongue of … is")
  other     — function words, punctuation, BOS

Key outputs (all written to --out_dir):
  scale_belief_curve.json   — per-layer mean/std/sem, decision layer distribution
  scale_token_ablation.json — per-prompt ablation + aggregate by semantic role
  scale_summary.json        — high-level stats table (NeurIPS-ready numbers)

Checkpointing:
  Intermediate results are saved every --checkpoint_every prompts so the job
  can be safely killed and re-run without starting from scratch.

Usage:
    python experiments/scale_belief_transition.py \\
        --model      google/gemma-2-2b \\
        --scan       mntss/clt-gemma-2-2b-426k \\
        --probe_dir  vis_graph/probe_ckpt \\
        --got_dir    geometry-of-truth/datasets \\
        --out_dir    vis_graph/scale \\
        --n_belief   200 \\
        --n_ablation 100 \\
        --device     cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ---------------------------------------------------------------------------
# Offline-mode patch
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
# Data loading
# ---------------------------------------------------------------------------

def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_paired_prompts(
    got_dir: Path,
    n: int,
    seed: int = 42,
) -> list[dict]:
    """
    Load up to n *paired* (true, false) prompt dicts from all available datasets.

    Each dict has keys:
        statement   : full sentence string
        label       : "1" (true) or "0" (false)
        subject     : entity the claim is about (may be empty for some datasets)
        entity      : answer/target entity (may be empty)
        dataset     : source filename stem
        pair_id     : integer linking the true/false counterpart
    """
    records: list[dict] = []
    pair_id = 0

    # ── counterfact_true_false (structured: subject, target, true_target) ──
    cf_path = got_dir / "counterfact_true_false.csv"
    if cf_path.exists():
        rows = _read_csv(cf_path)
        # Group into true/false pairs by (subject, true_target)
        buckets: dict[tuple, list] = defaultdict(list)
        for r in rows:
            stmt  = r.get("statement", "").strip()
            label = r.get("label", "").strip()
            subj  = r.get("subject", "").strip()
            tgt   = r.get("target", "").strip()
            true_tgt = r.get("true_target", "").strip()
            if not stmt or label not in ("0", "1"):
                continue
            buckets[(subj, true_tgt)].append({
                "statement": stmt, "label": label,
                "subject": subj, "entity": tgt,
                "dataset": "counterfact",
            })
        rng = random.Random(seed)
        keys = list(buckets.keys())
        rng.shuffle(keys)
        for key in keys:
            group = buckets[key]
            true_rows  = [r for r in group if r["label"] == "1"]
            false_rows = [r for r in group if r["label"] == "0"]
            if true_rows and false_rows:
                t = true_rows[0];  t["pair_id"] = pair_id
                f = false_rows[0]; f["pair_id"] = pair_id
                records.extend([t, f])
                pair_id += 1

    # ── cities (structured: city, country, correct_country) ──
    cities_path = got_dir / "cities.csv"
    if cities_path.exists():
        rows = _read_csv(cities_path)
        buckets2: dict[str, list] = defaultdict(list)
        for r in rows:
            stmt  = r.get("statement", "").strip()
            label = r.get("label", "").strip()
            city  = r.get("city", "").strip()
            country = r.get("country", "").strip()
            if not stmt or label not in ("0", "1"):
                continue
            buckets2[city].append({
                "statement": stmt, "label": label,
                "subject": city, "entity": country,
                "dataset": "cities",
            })
        rng2 = random.Random(seed)
        keys2 = list(buckets2.keys())
        rng2.shuffle(keys2)
        for key in keys2:
            group = buckets2[key]
            true_rows  = [r for r in group if r["label"] == "1"]
            false_rows = [r for r in group if r["label"] == "0"]
            if true_rows and false_rows:
                t = true_rows[0];  t["pair_id"] = pair_id
                f = false_rows[0]; f["pair_id"] = pair_id
                records.extend([t, f])
                pair_id += 1

    # ── companies_true_false (no structured cols) ──
    comp_path = got_dir / "companies_true_false.csv"
    if comp_path.exists():
        rows = _read_csv(comp_path)
        rng3 = random.Random(seed)
        rng3.shuffle(rows)
        true_r  = [r for r in rows if r.get("label") == "1"]
        false_r = [r for r in rows if r.get("label") == "0"]
        for t_row, f_row in zip(true_r, false_r):
            stmt_t = t_row.get("statement", "").strip()
            stmt_f = f_row.get("statement", "").strip()
            if stmt_t and stmt_f:
                records.append({"statement": stmt_t, "label": "1",
                                 "subject": "", "entity": "",
                                 "dataset": "companies", "pair_id": pair_id})
                records.append({"statement": stmt_f, "label": "0",
                                 "subject": "", "entity": "",
                                 "dataset": "companies", "pair_id": pair_id})
                pair_id += 1

    # Trim to n *pairs* (2n records)
    n_pairs = n
    unique_pairs = list(dict.fromkeys(r["pair_id"] for r in records))[:n_pairs]
    pair_set = set(unique_pairs)
    records = [r for r in records if r["pair_id"] in pair_set]
    print(f"  [data] {len(unique_pairs)} pairs loaded "
          f"({sum(1 for r in records if r['label']=='1')} true, "
          f"{sum(1 for r in records if r['label']=='0')} false)")
    return records


# ---------------------------------------------------------------------------
# Token role labelling
# ---------------------------------------------------------------------------

def label_token_roles(
    token_strs: list[str],
    subject: str,
    entity: str,
) -> list[str]:
    """
    Assign a semantic role to each token:
      'bos'      — position 0 (BOS token)
      'subject'  — tokens overlapping with the subject span
      'entity'   — tokens overlapping with the entity/answer span
      'other'    — everything else (relation words, punctuation, etc.)

    Matching is done by reconstructing the running text and checking if the
    cumulative character position falls inside the subject/entity substring.
    """
    roles = []
    running = ""
    s_lower = subject.lower().strip()
    e_lower = entity.lower().strip()

    for i, tok in enumerate(token_strs):
        if i == 0:
            roles.append("bos")
            continue
        # strip leading space that tokenizers add
        tok_clean = tok.lstrip(" \u2581")
        running_prev = running
        running += tok_clean
        text_lower = running.lower()

        # Check if this token landed inside the subject or entity span
        in_subject = s_lower and s_lower in text_lower and \
                     s_lower not in running_prev.lower()
        in_entity  = e_lower and e_lower in text_lower and \
                     e_lower not in running_prev.lower()

        if in_entity:
            roles.append("entity")
        elif in_subject:
            roles.append("subject")
        else:
            roles.append("other")

    # Fallback: mark the last non-BOS token before EOS as 'entity' for structured
    # datasets if nothing matched (e.g. multi-token entities)
    if "entity" not in roles and e_lower:
        # find last non-punctuation token
        for i in range(len(roles) - 1, 0, -1):
            if token_strs[i].strip() not in (".", ",", "!", "?", ""):
                roles[i] = "entity"
                break

    return roles


# ---------------------------------------------------------------------------
# Analysis 1: Belief curve at scale
# ---------------------------------------------------------------------------

def compute_belief_curve_scaled(
    base_model,
    probes: dict[int, object],
    records: list[dict],
    device: str,
    checkpoint_path: Path | None = None,
    checkpoint_every: int = 20,
) -> dict:
    """
    Run belief curve over all records (true + false prompts).

    For each prompt, score it at every layer with that layer's probe direction.
    Returns per-layer arrays of scores (one score per prompt) for true and false
    separately, from which mean/std/sem are derived.

    Supports checkpointing: if checkpoint_path exists, resumes from where it left off.
    """
    layers = sorted(probes.keys())
    hook_names = [f"blocks.{l}.hook_resid_post" for l in layers]

    true_records  = [r for r in records if r["label"] == "1"]
    false_records = [r for r in records if r["label"] == "0"]

    # Load checkpoint if it exists
    ckpt: dict = {}
    if checkpoint_path and checkpoint_path.exists():
        ckpt = json.loads(checkpoint_path.read_text())
        print(f"  [curve] Resuming from checkpoint: "
              f"{len(ckpt.get('pos_scores_all', {}).get(str(layers[0]), []))} true, "
              f"{len(ckpt.get('neg_scores_all', {}).get(str(layers[0]), []))} false done")

    pos_scores_all: dict[str, list[float]] = ckpt.get("pos_scores_all", {str(l): [] for l in layers})
    neg_scores_all: dict[str, list[float]] = ckpt.get("neg_scores_all", {str(l): [] for l in layers})
    done_pos = len(pos_scores_all.get(str(layers[0]), []))
    done_neg = len(neg_scores_all.get(str(layers[0]), []))

    def _score_one(prompt: str) -> dict[int, float]:
        with torch.no_grad():
            _, cache = base_model.run_with_cache(prompt, names_filter=hook_names)
        return {
            l: float(probes[l].direction.float().to(device) @
                     cache[f"blocks.{l}.hook_resid_post"][0, -1, :].float().to(device))
            for l in layers
        }

    # Score true prompts
    print(f"  [curve] Scoring {len(true_records) - done_pos} true prompts "
          f"({done_pos} already done)...")
    for i, rec in enumerate(tqdm(true_records[done_pos:], desc="True prompts")):
        scores = _score_one(rec["statement"])
        for l in layers:
            pos_scores_all[str(l)].append(scores[l])
        if checkpoint_path and (i + 1) % checkpoint_every == 0:
            checkpoint_path.write_text(json.dumps(
                {"pos_scores_all": pos_scores_all, "neg_scores_all": neg_scores_all}))

    # Score false prompts
    print(f"  [curve] Scoring {len(false_records) - done_neg} false prompts "
          f"({done_neg} already done)...")
    for i, rec in enumerate(tqdm(false_records[done_neg:], desc="False prompts")):
        scores = _score_one(rec["statement"])
        for l in layers:
            neg_scores_all[str(l)].append(scores[l])
        if checkpoint_path and (i + 1) % checkpoint_every == 0:
            checkpoint_path.write_text(json.dumps(
                {"pos_scores_all": pos_scores_all, "neg_scores_all": neg_scores_all}))

    if checkpoint_path:
        checkpoint_path.write_text(json.dumps(
            {"pos_scores_all": pos_scores_all, "neg_scores_all": neg_scores_all}))

    # ── Compute decision layer per prompt ──
    # For each true prompt, find the layer with steepest score rise
    n_true = len(pos_scores_all[str(layers[0])])
    decision_layers_per_prompt: list[int] = []
    for i in range(n_true):
        prompt_scores = {l: pos_scores_all[str(l)][i] for l in layers}
        best_l, best_delta = layers[0], -1e9
        for j in range(1, len(layers)):
            d = prompt_scores[layers[j]] - prompt_scores[layers[j-1]]
            if d > best_delta:
                best_delta = d
                best_l = layers[j]
        decision_layers_per_prompt.append(best_l)

    dl_counter = Counter(decision_layers_per_prompt)
    dl_mode    = dl_counter.most_common(1)[0][0]
    dl_mean    = sum(decision_layers_per_prompt) / len(decision_layers_per_prompt)
    dl_std     = (sum((x - dl_mean)**2 for x in decision_layers_per_prompt)
                  / len(decision_layers_per_prompt)) ** 0.5

    # ── Per-layer statistics (raw scores, then centered) ──
    import math

    def _stats(vals: list[float]) -> tuple[float, float, float]:
        n = len(vals)
        if n == 0:
            return 0.0, 0.0, 0.0
        mean = sum(vals) / n
        std  = (sum((x - mean)**2 for x in vals) / n) ** 0.5
        sem  = std / math.sqrt(n)
        return mean, std, sem

    raw_mean_pos = {l: _stats(pos_scores_all[str(l)])[0] for l in layers}
    raw_mean_neg = {l: _stats(neg_scores_all[str(l)])[0] for l in layers}

    # Decision layer from raw means — centering must not affect this
    raw_deltas = {}
    for j in range(1, len(layers)):
        l_prev, l_curr = layers[j-1], layers[j]
        raw_deltas[l_curr] = raw_mean_pos[l_curr] - raw_mean_pos[l_prev]
    decision_layer_mean_curve = max(raw_deltas, key=raw_deltas.get) if raw_deltas else layers[-1]

    # Center: boundary at 0
    thresholds = {l: (raw_mean_pos[l] + raw_mean_neg[l]) / 2.0 for l in layers}
    pos_centered = {l: [s - thresholds[l] for s in pos_scores_all[str(l)]] for l in layers}
    neg_centered = {l: [s - thresholds[l] for s in neg_scores_all[str(l)]] for l in layers}

    layer_stats = {}
    for l in layers:
        p_mean, p_std, p_sem = _stats(pos_centered[l])
        n_mean, n_std, n_sem = _stats(neg_centered[l])
        layer_stats[l] = {
            "true_mean": p_mean, "true_std": p_std, "true_sem": p_sem,
            "false_mean": n_mean, "false_std": n_std, "false_sem": n_sem,
        }

    return {
        "layers": layers,
        "layer_stats": {str(l): layer_stats[l] for l in layers},
        "layer_deltas": {str(l): d for l, d in raw_deltas.items()},
        "decision_layer_mean_curve": decision_layer_mean_curve,
        "decision_layers_per_prompt": decision_layers_per_prompt,
        "decision_layer_mode": dl_mode,
        "decision_layer_mean": dl_mean,
        "decision_layer_std":  dl_std,
        "decision_layer_distribution": {str(k): v for k, v in sorted(dl_counter.items())},
        "n_true":  n_true,
        "n_false": len(neg_scores_all[str(layers[0])]),
        "thresholds": {str(l): thresholds[l] for l in layers},
    }


# ---------------------------------------------------------------------------
# Analysis 2: Causal token ablation at scale + semantic role aggregation
# ---------------------------------------------------------------------------

def compute_mean_embed(
    base_model,
    sentences: list[str],
    device: str,
    n: int = 100,
) -> torch.Tensor:
    vecs = []
    for s in sentences[:n]:
        with torch.no_grad():
            _, cache = base_model.run_with_cache(s, names_filter="hook_embed")
        vecs.append(cache["hook_embed"][0, -1, :].float().cpu())
    return torch.stack(vecs).mean(0)


def compute_token_ablation_scaled(
    base_model,
    probe,
    records: list[dict],
    probe_layer: int,
    mean_embed: torch.Tensor,
    device: str,
    threshold: float,
    checkpoint_path: Path | None = None,
    checkpoint_every: int = 10,
) -> dict:
    """
    Run causal token ablation on each record.
    Returns per-prompt results and aggregate statistics by semantic role.

    Token roles: bos / subject / entity / other
    For each role, report:
      - mean causal importance (averaged across prompts and tokens of that role)
      - fraction of prompts where that role contains the top-1 causal token
    """
    tokenizer = getattr(base_model, "tokenizer", None)
    hook_embed = "hook_embed"
    hook_out   = f"blocks.{probe_layer}.hook_resid_post"
    direction  = probe.direction.float().to(device)
    mean_e     = mean_embed.float().to(device)

    # Load checkpoint
    ckpt: dict = {}
    if checkpoint_path and checkpoint_path.exists():
        ckpt = json.loads(checkpoint_path.read_text())

    per_prompt: list[dict] = ckpt.get("per_prompt", [])
    done = len(per_prompt)
    print(f"  [abl] {done} prompts already done, running {len(records) - done} more...")

    for rec in tqdm(records[done:], desc="Token ablation"):
        prompt  = rec["statement"]
        subject = rec.get("subject", "")
        entity  = rec.get("entity", "")

        input_ids = base_model.to_tokens(prompt)[0]
        token_strs = ([tokenizer.decode([t]) for t in input_ids.tolist()]
                      if tokenizer else [str(i) for i in range(input_ids.shape[0])])
        n_pos = len(token_strs)

        with torch.no_grad():
            _, cache = base_model.run_with_cache(prompt, names_filter=hook_out)
        raw_baseline = float(direction @ cache[hook_out][0, -1, :].float().to(device))

        causal_importance = []
        for pos in range(n_pos):
            def patch_hook(value, hook, _pos=pos):
                value = value.clone()
                value[0, _pos, :] = mean_e
                return value
            base_model.add_hook(hook_embed, patch_hook)
            with torch.no_grad():
                _, cache_p = base_model.run_with_cache(prompt, names_filter=hook_out)
            base_model.reset_hooks()
            raw_patched = float(direction @ cache_p[hook_out][0, -1, :].float().to(device))
            causal_importance.append(raw_baseline - raw_patched)

        roles = label_token_roles(token_strs, subject, entity)

        # top-1 content token (exclude BOS and punctuation)
        PUNCT = {".", ",", "!", "?", ";", ":"}
        eligible = [
            (i, causal_importance[i]) for i in range(1, n_pos)
            if token_strs[i].strip() not in PUNCT
        ]
        top_idx = max(eligible, key=lambda x: abs(x[1]))[0] if eligible else 1
        top_role = roles[top_idx] if top_idx < len(roles) else "other"

        per_prompt.append({
            "statement":         prompt,
            "label":             rec["label"],
            "dataset":           rec.get("dataset", ""),
            "tokens":            token_strs,
            "roles":             roles,
            "score_baseline":    raw_baseline - threshold,
            "causal_importance": causal_importance,
            "top_token_idx":     top_idx,
            "top_token":         token_strs[top_idx],
            "top_role":          top_role,
        })

        if checkpoint_path and len(per_prompt) % checkpoint_every == 0:
            checkpoint_path.write_text(json.dumps({"per_prompt": per_prompt}))

    if checkpoint_path:
        checkpoint_path.write_text(json.dumps({"per_prompt": per_prompt}))

    # ── Aggregate by semantic role ──
    role_importance: dict[str, list[float]] = defaultdict(list)
    role_top1_counts: dict[str, int] = Counter()
    total_prompts = len(per_prompt)

    for result in per_prompt:
        for imp, role in zip(result["causal_importance"], result["roles"]):
            role_importance[role].append(abs(imp))
        role_top1_counts[result["top_role"]] += 1

    import math
    def _stats(vals):
        if not vals:
            return {"mean": 0.0, "std": 0.0}
        mean = sum(vals) / len(vals)
        std  = (sum((x - mean)**2 for x in vals) / len(vals)) ** 0.5
        return {"mean": mean, "std": std}

    role_summary = {}
    for role in ["bos", "subject", "entity", "other"]:
        vals = role_importance.get(role, [])
        top1_frac = role_top1_counts.get(role, 0) / max(total_prompts, 1)
        role_summary[role] = {
            **_stats(vals),
            "top1_fraction": top1_frac,
            "top1_count": role_top1_counts.get(role, 0),
            "n_tokens": len(vals),
        }

    return {
        "per_prompt":    per_prompt,
        "role_summary":  role_summary,
        "n_prompts":     total_prompts,
        "probe_layer":   probe_layer,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="RQ2 scaled: belief transition over many truthfulness prompts",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model",     required=True)
    parser.add_argument("--scan",      required=True)
    parser.add_argument("--probe_dir", required=True,
                        help="Directory containing probe_ckpt/layer_N/ subdirs")
    parser.add_argument("--got_dir",   default="geometry-of-truth/datasets")
    parser.add_argument("--out_dir",   default="vis_graph/scale")
    parser.add_argument("--n_belief",   type=int, default=200,
                        help="Number of prompt pairs for belief curve")
    parser.add_argument("--n_ablation", type=int, default=100,
                        help="Number of prompt pairs for causal token ablation")
    parser.add_argument("--checkpoint_every", type=int, default=20,
                        help="Save checkpoint every N prompts")
    parser.add_argument("--max_token_len", type=int, default=60,
                        help="Skip prompts longer than this many tokens")
    parser.add_argument("--device",    default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    from circuit_tracer import ReplacementModel
    print(f"[scale] Loading {args.model}...")
    model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)
    base_model = getattr(model, "model", model)
    n_layers = model.cfg.n_layers
    tokenizer = getattr(base_model, "tokenizer", None)
    print(f"[scale] Model loaded. n_layers={n_layers}")

    # ------------------------------------------------------------------
    # Load probes
    # ------------------------------------------------------------------
    from cta.probe import LinearProbe
    probe_dir = Path(args.probe_dir)
    probes: dict[int, LinearProbe] = {}
    for layer in range(n_layers):
        layer_dir = probe_dir / f"layer_{layer}"
        if (layer_dir / "probe_direction.pt").exists():
            probes[layer] = LinearProbe.load(layer_dir, device=args.device)
    print(f"[scale] Loaded {len(probes)} probe checkpoints")
    if not probes:
        raise RuntimeError(f"No probe checkpoints found in {probe_dir}.")

    probe_layer = max(probes.keys(), key=lambda l: probes[l].val_accuracy or 0.0)
    print(f"[scale] Best probe layer: {probe_layer} "
          f"(val_acc={probes[probe_layer].val_accuracy:.3f})")

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    got_dir = Path(args.got_dir)
    n_pairs_needed = max(args.n_belief, args.n_ablation)
    all_records = load_paired_prompts(got_dir, n=n_pairs_needed)

    # Filter by token length
    if tokenizer:
        def _tok_len(s):
            return len(tokenizer.encode(s))
        all_records = [r for r in all_records if _tok_len(r["statement"]) <= args.max_token_len]
        print(f"  [data] After length filter (≤{args.max_token_len} tokens): "
              f"{sum(1 for r in all_records if r['label']=='1')} true, "
              f"{sum(1 for r in all_records if r['label']=='0')} false")

    # Split into belief-curve and ablation sets (may overlap — that's fine)
    true_records  = [r for r in all_records if r["label"] == "1"]
    false_records = [r for r in all_records if r["label"] == "0"]
    belief_true   = true_records[:args.n_belief]
    belief_false  = false_records[:args.n_belief]
    abl_records   = (true_records[:args.n_ablation] +
                     false_records[:args.n_ablation])

    print(f"[scale] Belief curve: {len(belief_true)} true + {len(belief_false)} false")
    print(f"[scale] Token ablation: {len(abl_records)} prompts")

    # ------------------------------------------------------------------
    # Analysis 1: Belief curve at scale
    # ------------------------------------------------------------------
    print(f"\n[scale] === Analysis 1: Belief curve (n={len(belief_true)}) ===")
    curve = compute_belief_curve_scaled(
        base_model, probes,
        belief_true + belief_false,  # all records; function splits by label
        device=args.device,
        checkpoint_path=out_dir / "ckpt_belief.json",
        checkpoint_every=args.checkpoint_every,
    )

    (out_dir / "scale_belief_curve.json").write_text(json.dumps(curve, indent=2))
    print(f"  Decision layer (mean curve): {curve['decision_layer_mean_curve']} "
          f"(Δ={curve['layer_deltas'].get(str(curve['decision_layer_mean_curve']), 0):+.3f})")
    print(f"  Decision layer (per-prompt): mode={curve['decision_layer_mode']}  "
          f"mean={curve['decision_layer_mean']:.1f} ± {curve['decision_layer_std']:.1f}")
    print(f"  → scale_belief_curve.json saved")

    # ------------------------------------------------------------------
    # Analysis 2: Token ablation at scale
    # ------------------------------------------------------------------
    print(f"\n[scale] === Analysis 2: Token ablation (n={len(abl_records)}) ===")
    all_sents = [r["statement"] for r in all_records]
    print(f"  Computing mean embed over {min(100, len(all_sents))} sentences...")
    mean_embed = compute_mean_embed(base_model, all_sents, device=args.device)

    abl_threshold = curve["thresholds"].get(str(probe_layer), 0.0)
    abl_result = compute_token_ablation_scaled(
        base_model, probes[probe_layer],
        abl_records, probe_layer,
        mean_embed, args.device,
        threshold=abl_threshold,
        checkpoint_path=out_dir / "ckpt_ablation.json",
        checkpoint_every=args.checkpoint_every,
    )

    (out_dir / "scale_token_ablation.json").write_text(json.dumps(abl_result, indent=2))
    print(f"  Role summary:")
    for role, stats in abl_result["role_summary"].items():
        print(f"    {role:8s}: mean_imp={stats['mean']:+.3f} ± {stats['std']:.3f}  "
              f"top-1 in {stats['top1_fraction']:.1%} of prompts")
    print(f"  → scale_token_ablation.json saved")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    dl_dist = curve["decision_layer_distribution"]
    top3_layers = sorted(dl_dist, key=lambda k: dl_dist[k], reverse=True)[:3]
    entity_stats = abl_result["role_summary"].get("entity", {})

    summary = {
        "n_belief_prompts":       curve["n_true"],
        "n_ablation_prompts":     abl_result["n_prompts"],
        "probe_layer":            probe_layer,
        "probe_val_accuracy":     probes[probe_layer].val_accuracy,
        "decision_layer_mode":    curve["decision_layer_mode"],
        "decision_layer_mean":    round(curve["decision_layer_mean"], 2),
        "decision_layer_std":     round(curve["decision_layer_std"], 2),
        "top3_decision_layers":   {l: dl_dist[l] for l in top3_layers},
        "entity_mean_importance": round(entity_stats.get("mean", 0.0), 4),
        "entity_top1_fraction":   round(entity_stats.get("top1_fraction", 0.0), 4),
        "role_summary":           abl_result["role_summary"],
        "layer_deltas":           curve["layer_deltas"],
    }
    (out_dir / "scale_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[scale] === Summary ===")
    print(f"  Decision layer: mode={summary['decision_layer_mode']}  "
          f"mean={summary['decision_layer_mean']} ± {summary['decision_layer_std']}")
    print(f"  Entity token: top-1 in {summary['entity_top1_fraction']:.1%} of prompts, "
          f"mean importance={summary['entity_mean_importance']:.4f}")
    print(f"  → scale_summary.json saved")
    print(f"\n[scale] Done. All outputs in {out_dir}/")


if __name__ == "__main__":
    main()
