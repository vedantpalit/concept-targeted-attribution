"""
Causal Validation of Truthfulness Circuit via Constrained Patching

Four experiments, run in order:

  1. Ablation (M=0)
       Zero out each supernode's feature activations via constrained patching.
       Measure probe score drop on true and false statements separately.
       Prediction: ablating Supernode 2 (pro-truth discriminators) should
       drop the gap (A_true - A_false) most; ablating Supernode 3 (scaffolding)
       should drop the absolute probe score equally on both.

  2. Cross-statement transfer
       Take feature activations from a TRUE statement, inject them into the
       forward pass of the paired FALSE statement (Supernode 2 features only).
       If these features carry the truth signal, the false statement's probe
       score should move toward the true statement's score.

  3. Linearity (M sweep)
       Sweep M in {0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0} for Supernode 2.
       Plot actual probe score change vs. predicted change (M-1)*sum_j(a_j * cos_j).
       Deviation from linearity reveals where the local linear approximation breaks.

  4. Faithfulness / completeness decomposition
       Compare:
         (a) joint intervention: patch all core features together
         (b) sum of individual interventions: patch one at a time, sum deltas
         (c) actual probe score change (reference)
       If joint ≈ actual  → attribution graph is complete.
       If joint ≈ sum ind → the mechanism is linear (no interaction terms).

Constrained patching (following Anthropic's description):
  For feature j encoded at enc_layer, with activation a_j and multiplier M:
    delta_k = (M - 1) * a_j * d_j[k]   for k in [enc_layer, probe_layer]
  Add these deltas to the residual stream via TransformerLens hooks, then
  read the probe score at probe_layer.

  This does NOT recompute MLP outputs within the patching range, so
  second-order effects inside the range are suppressed ("constrained").

Usage:
    python experiments/causal_validation.py \\
        --model       google/gemma-2-2b \\
        --scan        mntss/clt-gemma-2-2b-426k \\
        --probe       vis_graph/probe_best \\
        --got_dir     geometry-of-truth/datasets \\
        --out_dir     vis_graph/causal_validation \\
        --n_pairs     50 \\
        --device      cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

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
# Supernodes (from feature labeling + decoder alignment analysis)
# ---------------------------------------------------------------------------

# Supernode 1: Anti-truth suppressors (large negative δ, fire broadly)
SUPERNODE_1 = [
    (1, 3148),   # subword entity tokens, promotes code tokens, δ=-5.69
    (0, 7081),   # possessives / 'has', promotes <bos>, δ=-4.16
    (1, 3872),   # relational predicates, promotes <bos>, δ=-2.21
    (0, 4135),   # commas in enumeration, δ=-0.82
]

# Supernode 2: Pro-truth archaic-English discriminators (positive δ)
SUPERNODE_2 = [
    (7,  8836),  # proper noun starts, promotes 18c English tokens, δ=+1.37
    (10, 6146),  # compound entity prefixes, δ=+1.17
    (9,  3396),  # capitalized content words, δ=+0.83
    (8,  8388),  # proper noun starts, δ=+0.80
    (14, 9117),  # international proper noun subwords, δ=+0.36
]

# Supernode 3: Sentence-boundary scaffolding (high cos_sim, near-zero δ)
SUPERNODE_3 = [
    (13, 10283),  # general-knowledge '.' detector, cos=0.217
    (0,  9784),   # sentence-final '.', cos=0.179
    (0,  9147),   # abbreviated/complex sentence '.', cos=0.139
    (4,  6461),   # superlative statement '.', cos=0.129
    (6,  7607),   # location statement '.', cos=0.083
]

SUPERNODES = {
    # gap_change = +0.127 in causal validation → fires more on FALSE, narrows gap
    "supernode_1_gap_reducers": SUPERNODE_1,
    # gap_change = -0.017 ≈ 0 → geometrically aligned with probe but NOT discriminating
    "supernode_2_entity_aligned": SUPERNODE_2,
    # gap_change = -0.329 → strongest discriminator (fires more on TRUE)
    "supernode_3_discriminators": SUPERNODE_3,
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_paired_prompts(got_dir: Path, n: int, seed: int = 42) -> list[tuple[str, str]]:
    """Return up to n (true_stmt, false_stmt) pairs."""
    pairs: list[tuple[str, str]] = []
    for fname, subj_col in [
        ("counterfact_true_false.csv", "subject"),
        ("cities.csv", "city"),
    ]:
        path = got_dir / fname
        if not path.exists():
            continue
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        buckets: dict[str, dict] = defaultdict(lambda: {"true": None, "false": None})
        for r in rows:
            stmt  = r.get("statement", "").strip()
            label = r.get("label", "").strip()
            key   = r.get(subj_col, r.get("subject", "")).strip()
            if not stmt or label not in ("0", "1") or not key:
                continue
            if label == "1" and buckets[key]["true"] is None:
                buckets[key]["true"] = stmt
            elif label == "0" and buckets[key]["false"] is None:
                buckets[key]["false"] = stmt
        for _, d in buckets.items():
            if d["true"] and d["false"]:
                pairs.append((d["true"], d["false"]))
    rng = random.Random(seed)
    rng.shuffle(pairs)
    return pairs[:n]


# ---------------------------------------------------------------------------
# Net decoder direction (same probe_layer cutoff as decoder_alignment.py)
# ---------------------------------------------------------------------------

def get_decoder_vectors(clt, enc_layer: int, feat_idx: int, probe_layer: int
                        ) -> torch.Tensor:
    """
    Returns (n_output_layers_relevant, d_model) — only output layers up to probe_layer.
    Row k corresponds to residual layer enc_layer + k.
    """
    dec = clt._get_decoder_vectors(
        enc_layer,
        torch.tensor([feat_idx], dtype=torch.long)
    )[0]  # (n_output_layers, d_model)
    if probe_layer >= enc_layer:
        n_relevant = probe_layer - enc_layer + 1
        dec = dec[:n_relevant]
    return dec.float()


# ---------------------------------------------------------------------------
# Get feature activations from a forward pass
# ---------------------------------------------------------------------------

def get_feature_activations(model, prompt: str, features: list[tuple[int, int]]
                             ) -> dict[tuple[int, int], float]:
    """
    Run a standard forward pass and read CLT feature activations for
    the given (enc_layer, feat_idx) pairs at the LAST token position.

    Returns dict {(enc_layer, feat_idx): activation_value}.
    """
    input_ids = model.ensure_tokenized(prompt)
    ctx = model.setup_attribution(input_ids)

    batch_size = 512
    with ctx.install_hooks(model):
        with torch.no_grad():
            residual = model.forward(
                input_ids.expand(batch_size, -1),
                stop_at_layer=model.cfg.n_layers
            )

    activation_matrix = ctx.activation_matrix
    active_features = activation_matrix.indices()  # (3, nnz): [layer, pos, feat]
    values = activation_matrix.values()             # (nnz,)

    n_pos = input_ids.shape[-1]
    last_pos = n_pos - 1

    # Build lookup: (enc_layer, feat_idx) -> activation at last position
    result = {}
    feat_set = set(features)
    for i in range(activation_matrix._nnz()):
        layer = int(active_features[0, i].item())
        pos   = int(active_features[1, i].item())
        feat  = int(active_features[2, i].item())
        if pos == last_pos and (layer, feat) in feat_set:
            result[(layer, feat)] = float(values[i].item())

    return result


# ---------------------------------------------------------------------------
# Constrained patching
# ---------------------------------------------------------------------------

def _base_model(model):
    """Return the underlying HookedTransformer from a ReplacementModel (or the model itself)."""
    return getattr(model, "model", model)


def constrained_patch(
    model,
    prompt: str,
    probe_dir: torch.Tensor,    # (d_model,) unit norm
    probe_layer: int,
    features: list[tuple[int, int]],
    activations: dict[tuple[int, int], float],
    multiplier: float,
    device: str,
) -> float:
    """
    Apply constrained patching for a set of features and return the resulting
    probe score W_c · h_{probe_layer}[-1].

    For each feature (enc_layer, feat_idx):
      delta_k = (M - 1) * a_j * d_j[k]   for k in [enc_layer, probe_layer]

    These are added to hook_resid_post at each layer in the range via hooks.
    The forward pass re-runs from scratch (no saved activations are reused),
    so MLP outputs are recomputed — but since the patch only adds to the
    residual stream between MLP calls, the MLP at layer enc_layer sees the
    original input, not the patched version. This matches "constrained patching".

    Returns:
        probe_score (float): W_c · h_{probe_layer}[-1] after patching.
    """
    clt = model.transcoders
    base_model = _base_model(model)

    # Pre-compute all deltas per layer
    # layer_deltas[k] = sum of (M-1)*a_j*d_j[k] across all features that output to layer k
    layer_deltas: dict[int, torch.Tensor] = {}

    for (enc_layer, feat_idx) in features:
        a_j = activations.get((enc_layer, feat_idx), 0.0)
        if abs(a_j) < 1e-8:
            continue
        dec = get_decoder_vectors(clt, enc_layer, feat_idx, probe_layer)
        # dec shape: (n_relevant_layers, d_model)
        # row k → residual layer enc_layer + k
        for k in range(dec.shape[0]):
            out_layer = enc_layer + k
            delta = (multiplier - 1.0) * a_j * dec[k].to(device)
            if out_layer not in layer_deltas:
                layer_deltas[out_layer] = torch.zeros_like(delta)
            layer_deltas[out_layer] = layer_deltas[out_layer] + delta

    if not layer_deltas:
        # No active features — just run clean forward pass
        hook_name = f"blocks.{probe_layer}.hook_resid_post"
        input_ids = model.ensure_tokenized(prompt)
        with torch.no_grad():
            _, cache = base_model.run_with_cache(
                model.tokenizer.decode(input_ids), names_filter=hook_name
            )
        h = cache[hook_name][0, -1, :].float().to(device)
        return float(probe_dir @ h)

    # Install additive hooks at each patched layer
    def make_hook(delta_vec: torch.Tensor):
        def hook_fn(value, hook):
            # value: (batch, seq, d_model)
            value[:, -1, :] = value[:, -1, :] + delta_vec.to(value.device)
            return value
        return hook_fn

    hook_name = f"blocks.{probe_layer}.hook_resid_post"
    input_ids = model.ensure_tokenized(prompt)
    text = model.tokenizer.decode(input_ids)

    for layer_idx, delta in layer_deltas.items():
        base_model.add_hook(f"blocks.{layer_idx}.hook_resid_post", make_hook(delta))

    try:
        with torch.no_grad():
            _, cache = base_model.run_with_cache(text, names_filter=hook_name)
    finally:
        base_model.reset_hooks()

    h = cache[hook_name][0, -1, :].float().to(device)
    return float(probe_dir @ h)


def get_clean_probe_score(model, prompt: str, probe_dir: torch.Tensor,
                          probe_layer: int, device: str) -> float:
    """Probe score with no patching."""
    base_model = _base_model(model)
    hook_name = f"blocks.{probe_layer}.hook_resid_post"
    input_ids = model.ensure_tokenized(prompt)
    text = model.tokenizer.decode(input_ids)
    with torch.no_grad():
        _, cache = base_model.run_with_cache(text, names_filter=hook_name)
    h = cache[hook_name][0, -1, :].float().to(device)
    return float(probe_dir @ h)


# ---------------------------------------------------------------------------
# Experiment 1: Ablation (M=0)
# ---------------------------------------------------------------------------

def run_ablation(
    model,
    pairs: list[tuple[str, str]],
    probe_dir: torch.Tensor,
    probe_layer: int,
    device: str,
) -> dict:
    """
    For each supernode, ablate (M=0) and measure:
      - mean probe score on true statements (before/after)
      - mean probe score on false statements (before/after)
      - mean gap change: Δgap = (score_true - score_false)_after - (...)_before
    """
    print(f"\n[causal] === Experiment 1: Ablation (M=0) ===")
    results = {}

    for sn_name, sn_features in SUPERNODES.items():
        print(f"  Ablating {sn_name} ({len(sn_features)} features)...")
        true_before, true_after = [], []
        false_before, false_after = [], []
        n_skip = 0

        for i, (true_stmt, false_stmt) in enumerate(pairs):
            if i % 10 == 0:
                print(f"    pair {i}/{len(pairs)}", flush=True)
            torch.cuda.empty_cache()

            for stmt, score_list_before, score_list_after in [
                (true_stmt, true_before, true_after),
                (false_stmt, false_before, false_after),
            ]:
                ids = model.ensure_tokenized(stmt)
                if ids.shape[-1] > 45:
                    n_skip += 1
                    continue
                try:
                    acts = get_feature_activations(model, stmt, sn_features)
                    s_before = get_clean_probe_score(model, stmt, probe_dir, probe_layer, device)
                    s_after  = constrained_patch(
                        model, stmt, probe_dir, probe_layer,
                        sn_features, acts, multiplier=0.0, device=device,
                    )
                    score_list_before.append(s_before)
                    score_list_after.append(s_after)
                except Exception as e:
                    torch.cuda.empty_cache()
                    print(f"    [warn] {stmt[:40]}: {e}")
                    n_skip += 1

        if not true_before:
            print(f"    [warn] No valid samples for {sn_name}")
            continue

        tb = np.mean(true_before);  ta = np.mean(true_after)
        fb = np.mean(false_before); fa = np.mean(false_after)
        gap_before = tb - fb
        gap_after  = ta - fa

        results[sn_name] = {
            "true_score_before":  round(float(tb), 4),
            "true_score_after":   round(float(ta), 4),
            "true_delta":         round(float(ta - tb), 4),
            "false_score_before": round(float(fb), 4),
            "false_score_after":  round(float(fa), 4),
            "false_delta":        round(float(fa - fb), 4),
            "gap_before":         round(float(gap_before), 4),
            "gap_after":          round(float(gap_after), 4),
            "gap_change":         round(float(gap_after - gap_before), 4),
            "n_pairs":            len(true_before),
            "n_skipped":          n_skip,
        }
        print(f"    {sn_name}:")
        print(f"      true:  {tb:+.3f} → {ta:+.3f}  (Δ={ta-tb:+.3f})")
        print(f"      false: {fb:+.3f} → {fa:+.3f}  (Δ={fa-fb:+.3f})")
        print(f"      gap:   {gap_before:+.3f} → {gap_after:+.3f}  (Δgap={gap_after-gap_before:+.3f})")

    return results


# ---------------------------------------------------------------------------
# Experiment 2: Cross-statement transfer
# ---------------------------------------------------------------------------

def run_transfer(
    model,
    pairs: list[tuple[str, str]],
    probe_dir: torch.Tensor,
    probe_layer: int,
    device: str,
) -> dict:
    """
    For each pair (true_stmt, false_stmt):
      1. Get Supernode 2 activations from TRUE statement.
      2. Inject those activations into the FALSE statement forward pass
         by setting multiplier = a_j_true / a_j_false (or M→∞ if a_j_false≈0).
         Equivalently: patch to target activation a_j_true regardless of a_j_false.
      3. Measure how much the false statement's probe score moves toward
         the true statement's probe score.

    Transfer ratio = (score_false_patched - score_false_clean) /
                     (score_true_clean    - score_false_clean)

    Transfer ratio ≈ 1.0 → full transfer; ≈ 0.0 → no effect.
    """
    print(f"\n[causal] === Experiment 2: Cross-statement transfer ===")
    sn_features = SUPERNODE_2

    transfer_ratios = []
    score_true_clean_list  = []
    score_false_clean_list = []
    score_false_patched_list = []
    n_skip = 0

    for i, (true_stmt, false_stmt) in enumerate(pairs):
        if i % 10 == 0:
            print(f"  pair {i}/{len(pairs)}", flush=True)
        torch.cuda.empty_cache()

        true_ids  = model.ensure_tokenized(true_stmt)
        false_ids = model.ensure_tokenized(false_stmt)
        if true_ids.shape[-1] > 45 or false_ids.shape[-1] > 45:
            n_skip += 1
            continue

        try:
            # Get activations from both statements
            acts_true  = get_feature_activations(model, true_stmt,  sn_features)
            acts_false = get_feature_activations(model, false_stmt, sn_features)

            # Clean probe scores
            s_true_clean  = get_clean_probe_score(model, true_stmt,  probe_dir, probe_layer, device)
            s_false_clean = get_clean_probe_score(model, false_stmt, probe_dir, probe_layer, device)

            # Build per-feature multipliers: M_j = a_j_true / a_j_false
            # We implement this as: instead of multiplier M, we use
            # delta_k = (a_j_true - a_j_false) * d_j[k]
            # which equals constrained_patch with a custom "effective" activation.
            # Simplest: run constrained_patch with the true activations on the false statement.
            # This is equivalent to setting the feature's effective activation to a_j_true
            # in the false statement's residual stream.
            s_false_patched = _transfer_patch(
                model, false_stmt, probe_dir, probe_layer,
                sn_features, acts_true, acts_false, device,
            )

            gap = s_true_clean - s_false_clean
            if abs(gap) < 1e-4:
                n_skip += 1
                continue

            ratio = (s_false_patched - s_false_clean) / gap

            transfer_ratios.append(ratio)
            score_true_clean_list.append(s_true_clean)
            score_false_clean_list.append(s_false_clean)
            score_false_patched_list.append(s_false_patched)

        except Exception as e:
            torch.cuda.empty_cache()
            print(f"  [warn] {true_stmt[:40]}: {e}")
            n_skip += 1

    if not transfer_ratios:
        return {"error": "no valid pairs"}

    ratios = np.array(transfer_ratios)
    results = {
        "mean_transfer_ratio":   round(float(ratios.mean()), 4),
        "std_transfer_ratio":    round(float(ratios.std()), 4),
        "median_transfer_ratio": round(float(np.median(ratios)), 4),
        "frac_positive":         round(float((ratios > 0).mean()), 4),
        "frac_gt_0.5":           round(float((ratios > 0.5).mean()), 4),
        "mean_score_true_clean":    round(float(np.mean(score_true_clean_list)), 4),
        "mean_score_false_clean":   round(float(np.mean(score_false_clean_list)), 4),
        "mean_score_false_patched": round(float(np.mean(score_false_patched_list)), 4),
        "n_pairs": len(transfer_ratios),
        "n_skipped": n_skip,
        "per_pair_ratios": [round(float(r), 4) for r in ratios.tolist()],
    }

    print(f"  Mean transfer ratio: {results['mean_transfer_ratio']:+.3f} ± {results['std_transfer_ratio']:.3f}")
    print(f"  Median:              {results['median_transfer_ratio']:+.3f}")
    print(f"  Fraction > 0:        {results['frac_positive']:.1%}")
    print(f"  Fraction > 0.5:      {results['frac_gt_0.5']:.1%}")
    print(f"  Score true clean:    {results['mean_score_true_clean']:+.3f}")
    print(f"  Score false clean:   {results['mean_score_false_clean']:+.3f}")
    print(f"  Score false patched: {results['mean_score_false_patched']:+.3f}")

    return results


def _transfer_patch(
    model,
    stmt: str,
    probe_dir: torch.Tensor,
    probe_layer: int,
    features: list[tuple[int, int]],
    acts_source: dict[tuple[int, int], float],   # from the TRUE statement
    acts_target: dict[tuple[int, int], float],   # from the FALSE statement
    device: str,
) -> float:
    """
    Inject source activations into the target statement.
    For each feature j:
      delta_k = (a_j_source - a_j_target) * d_j[k]
    This replaces the feature's contribution in the target with its source value.
    """
    clt = model.transcoders
    base_model = _base_model(model)

    layer_deltas: dict[int, torch.Tensor] = {}
    for (enc_layer, feat_idx) in features:
        a_source = acts_source.get((enc_layer, feat_idx), 0.0)
        a_target = acts_target.get((enc_layer, feat_idx), 0.0)
        delta_a = a_source - a_target
        if abs(delta_a) < 1e-8:
            continue
        dec = get_decoder_vectors(clt, enc_layer, feat_idx, probe_layer)
        for k in range(dec.shape[0]):
            out_layer = enc_layer + k
            delta = delta_a * dec[k].to(device)
            if out_layer not in layer_deltas:
                layer_deltas[out_layer] = torch.zeros_like(delta)
            layer_deltas[out_layer] = layer_deltas[out_layer] + delta

    hook_name = f"blocks.{probe_layer}.hook_resid_post"
    input_ids = model.ensure_tokenized(stmt)
    text = model.tokenizer.decode(input_ids)

    if not layer_deltas:
        with torch.no_grad():
            _, cache = base_model.run_with_cache(text, names_filter=hook_name)
        h = cache[hook_name][0, -1, :].float().to(device)
        return float(probe_dir @ h)

    def make_hook(delta_vec: torch.Tensor):
        def hook_fn(value, hook):
            value[:, -1, :] = value[:, -1, :] + delta_vec.to(value.device)
            return value
        return hook_fn

    for layer_idx, delta in layer_deltas.items():
        base_model.add_hook(f"blocks.{layer_idx}.hook_resid_post", make_hook(delta))

    try:
        with torch.no_grad():
            _, cache = base_model.run_with_cache(text, names_filter=hook_name)
    finally:
        base_model.reset_hooks()

    h = cache[hook_name][0, -1, :].float().to(device)
    return float(probe_dir @ h)


# ---------------------------------------------------------------------------
# Experiment 3: Linearity (M sweep)
# ---------------------------------------------------------------------------

def run_linearity(
    model,
    pairs: list[tuple[str, str]],
    probe_dir: torch.Tensor,
    probe_layer: int,
    device: str,
    m_values: list[float] | None = None,
) -> dict:
    """
    Sweep multiplier M for Supernode 2 on TRUE statements.
    For each M, compute:
      actual_delta   = score_patched(M) - score_clean
      predicted_delta = (M - 1) * sum_j(a_j * (W_c · d_j_net))
                      = (M - 1) * sum_j(a_j * cos_j * |d_j|)

    Plot actual vs. predicted across M values.
    R² of actual vs. predicted gives the faithfulness of the linear approximation.
    """
    if m_values is None:
        m_values = [0.0, 0.25, 0.5, 0.75, 1.25, 1.5, 2.0]

    print(f"\n[causal] === Experiment 3: Linearity sweep (M={m_values}) ===")
    sn_features = SUPERNODE_2
    clt = model.transcoders

    # Pre-compute cos_j * |d_j| for each feature (the linear prediction coefficient)
    probe_dir_device = probe_dir.to(device)
    feat_alignment = {}
    for (enc_layer, feat_idx) in sn_features:
        dec = get_decoder_vectors(clt, enc_layer, feat_idx, probe_layer)
        d_j_net = dec.sum(dim=0).to(device)
        dot = float(probe_dir_device @ d_j_net)  # a_j * dot gives predicted contribution
        feat_alignment[(enc_layer, feat_idx)] = dot

    results_by_m: dict[str, list[float]] = {str(m): [] for m in m_values}
    predicted_deltas_list = []   # one per pair
    n_skip = 0

    for i, (true_stmt, false_stmt) in enumerate(pairs):
        if i % 10 == 0:
            print(f"  pair {i}/{len(pairs)}", flush=True)
        torch.cuda.empty_cache()

        ids = model.ensure_tokenized(true_stmt)
        if ids.shape[-1] > 45:
            n_skip += 1
            continue

        try:
            acts = get_feature_activations(model, true_stmt, sn_features)
            s_clean = get_clean_probe_score(model, true_stmt, probe_dir, probe_layer, device)

            # Predicted delta per unit (M-1): sum_j a_j * (W_c · d_j_net)
            pred_unit = sum(
                acts.get(f, 0.0) * feat_alignment[f]
                for f in sn_features
            )
            predicted_deltas_list.append(pred_unit)

            for m in m_values:
                s_patched = constrained_patch(
                    model, true_stmt, probe_dir, probe_layer,
                    sn_features, acts, multiplier=m, device=device,
                )
                results_by_m[str(m)].append(s_patched - s_clean)

        except Exception as e:
            torch.cuda.empty_cache()
            print(f"  [warn] {true_stmt[:40]}: {e}")
            n_skip += 1

    if not predicted_deltas_list:
        return {"error": "no valid pairs"}

    pred = np.array(predicted_deltas_list)

    summary = {"m_values": m_values, "n_pairs": len(pred), "n_skipped": n_skip,
               "per_m": {}}

    print(f"  {'M':>6}  {'mean_actual':>12}  {'mean_predicted':>14}  {'R²':>6}")
    for m in m_values:
        actuals = np.array(results_by_m[str(m)])
        predicted = (m - 1.0) * pred  # predicted delta for this M

        mean_actual    = float(actuals.mean())
        mean_predicted = float(predicted.mean())

        # R² of actual vs. predicted
        if np.var(predicted) < 1e-12:
            r2 = float("nan")
        else:
            ss_res = float(np.sum((actuals - predicted) ** 2))
            ss_tot = float(np.sum((actuals - actuals.mean()) ** 2))
            r2 = 1.0 - ss_res / (ss_tot + 1e-12)

        print(f"  M={m:4.2f}  actual={mean_actual:+.4f}  pred={mean_predicted:+.4f}  R²={r2:.3f}")

        summary["per_m"][str(m)] = {
            "mean_actual_delta":    round(mean_actual, 5),
            "mean_predicted_delta": round(mean_predicted, 5),
            "r2_actual_vs_pred":    round(r2, 4) if not np.isnan(r2) else None,
            "per_pair_actual":      [round(float(x), 5) for x in actuals.tolist()],
        }

    summary["per_pair_pred_unit"] = [round(float(x), 5) for x in pred.tolist()]
    return summary


# ---------------------------------------------------------------------------
# Experiment 4: Faithfulness / Completeness
# ---------------------------------------------------------------------------

def run_faithfulness(
    model,
    pairs: list[tuple[str, str]],
    probe_dir: torch.Tensor,
    probe_layer: int,
    device: str,
) -> dict:
    """
    Compare three quantities for M=0 ablation of Supernode 2:

      (a) actual_delta = score_ablated_joint - score_clean
            (ablate all Supernode 2 features simultaneously)

      (b) sum_individual = Σ_j (score_ablated_j - score_clean)
            (ablate one feature at a time, sum the deltas)

      (c) predicted_delta = -sum_j (a_j * W_c · d_j_net)
            (linear prediction from the attribution graph)

    Completeness:   actual ≈ predicted  → graph accounts for all of the change
    Linearity:      actual ≈ sum_ind    → features act independently
    Interaction:    actual - sum_ind    → non-linear interaction between features
    """
    print(f"\n[causal] === Experiment 4: Faithfulness / Completeness ===")
    sn_features = SUPERNODE_2
    clt = model.transcoders

    feat_alignment = {}
    for (enc_layer, feat_idx) in sn_features:
        dec = get_decoder_vectors(clt, enc_layer, feat_idx, probe_layer)
        d_j_net = dec.sum(dim=0).to(device)
        dot = float(probe_dir.to(device) @ d_j_net)
        feat_alignment[(enc_layer, feat_idx)] = dot

    actual_deltas      = []
    sum_ind_deltas     = []
    predicted_deltas   = []
    n_skip = 0

    for i, (true_stmt, false_stmt) in enumerate(pairs):
        if i % 10 == 0:
            print(f"  pair {i}/{len(pairs)}", flush=True)
        torch.cuda.empty_cache()

        for stmt in [true_stmt, false_stmt]:
            ids = model.ensure_tokenized(stmt)
            if ids.shape[-1] > 45:
                n_skip += 1
                continue
            try:
                acts = get_feature_activations(model, stmt, sn_features)
                s_clean = get_clean_probe_score(model, stmt, probe_dir, probe_layer, device)

                # (a) Joint ablation
                s_joint = constrained_patch(
                    model, stmt, probe_dir, probe_layer,
                    sn_features, acts, multiplier=0.0, device=device,
                )
                actual_delta = s_joint - s_clean

                # (b) Sum of individual ablations
                sum_ind = 0.0
                for feat in sn_features:
                    s_ind = constrained_patch(
                        model, stmt, probe_dir, probe_layer,
                        [feat], acts, multiplier=0.0, device=device,
                    )
                    sum_ind += s_ind - s_clean

                # (c) Predicted: delta = -sum_j a_j * (W_c · d_j_net)
                predicted = -sum(
                    acts.get(f, 0.0) * feat_alignment[f]
                    for f in sn_features
                )

                actual_deltas.append(actual_delta)
                sum_ind_deltas.append(sum_ind)
                predicted_deltas.append(predicted)

            except Exception as e:
                torch.cuda.empty_cache()
                print(f"  [warn] {stmt[:40]}: {e}")
                n_skip += 1

    if not actual_deltas:
        return {"error": "no valid pairs"}

    act  = np.array(actual_deltas)
    ind  = np.array(sum_ind_deltas)
    pred = np.array(predicted_deltas)

    def r2(x, y):
        ss_res = np.sum((x - y) ** 2)
        ss_tot = np.sum((x - x.mean()) ** 2)
        return float(1.0 - ss_res / (ss_tot + 1e-12))

    results = {
        "mean_actual_delta":       round(float(act.mean()),  4),
        "mean_sum_individual":     round(float(ind.mean()),  4),
        "mean_predicted":          round(float(pred.mean()), 4),
        "r2_actual_vs_predicted":  round(r2(act, pred), 4),
        "r2_actual_vs_sum_ind":    round(r2(act, ind),  4),
        "mean_interaction_term":   round(float((act - ind).mean()), 4),
        "n_samples": len(act),
        "n_skipped": n_skip,
        "per_sample": {
            "actual_delta":   [round(float(x), 5) for x in act.tolist()],
            "sum_individual": [round(float(x), 5) for x in ind.tolist()],
            "predicted":      [round(float(x), 5) for x in pred.tolist()],
        },
    }

    completeness = results["r2_actual_vs_predicted"]
    linearity    = results["r2_actual_vs_sum_ind"]
    interaction  = results["mean_interaction_term"]

    print(f"  Mean actual delta (joint ablation):  {results['mean_actual_delta']:+.4f}")
    print(f"  Mean sum individual deltas:          {results['mean_sum_individual']:+.4f}")
    print(f"  Mean predicted delta (graph):        {results['mean_predicted']:+.4f}")
    print(f"  R²(actual vs. predicted):            {completeness:.3f}  ← completeness")
    print(f"  R²(actual vs. sum-individual):       {linearity:.3f}  ← linearity")
    print(f"  Mean interaction term (actual-ind):  {interaction:+.4f}")

    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(results: dict, out_dir: Path) -> None:
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({
        "font.family": "serif",
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.4,
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })

    BLUE   = "#2563EB"
    RED    = "#DC2626"
    GREEN  = "#16A34A"
    ORANGE = "#EA580C"
    GRAY   = "#6B7280"
    PURPLE = "#7C3AED"

    fig, axes = plt.subplots(1, 4, figsize=(22, 5))

    # ── Plot 1: Ablation gap change ────────────────────────────────────────
    ax = axes[0]
    ablation = results.get("ablation", {})
    if ablation:
        sn_labels = {
            "supernode_1_gap_reducers":    "SN1\nGap-Reducers",
            "supernode_2_entity_aligned":  "SN2\nEntity-Aligned",
            "supernode_3_discriminators":  "SN3\nDiscriminators",
        }
        names  = [sn_labels.get(k, k) for k in ablation]
        true_d  = [ablation[k]["true_delta"]  for k in ablation]
        false_d = [ablation[k]["false_delta"] for k in ablation]
        gap_d   = [ablation[k]["gap_change"]  for k in ablation]
        x = np.arange(len(names))
        w = 0.25
        ax.bar(x - w, true_d,  w, label="True Δ",  color=BLUE,  alpha=0.8)
        ax.bar(x,     false_d, w, label="False Δ", color=RED,   alpha=0.8)
        ax.bar(x + w, gap_d,   w, label="Gap Δ",   color=GREEN, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9)
        ax.axhline(0, color=GRAY, linewidth=1)
        ax.set_ylabel("Probe score change", fontsize=11)
        ax.set_title("Experiment 1: Ablation\n(M=0, probe score delta)", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)

    # ── Plot 2: Transfer ratio histogram ──────────────────────────────────
    ax2 = axes[1]
    transfer = results.get("transfer", {})
    if transfer and "per_pair_ratios" in transfer:
        ratios = transfer["per_pair_ratios"]
        ax2.hist(ratios, bins=20, color=PURPLE, edgecolor="white", alpha=0.8)
        ax2.axvline(0, color=GRAY, linewidth=1, linestyle=":")
        ax2.axvline(1, color=GREEN, linewidth=1, linestyle="--", label="perfect transfer")
        mean_r = transfer["mean_transfer_ratio"]
        ax2.axvline(mean_r, color=ORANGE, linewidth=2, label=f"mean={mean_r:.2f}")
        ax2.set_xlabel("Transfer ratio", fontsize=11)
        ax2.set_ylabel("Count", fontsize=11)
        ax2.set_title("Experiment 2: Cross-statement Transfer\n(SN2 entity-aligned activations: true → false)", fontsize=11, fontweight="bold")
        ax2.legend(fontsize=8)

    # ── Plot 3: Linearity sweep ────────────────────────────────────────────
    ax3 = axes[2]
    linearity = results.get("linearity", {})
    if linearity and "per_m" in linearity:
        m_vals = linearity["m_values"]
        actual_means = [linearity["per_m"][str(m)]["mean_actual_delta"]    for m in m_vals]
        pred_means   = [linearity["per_m"][str(m)]["mean_predicted_delta"] for m in m_vals]
        ax3.plot(m_vals, actual_means, "o-", color=BLUE,   label="Actual",    linewidth=2)
        ax3.plot(m_vals, pred_means,   "s--", color=ORANGE, label="Predicted", linewidth=2)
        ax3.axhline(0, color=GRAY, linewidth=0.8)
        ax3.axvline(1, color=GRAY, linewidth=0.8, linestyle=":")
        ax3.set_xlabel("Multiplier M", fontsize=11)
        ax3.set_ylabel("Mean probe score delta", fontsize=11)
        ax3.set_title("Experiment 3: Linearity Sweep\n(SN2 entity-aligned, true statements)", fontsize=11, fontweight="bold")
        ax3.legend(fontsize=9)

    # ── Plot 4: Faithfulness scatter ──────────────────────────────────────
    ax4 = axes[3]
    faith = results.get("faithfulness", {})
    if faith and "per_sample" in faith:
        act  = faith["per_sample"]["actual_delta"]
        pred = faith["per_sample"]["predicted"]
        ind  = faith["per_sample"]["sum_individual"]
        ax4.scatter(pred, act, alpha=0.5, s=15, color=BLUE,   label=f"Predicted (R²={faith['r2_actual_vs_predicted']:.2f})")
        ax4.scatter(ind,  act, alpha=0.5, s=15, color=ORANGE, label=f"Sum-ind   (R²={faith['r2_actual_vs_sum_ind']:.2f})", marker="^")
        lim_min = min(min(pred), min(ind), min(act))
        lim_max = max(max(pred), max(ind), max(act))
        ax4.plot([lim_min, lim_max], [lim_min, lim_max], "k--", linewidth=1, alpha=0.5, label="y=x")
        ax4.set_xlabel("Predicted / Sum-individual delta", fontsize=11)
        ax4.set_ylabel("Actual delta (joint ablation)", fontsize=11)
        ax4.set_title("Experiment 4: Faithfulness\n(SN2 entity-aligned, M=0)", fontsize=11, fontweight="bold")
        ax4.legend(fontsize=8)

    fig.tight_layout()
    plot_path = out_dir / "plots" / "causal_validation.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {plot_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Causal validation of truthfulness circuit via constrained patching",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model",    required=True)
    parser.add_argument("--scan",     required=True)
    parser.add_argument("--probe",    required=True)
    parser.add_argument("--got_dir",  default="geometry-of-truth/datasets")
    parser.add_argument("--out_dir",  default="vis_graph/causal_validation")
    parser.add_argument("--n_pairs",  type=int, default=50,
                        help="Number of true/false pairs per experiment")
    parser.add_argument("--m_values", type=float, nargs="+",
                        default=[0.0, 0.25, 0.5, 0.75, 1.25, 1.5, 2.0],
                        help="Multiplier values for linearity sweep")
    parser.add_argument("--skip_exp", type=int, nargs="*", default=[],
                        help="Experiment numbers to skip (1=ablation, 2=transfer, "
                             "3=linearity, 4=faithfulness)")
    parser.add_argument("--device",   default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load probe
    from cta.probe import LinearProbe
    probe = LinearProbe.load(args.probe, device=args.device)
    probe_dir   = F.normalize(probe.direction.float(), dim=0).to(args.device)
    probe_layer = probe.layer
    print(f"[causal] Probe: layer={probe_layer}  val_acc={probe.val_accuracy}")

    # Load model
    from circuit_tracer import ReplacementModel
    print(f"[causal] Loading {args.model}...")
    model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)
    print(f"[causal] Model loaded.")

    # Load pairs
    pairs = load_paired_prompts(Path(args.got_dir), n=args.n_pairs)
    print(f"[causal] {len(pairs)} matched pairs loaded")

    results = {}

    if 1 not in args.skip_exp:
        results["ablation"] = run_ablation(model, pairs, probe_dir, probe_layer, args.device)

    if 2 not in args.skip_exp:
        results["transfer"] = run_transfer(model, pairs, probe_dir, probe_layer, args.device)

    if 3 not in args.skip_exp:
        results["linearity"] = run_linearity(
            model, pairs, probe_dir, probe_layer, args.device, m_values=args.m_values
        )

    if 4 not in args.skip_exp:
        results["faithfulness"] = run_faithfulness(model, pairs, probe_dir, probe_layer, args.device)

    # Save JSON
    out_json = out_dir / "causal_validation.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\n[causal] Saved {out_json}")

    # Plot
    plot_results(results, out_dir)
    print(f"[causal] Done. All outputs in {out_dir}/")


if __name__ == "__main__":
    main()
