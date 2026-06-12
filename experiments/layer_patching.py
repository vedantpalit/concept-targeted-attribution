"""
Layer-level Residual Stream Patching

Locates the layer where the truth signal crystallises in the residual stream by
replacing the full residual stream of a FALSE statement with that of its TRUE
counterpart, one layer at a time, and measuring how much the probe score at
layer 17 moves toward the true statement's score.

Algorithm
---------
For each (true_stmt, false_stmt) pair:

  1. Cache all residual-stream activations from the TRUE run:
       h_true[k]  = blocks.k.hook_resid_post   shape (seq, d_model)

  2. Layer sweep (all-positions variant):
     For each layer k in [0, probe_layer]:
       Run the FALSE forward pass with ONE hook at blocks.k.hook_resid_post
       that *replaces* the activation with h_true[k] (all token positions).
       Read probe score at probe_layer.

  3. Layer sweep (last-position-only variant):
     Same, but only the last token position is replaced.  This isolates
     where the last-token representation diverges between true and false.

  4. Per-token position sweep at the best layer (all-positions sweep peak):
     Patch only one token position at a time at layer k*.  The token with
     the highest transfer ratio is the one carrying the truth signal.

Metric
------
  transfer_ratio = (score_patched - score_false) / (score_true - score_false)

  0 → patching has no effect
  1 → patching fully transfers the true score to the false run
  > 1 → overshoot (earlier layers contain less information than later ones)

Outputs
-------
  vis_graph/layer_patching/
    layer_patching.json          — full numerical results
    plots/layer_patching.png     — four-panel figure

Usage
-----
  python experiments/layer_patching.py \\
      --model     google/gemma-2-2b \\
      --probe     vis_graph/probe_best \\
      --got_dir   geometry-of-truth/datasets \\
      --out_dir   vis_graph/layer_patching \\
      --n_pairs   100 \\
      --device    cuda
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
# Helpers
# ---------------------------------------------------------------------------

def _base_model(model):
    return getattr(model, "model", model)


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


def cache_residuals(base_model, text: str, n_layers: int, device: str) -> list[torch.Tensor]:
    """
    Run a forward pass and return residual-stream activations at every layer.
    Returns list of length n_layers+1:
      index k → blocks.k.hook_resid_post   shape (seq, d_model)   on CPU
    """
    names_filter = [f"blocks.{k}.hook_resid_post" for k in range(n_layers)]
    with torch.no_grad():
        _, cache = base_model.run_with_cache(text, names_filter=names_filter)
    return [cache[f"blocks.{k}.hook_resid_post"][0].cpu() for k in range(n_layers)]


def probe_score_from_cache(base_model, text: str, probe_dir: torch.Tensor,
                           probe_layer: int, device: str) -> float:
    hook_name = f"blocks.{probe_layer}.hook_resid_post"
    with torch.no_grad():
        _, cache = base_model.run_with_cache(text, names_filter=hook_name)
    h = cache[hook_name][0, -1, :].float().to(device)
    return float(probe_dir @ h)


def patch_layer_all_pos(
    base_model,
    text: str,
    patch_layer: int,
    patch_activations: torch.Tensor,  # (seq, d_model) from true run
    probe_dir: torch.Tensor,
    probe_layer: int,
    device: str,
) -> float:
    """
    Patch the full residual stream (all token positions) at patch_layer
    with patch_activations, read probe at probe_layer.
    """
    hook_name_probe = f"blocks.{probe_layer}.hook_resid_post"
    patch_act = patch_activations.to(device)

    def hook_fn(value, hook):
        # value: (batch, seq, d_model) — replace all positions
        seq = value.shape[1]
        value[0, :seq, :] = patch_act[:seq, :].to(value.device)
        return value

    base_model.add_hook(f"blocks.{patch_layer}.hook_resid_post", hook_fn)
    try:
        with torch.no_grad():
            _, cache = base_model.run_with_cache(text, names_filter=hook_name_probe)
    finally:
        base_model.reset_hooks()

    h = cache[hook_name_probe][0, -1, :].float().to(device)
    return float(probe_dir @ h)


def patch_layer_last_pos(
    base_model,
    text: str,
    patch_layer: int,
    patch_activations: torch.Tensor,  # (seq, d_model) from true run
    probe_dir: torch.Tensor,
    probe_layer: int,
    device: str,
) -> float:
    """
    Patch only the LAST token position at patch_layer.
    """
    hook_name_probe = f"blocks.{probe_layer}.hook_resid_post"
    last_vec = patch_activations[-1, :].to(device)

    def hook_fn(value, hook):
        value[0, -1, :] = last_vec.to(value.device)
        return value

    base_model.add_hook(f"blocks.{patch_layer}.hook_resid_post", hook_fn)
    try:
        with torch.no_grad():
            _, cache = base_model.run_with_cache(text, names_filter=hook_name_probe)
    finally:
        base_model.reset_hooks()

    h = cache[hook_name_probe][0, -1, :].float().to(device)
    return float(probe_dir @ h)


def patch_single_token(
    base_model,
    text: str,
    patch_layer: int,
    token_pos: int,
    patch_vec: torch.Tensor,   # (d_model,) from true run at this position
    probe_dir: torch.Tensor,
    probe_layer: int,
    device: str,
) -> float:
    """
    Patch a single token position at patch_layer.
    """
    hook_name_probe = f"blocks.{probe_layer}.hook_resid_post"
    vec = patch_vec.to(device)

    def hook_fn(value, hook):
        value[0, token_pos, :] = vec.to(value.device)
        return value

    base_model.add_hook(f"blocks.{patch_layer}.hook_resid_post", hook_fn)
    try:
        with torch.no_grad():
            _, cache = base_model.run_with_cache(text, names_filter=hook_name_probe)
    finally:
        base_model.reset_hooks()

    h = cache[hook_name_probe][0, -1, :].float().to(device)
    return float(probe_dir @ h)


# ---------------------------------------------------------------------------
# Experiment A: layer sweep
# ---------------------------------------------------------------------------

def run_layer_sweep(
    base_model,
    pairs: list[tuple[str, str]],
    probe_dir: torch.Tensor,
    probe_layer: int,
    n_layers: int,
    max_len: int,
    device: str,
) -> dict:
    """
    For each layer k, patch h_true[k] → false run.
    Returns per-layer mean transfer ratio (all-positions and last-position variants).
    """
    print(f"\n[patch] === Layer sweep (0..{probe_layer}) ===")

    # Accumulate per-layer scores
    all_pos_ratios:  dict[int, list[float]] = {k: [] for k in range(probe_layer + 1)}
    last_pos_ratios: dict[int, list[float]] = {k: [] for k in range(probe_layer + 1)}
    n_skip = 0

    for i, (true_stmt, false_stmt) in enumerate(pairs):
        if i % 10 == 0:
            print(f"  pair {i}/{len(pairs)}", flush=True)
        torch.cuda.empty_cache()

        true_ids  = base_model.to_tokens(true_stmt)
        false_ids = base_model.to_tokens(false_stmt)
        # Require matching sequence lengths for a fair comparison
        if true_ids.shape[-1] > max_len or false_ids.shape[-1] > max_len:
            n_skip += 1
            continue
        if true_ids.shape[-1] != false_ids.shape[-1]:
            n_skip += 1
            continue

        try:
            # Cache clean scores
            s_true  = probe_score_from_cache(base_model, true_stmt,  probe_dir, probe_layer, device)
            s_false = probe_score_from_cache(base_model, false_stmt, probe_dir, probe_layer, device)
            gap = s_true - s_false
            if abs(gap) < 1e-3:
                n_skip += 1
                continue

            # Cache true residuals for all layers
            true_resids = cache_residuals(base_model, true_stmt, probe_layer + 1, device)

            for k in range(probe_layer + 1):
                # All-positions patch
                s_ap = patch_layer_all_pos(
                    base_model, false_stmt, k, true_resids[k],
                    probe_dir, probe_layer, device,
                )
                all_pos_ratios[k].append((s_ap - s_false) / gap)

                # Last-position patch
                s_lp = patch_layer_last_pos(
                    base_model, false_stmt, k, true_resids[k],
                    probe_dir, probe_layer, device,
                )
                last_pos_ratios[k].append((s_lp - s_false) / gap)

        except Exception as e:
            torch.cuda.empty_cache()
            print(f"  [warn] {true_stmt[:45]}: {e}")
            n_skip += 1

    n_valid = len(all_pos_ratios[0])
    print(f"  Valid pairs: {n_valid}  Skipped: {n_skip}")
    print(f"\n  {'Layer':>5}  {'AllPos mean':>12}  {'AllPos std':>11}  {'LastPos mean':>13}  {'LastPos std':>12}")

    per_layer = {}
    for k in range(probe_layer + 1):
        ap = np.array(all_pos_ratios[k])
        lp = np.array(last_pos_ratios[k])
        ap_mean, ap_std = float(ap.mean()) if len(ap) else 0.0, float(ap.std()) if len(ap) else 0.0
        lp_mean, lp_std = float(lp.mean()) if len(lp) else 0.0, float(lp.std()) if len(lp) else 0.0
        print(f"  L{k:02d}  {ap_mean:+12.4f}  {ap_std:11.4f}  {lp_mean:+13.4f}  {lp_std:12.4f}")
        per_layer[k] = {
            "all_pos_mean":  round(ap_mean, 5),
            "all_pos_std":   round(ap_std,  5),
            "last_pos_mean": round(lp_mean, 5),
            "last_pos_std":  round(lp_std,  5),
            "n":             len(ap),
            "all_pos_vals":  [round(float(x), 5) for x in ap.tolist()],
            "last_pos_vals": [round(float(x), 5) for x in lp.tolist()],
        }

    # Find best layer for each variant
    best_ap  = max(range(probe_layer + 1), key=lambda k: per_layer[k]["all_pos_mean"])
    best_lp  = max(range(probe_layer + 1), key=lambda k: per_layer[k]["last_pos_mean"])
    print(f"\n  Best layer (all-positions):  L{best_ap}  "
          f"mean={per_layer[best_ap]['all_pos_mean']:+.4f}")
    print(f"  Best layer (last-position):  L{best_lp}  "
          f"mean={per_layer[best_lp]['last_pos_mean']:+.4f}")

    return {
        "per_layer":      per_layer,
        "best_layer_all_pos":  best_ap,
        "best_layer_last_pos": best_lp,
        "n_valid":        n_valid,
        "n_skipped":      n_skip,
    }


# ---------------------------------------------------------------------------
# Experiment B: per-token sweep at the best layer
# ---------------------------------------------------------------------------

def run_token_sweep(
    base_model,
    pairs: list[tuple[str, str]],
    probe_dir: torch.Tensor,
    probe_layer: int,
    patch_layer: int,
    max_len: int,
    device: str,
) -> dict:
    """
    At a fixed patch_layer, patch one token position at a time from the true run
    into the false run, measure transfer ratio per position.

    We use token offsets from the end (position -1 = last token, -2 = second-to-last, ...)
    so that results are aligned across pairs with different lengths.
    Reports up to max_len positions from the end.
    """
    print(f"\n[patch] === Per-token sweep at L{patch_layer} ===")

    # Transfer ratios keyed by offset from end (0 = last token)
    pos_ratios: dict[int, list[float]] = defaultdict(list)
    n_skip = 0

    for i, (true_stmt, false_stmt) in enumerate(pairs):
        if i % 10 == 0:
            print(f"  pair {i}/{len(pairs)}", flush=True)
        torch.cuda.empty_cache()

        true_ids  = base_model.to_tokens(true_stmt)
        false_ids = base_model.to_tokens(false_stmt)
        if true_ids.shape[-1] > max_len or false_ids.shape[-1] > max_len:
            n_skip += 1
            continue
        if true_ids.shape[-1] != false_ids.shape[-1]:
            n_skip += 1
            continue

        seq_len = true_ids.shape[-1]

        try:
            s_true  = probe_score_from_cache(base_model, true_stmt,  probe_dir, probe_layer, device)
            s_false = probe_score_from_cache(base_model, false_stmt, probe_dir, probe_layer, device)
            gap = s_true - s_false
            if abs(gap) < 1e-3:
                n_skip += 1
                continue

            true_resids = cache_residuals(base_model, true_stmt, patch_layer + 1, device)
            patch_resid = true_resids[patch_layer]  # (seq, d_model)

            for abs_pos in range(seq_len):
                offset = seq_len - 1 - abs_pos   # 0 = last token
                patch_vec = patch_resid[abs_pos, :]
                s_patched = patch_single_token(
                    base_model, false_stmt, patch_layer, abs_pos,
                    patch_vec, probe_dir, probe_layer, device,
                )
                pos_ratios[offset].append((s_patched - s_false) / gap)

        except Exception as e:
            torch.cuda.empty_cache()
            print(f"  [warn] {true_stmt[:45]}: {e}")
            n_skip += 1

    # Only report positions seen in at least 5 pairs
    min_n = 5
    valid_offsets = sorted([k for k, v in pos_ratios.items() if len(v) >= min_n])

    print(f"\n  {'Offset':>8}  {'mean':>10}  {'std':>9}  {'n':>5}")
    print(f"  (offset=0 → last token, offset=1 → second-to-last, ...)")
    per_token = {}
    for off in valid_offsets[:20]:
        vals = np.array(pos_ratios[off])
        m, s = float(vals.mean()), float(vals.std())
        print(f"  -{off:7d}  {m:+10.4f}  {s:9.4f}  {len(vals):5d}")
        per_token[off] = {
            "offset_from_end": off,
            "mean":  round(m, 5),
            "std":   round(s, 5),
            "n":     len(vals),
            "vals":  [round(float(x), 5) for x in vals.tolist()],
        }

    best_offset = min(valid_offsets, key=lambda k: -per_token[k]["mean"]) if valid_offsets else None
    if best_offset is not None:
        print(f"\n  Most informative token position: offset={best_offset} from end  "
              f"(mean={per_token[best_offset]['mean']:+.4f})")

    return {
        "patch_layer":   patch_layer,
        "per_token":     per_token,
        "best_offset":   best_offset,
        "n_skipped":     n_skip,
    }


# ---------------------------------------------------------------------------
# Experiment C: CLT feature decomposition of the residual delta at k*
# ---------------------------------------------------------------------------

def run_clt_decomposition(
    model,           # ReplacementModel (has .transcoders CLT)
    base_model,      # underlying HookedTransformer
    pairs: list[tuple[str, str]],
    probe_dir: torch.Tensor,
    probe_layer: int,
    crit_layer: int,
    max_len: int,
    device: str,
    top_k: int = 30,
) -> dict:
    """
    At the critical layer k* found by the layer sweep, decompose the residual
    delta (h_true[k*] - h_false[k*]) at the last token into CLT feature
    contributions and measure how much each feature explains the delta.

    For each active CLT feature j encoded at layer k*:
        contrib_j  = a_j * decoder_j[0]       (decoder output at same layer, d_model)
        overlap_j  = (contrib_j · delta_resid) / |delta_resid|²
                   ≈ fraction of delta_resid explained by feature j

    We report:
      - top features by |overlap_j| across all pairs
      - separately: features where overlap is consistently positive (true > false)
        vs. consistently negative (false > true)

    Also runs a "CLT patch" experiment: reconstruct the residual delta using only
    the top-K CLT features and patch that reconstruction instead of the full delta.
    Transfer ratio of CLT patch vs. full patch gives CLT coverage at k*.
    """
    clt = model.transcoders
    print(f"\n[patch] === CLT decomposition at L{crit_layer} ===")

    # Collect per-feature overlap across pairs
    feat_overlaps: dict[str, list[float]] = defaultdict(list)   # key = "layer_featidx"
    full_transfer_ratios: list[float] = []
    clt_transfer_ratios:  list[float] = []
    n_skip = 0

    for i, (true_stmt, false_stmt) in enumerate(pairs):
        if i % 10 == 0:
            print(f"  pair {i}/{len(pairs)}", flush=True)
        torch.cuda.empty_cache()

        true_ids  = base_model.to_tokens(true_stmt)
        false_ids = base_model.to_tokens(false_stmt)
        if true_ids.shape[-1] > max_len or false_ids.shape[-1] > max_len:
            n_skip += 1
            continue
        if true_ids.shape[-1] != false_ids.shape[-1]:
            n_skip += 1
            continue

        try:
            s_true  = probe_score_from_cache(base_model, true_stmt,  probe_dir, probe_layer, device)
            s_false = probe_score_from_cache(base_model, false_stmt, probe_dir, probe_layer, device)
            gap = s_true - s_false
            if abs(gap) < 1e-3:
                n_skip += 1
                continue

            # Cache residuals
            true_resids  = cache_residuals(base_model, true_stmt,  crit_layer + 1, device)
            false_resids = cache_residuals(base_model, false_stmt, crit_layer + 1, device)

            h_true_k  = true_resids[crit_layer][-1, :].to(device).float()   # (d_model,)
            h_false_k = false_resids[crit_layer][-1, :].to(device).float()
            delta_resid = h_true_k - h_false_k                               # (d_model,)
            delta_norm2 = float((delta_resid ** 2).sum())
            if delta_norm2 < 1e-10:
                n_skip += 1
                continue

            # Full residual patch transfer ratio (already known from sweep, recompute here
            # for this subset so CLT vs. full is on the same pairs)
            s_full = patch_layer_last_pos(
                base_model, false_stmt, crit_layer, true_resids[crit_layer],
                probe_dir, probe_layer, device,
            )
            full_transfer_ratios.append((s_full - s_false) / gap)

            # CLT activations at crit_layer for the TRUE statement
            # Use model.setup_attribution to get feature activations
            input_ids = model.ensure_tokenized(true_stmt)
            ctx = model.setup_attribution(input_ids)
            batch_size = 512
            with ctx.install_hooks(model):
                with torch.no_grad():
                    model.forward(input_ids.expand(batch_size, -1),
                                  stop_at_layer=model.cfg.n_layers)

            act_matrix = ctx.activation_matrix
            act_indices = act_matrix.indices()  # (3, nnz): [layer, pos, feat]
            act_values  = act_matrix.values()
            last_pos = input_ids.shape[-1] - 1

            # Accumulate CLT reconstruction of delta at crit_layer
            clt_reconstruction = torch.zeros_like(delta_resid)
            feat_contribs: dict[tuple[int, int], float] = {}

            for idx in range(act_matrix._nnz()):
                enc_layer = int(act_indices[0, idx].item())
                pos       = int(act_indices[1, idx].item())
                feat_idx  = int(act_indices[2, idx].item())
                a_j       = float(act_values[idx].item())

                if pos != last_pos or enc_layer != crit_layer:
                    continue

                # Decoder output at the same layer (index 0 = enc_layer itself)
                dec = clt._get_decoder_vectors(
                    enc_layer,
                    torch.tensor([feat_idx], dtype=torch.long)
                )[0]  # (n_output_layers, d_model)
                d_j0 = dec[0].float().to(device)  # contribution at enc_layer

                contrib = a_j * d_j0               # (d_model,)
                overlap = float((contrib @ delta_resid) / delta_norm2)

                key = f"{enc_layer}_{feat_idx}"
                feat_overlaps[key].append(overlap)
                feat_contribs[(enc_layer, feat_idx)] = overlap
                clt_reconstruction += contrib

            # CLT patch: add reconstruction delta to h_false at crit_layer
            # i.e. patch with h_false[k*] + clt_reconstruction
            h_false_patched = false_resids[crit_layer].clone()
            h_false_patched[-1, :] += clt_reconstruction.cpu()

            s_clt = patch_layer_last_pos(
                base_model, false_stmt, crit_layer, h_false_patched,
                probe_dir, probe_layer, device,
            )
            clt_transfer_ratios.append((s_clt - s_false) / gap)

        except Exception as e:
            torch.cuda.empty_cache()
            print(f"  [warn] {true_stmt[:45]}: {e}")
            n_skip += 1

    n_valid = len(full_transfer_ratios)
    print(f"  Valid pairs: {n_valid}  Skipped: {n_skip}")

    if n_valid == 0:
        return {"error": "no valid pairs", "crit_layer": crit_layer}

    full_tr = float(np.mean(full_transfer_ratios))
    clt_tr  = float(np.mean(clt_transfer_ratios))
    coverage = clt_tr / full_tr if abs(full_tr) > 1e-6 else float("nan")
    print(f"  Full residual transfer:  {full_tr:+.4f}")
    print(f"  CLT reconstruction xfer: {clt_tr:+.4f}")
    print(f"  CLT coverage fraction:   {coverage:.3f}")

    # Aggregate per-feature overlap statistics
    feat_stats = []
    for key, overlaps in feat_overlaps.items():
        enc_layer, feat_idx = map(int, key.split("_", 1))
        arr = np.array(overlaps)
        feat_stats.append({
            "feat_key":       key,
            "enc_layer":      enc_layer,
            "feat_idx":       feat_idx,
            "mean_overlap":   round(float(arr.mean()), 6),
            "std_overlap":    round(float(arr.std()),  6),
            "n_active":       len(overlaps),
            "frac_positive":  round(float((arr > 0).mean()), 4),
        })

    feat_stats.sort(key=lambda x: x["mean_overlap"], reverse=True)
    top_pos = feat_stats[:top_k]
    top_neg = feat_stats[-top_k:][::-1]

    print(f"\n  Top features explaining Δh_true-h_false at L{crit_layer} (last token):")
    print(f"  (overlap = fraction of residual delta explained by feature's contribution)")
    print(f"    {'Feature':15s}  {'mean_overlap':>13}  {'std':>8}  {'n_active':>9}  {'frac+':>6}")
    for f in top_pos[:10]:
        print(f"    L{f['enc_layer']}F{f['feat_idx']:<8d}  {f['mean_overlap']:+13.5f}  "
              f"{f['std_overlap']:8.5f}  {f['n_active']:9d}  {f['frac_positive']:6.2f}")

    print(f"\n  Top FALSE-direction features (overlap < 0, true run suppresses these):")
    for f in top_neg[:10]:
        print(f"    L{f['enc_layer']}F{f['feat_idx']:<8d}  {f['mean_overlap']:+13.5f}  "
              f"{f['std_overlap']:8.5f}  {f['n_active']:9d}  {f['frac_positive']:6.2f}")

    return {
        "crit_layer":               crit_layer,
        "full_transfer_mean":       round(full_tr, 5),
        "clt_transfer_mean":        round(clt_tr,  5),
        "clt_coverage":             round(coverage, 4) if not np.isnan(coverage) else None,
        "n_valid":                  n_valid,
        "n_skipped":                n_skip,
        "top_pos_features":         top_pos,
        "top_neg_features":         top_neg,
        "full_transfer_per_pair":   [round(x, 5) for x in full_transfer_ratios],
        "clt_transfer_per_pair":    [round(x, 5) for x in clt_transfer_ratios],
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(sweep: dict, token: dict, clt_decomp: dict, out_dir: Path) -> None:
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({
        "font.family":       "serif",
        "axes.grid":         True,
        "grid.linestyle":    "--",
        "grid.alpha":        0.4,
        "figure.dpi":        200,
        "savefig.dpi":       200,
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })

    BLUE   = "#2563EB"
    ORANGE = "#EA580C"
    GRAY   = "#6B7280"
    GREEN  = "#16A34A"

    fig, axes = plt.subplots(1, 4, figsize=(24, 5))

    per_layer = sweep["per_layer"]
    layers = sorted(int(k) for k in per_layer)

    # ── (0) All-positions transfer ratio per layer ────────────────────────
    ax = axes[0]
    ap_means = [per_layer[k]["all_pos_mean"] for k in layers]
    ap_stds  = [per_layer[k]["all_pos_std"]  for k in layers]
    ax.plot(layers, ap_means, "o-", color=BLUE, linewidth=2, label="All-positions patch")
    ax.fill_between(layers,
                    [m - s for m, s in zip(ap_means, ap_stds)],
                    [m + s for m, s in zip(ap_means, ap_stds)],
                    alpha=0.2, color=BLUE)
    ax.axhline(0, color=GRAY, linewidth=0.8, linestyle=":")
    ax.axhline(1, color=GREEN, linewidth=1,  linestyle="--", alpha=0.7, label="Full transfer")
    best_ap = sweep["best_layer_all_pos"]
    ax.axvline(best_ap, color=BLUE, linewidth=1.5, linestyle="--", alpha=0.6,
               label=f"Best L{best_ap}")
    ax.set_xlabel("Patched layer", fontsize=12)
    ax.set_ylabel("Transfer ratio", fontsize=12)
    ax.set_title("(a) Layer Sweep — All Positions\n"
                 "h_true[k] → false run (all tokens)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)

    # ── (1) Last-position transfer ratio per layer ───────────────────────
    ax2 = axes[1]
    lp_means = [per_layer[k]["last_pos_mean"] for k in layers]
    lp_stds  = [per_layer[k]["last_pos_std"]  for k in layers]
    ax2.plot(layers, lp_means, "s-", color=ORANGE, linewidth=2, label="Last-position patch")
    ax2.fill_between(layers,
                     [m - s for m, s in zip(lp_means, lp_stds)],
                     [m + s for m, s in zip(lp_means, lp_stds)],
                     alpha=0.2, color=ORANGE)
    ax2.axhline(0, color=GRAY, linewidth=0.8, linestyle=":")
    ax2.axhline(1, color=GREEN, linewidth=1,  linestyle="--", alpha=0.7, label="Full transfer")
    best_lp = sweep["best_layer_last_pos"]
    ax2.axvline(best_lp, color=ORANGE, linewidth=1.5, linestyle="--", alpha=0.6,
                label=f"Best L{best_lp}")
    ax2.set_xlabel("Patched layer", fontsize=12)
    ax2.set_ylabel("Transfer ratio", fontsize=12)
    ax2.set_title("(b) Layer Sweep — Last Position Only\n"
                  "h_true[k][-1] → false run (last token)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=9)

    # ── (2) Per-token transfer at best layer ──────────────────────────────
    ax3 = axes[2]
    pt = token.get("per_token", {})
    if pt:
        offsets = sorted(pt.keys())[:20]
        t_means = [pt[o]["mean"] for o in offsets]
        t_stds  = [pt[o]["std"]  for o in offsets]
        x3 = np.arange(len(offsets))
        ax3.bar(x3, t_means, color=BLUE, alpha=0.8, edgecolor="white")
        ax3.errorbar(x3, t_means, yerr=t_stds, fmt="none", color=GRAY, capsize=3)
        ax3.axhline(0, color=GRAY, linewidth=0.8, linestyle=":")
        tick_labels = [f"−{o}" for o in offsets]
        ax3.set_xticks(x3)
        ax3.set_xticklabels(tick_labels, fontsize=8, rotation=45, ha="right")
        ax3.set_xlabel("Token offset from end  (−0 = last token)", fontsize=11)
        ax3.set_ylabel("Transfer ratio", fontsize=12)
        patch_layer = token.get("patch_layer", "?")
        ax3.set_title(f"(c) Per-Token Sweep at L{patch_layer}\n"
                      "Which token position carries the truth signal?",
                      fontsize=11, fontweight="bold")

    # ── (3) CLT feature overlap at critical layer ─────────────────────────
    ax4 = axes[3]
    top_pos = clt_decomp.get("top_pos_features", [])[:12]
    top_neg = clt_decomp.get("top_neg_features", [])[:8]
    all_feats = top_pos + top_neg
    if all_feats:
        labels   = [f"L{f['enc_layer']}F{f['feat_idx']}" for f in all_feats]
        overlaps = [f["mean_overlap"] for f in all_feats]
        colors4  = [BLUE if o >= 0 else RED for o in overlaps]
        y4 = np.arange(len(labels))
        ax4.barh(y4, overlaps, color=colors4, alpha=0.8, edgecolor="white")
        ax4.set_yticks(y4)
        ax4.set_yticklabels(labels, fontsize=7)
        ax4.axvline(0, color=GRAY, linewidth=0.8)
        crit_layer = clt_decomp.get("crit_layer", "?")
        cov = clt_decomp.get("clt_coverage")
        cov_str = f"{cov:.2f}" if cov is not None else "n/a"
        full_tr = clt_decomp.get("full_transfer_mean", 0)
        clt_tr  = clt_decomp.get("clt_transfer_mean", 0)
        ax4.set_xlabel("Mean overlap with residual delta", fontsize=10)
        ax4.set_title(
            f"(d) CLT Feature Decomposition at L{crit_layer}\n"
            f"Full Δh xfer={full_tr:+.3f}  CLT xfer={clt_tr:+.3f}  coverage={cov_str}",
            fontsize=10, fontweight="bold",
        )
        from matplotlib.patches import Patch
        ax4.legend(handles=[Patch(facecolor=BLUE, alpha=0.8, label="true > false"),
                             Patch(facecolor=RED,  alpha=0.8, label="false > true")],
                   fontsize=8, loc="lower right")

    fig.tight_layout()
    plot_path = out_dir / "plots" / "layer_patching.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {plot_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Layer-level residual stream patching",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model",       required=True)
    parser.add_argument("--scan",        required=True,
                        help="CLT scan id, e.g. mntss/clt-gemma-2-2b-426k")
    parser.add_argument("--probe",       required=True)
    parser.add_argument("--got_dir",     default="geometry-of-truth/datasets")
    parser.add_argument("--out_dir",     default="vis_graph/layer_patching")
    parser.add_argument("--n_pairs",     type=int, default=100)
    parser.add_argument("--max_len",     type=int, default=30,
                        help="Max token length; pairs with mismatched or longer "
                             "sequences are skipped")
    parser.add_argument("--token_sweep_layer", type=int, default=None,
                        help="Layer for per-token sweep. "
                             "Defaults to best layer from layer sweep.")
    parser.add_argument("--clt_layer",   type=int, default=None,
                        help="Layer for CLT decomposition. "
                             "Defaults to best layer from layer sweep.")
    parser.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load probe
    from cta.probe import LinearProbe
    probe = LinearProbe.load(args.probe, device=args.device)
    probe_dir   = F.normalize(probe.direction.float(), dim=0).to(args.device)
    probe_layer = probe.layer
    print(f"[patch] Probe: layer={probe_layer}  val_acc={probe.val_accuracy}")

    # Load ReplacementModel (has CLT attached; its inner HookedTransformer is base_model)
    from circuit_tracer import ReplacementModel
    print(f"[patch] Loading {args.model} + CLT {args.scan}...")
    rep_model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)
    ht = _base_model(rep_model)   # underlying HookedTransformer
    ht.eval()
    print(f"[patch] Model loaded.  n_layers={ht.cfg.n_layers}")

    n_layers = ht.cfg.n_layers

    # Load pairs
    pairs = load_paired_prompts(Path(args.got_dir), n=args.n_pairs)
    print(f"[patch] {len(pairs)} matched pairs loaded")

    # Experiment A: layer sweep (uses HookedTransformer directly — exact, no CLT)
    sweep = run_layer_sweep(
        base_model=ht,
        pairs=pairs,
        probe_dir=probe_dir,
        probe_layer=probe_layer,
        n_layers=n_layers,
        max_len=args.max_len,
        device=args.device,
    )

    # Experiment B: per-token sweep at best layer
    token_layer = args.token_sweep_layer
    if token_layer is None:
        token_layer = sweep["best_layer_all_pos"]
    print(f"[patch] Using L{token_layer} for per-token sweep")

    token = run_token_sweep(
        base_model=ht,
        pairs=pairs,
        probe_dir=probe_dir,
        probe_layer=probe_layer,
        patch_layer=token_layer,
        max_len=args.max_len,
        device=args.device,
    )

    # Experiment C: CLT decomposition at critical layer
    clt_layer = args.clt_layer
    if clt_layer is None:
        clt_layer = sweep["best_layer_all_pos"]
    print(f"[patch] Using L{clt_layer} for CLT decomposition")

    clt_decomp = run_clt_decomposition(
        model=rep_model,
        base_model=ht,
        pairs=pairs,
        probe_dir=probe_dir,
        probe_layer=probe_layer,
        crit_layer=clt_layer,
        max_len=args.max_len,
        device=args.device,
    )

    # Save
    results = {
        "probe_layer":     probe_layer,
        "n_layers":        n_layers,
        "max_len":         args.max_len,
        "layer_sweep":     sweep,
        "token_sweep":     token,
        "clt_decomposition": clt_decomp,
    }
    out_path = out_dir / "layer_patching.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[patch] Saved {out_path}")

    # Print key findings
    print(f"\n[patch] === Key Findings ===")
    best_ap = sweep["best_layer_all_pos"]
    best_lp = sweep["best_layer_last_pos"]
    print(f"  All-pos  best layer: L{best_ap}  "
          f"transfer={sweep['per_layer'][best_ap]['all_pos_mean']:+.4f}")
    print(f"  Last-pos best layer: L{best_lp}  "
          f"transfer={sweep['per_layer'][best_lp]['last_pos_mean']:+.4f}")
    if token.get("best_offset") is not None:
        off = token["best_offset"]
        print(f"  Most informative token at L{token_layer}: offset −{off} from end  "
              f"(transfer={token['per_token'][off]['mean']:+.4f})")
    if "clt_coverage" in clt_decomp:
        print(f"  CLT coverage at L{clt_layer}: {clt_decomp['clt_coverage']:.3f}  "
              f"(full={clt_decomp['full_transfer_mean']:+.4f}  "
              f"CLT={clt_decomp['clt_transfer_mean']:+.4f})")

    # Plot
    plot_results(sweep, token, clt_decomp, out_dir)
    print(f"\n[patch] Done. Outputs in {out_dir}/")


if __name__ == "__main__":
    main()
