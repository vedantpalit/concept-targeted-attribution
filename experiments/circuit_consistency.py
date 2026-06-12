"""
Circuit Consistency Analysis: supernode-centric validation

The three supernodes identified by decoder alignment + feature labeling are:

  SN1 (gap reducers):    features with negative attribution graph δ; causal validation
                         shows they fire slightly more on FALSE statements, narrowing the
                         true-false gap by ~0.13 units.
  SN2 (entity-aligned):  features geometrically aligned with the probe (positive δ) but
                         with equal activation on true and false — NOT discriminating.
                         Causal validation gap_change ≈ 0.
  SN3 (discriminators):  sentence-boundary '.' features; highest cos_sim to probe AND
                         the strongest discriminating supernode (gap_change = -0.33).
                         Labeled 'scaffolding' originally but causal validation corrects this.

NOTE: causal validation (50 pairs) showed only ~8% of the truth gap (2.67 units) is
explained by SN1+SN2+SN3 combined.  Analysis (e) below searches for empirical
discriminators from the full 200-prompt attribution data.

This script validates whether the supernode structure holds up across 200 fresh
prompts by asking five questions:

  (a) Supernode attribution consistency
      For each prompt compute total attribution from each supernode:
        A_SN = Σ_{j ∈ SN} edge_weight_j
      Report mean ± std of A_SN for true vs. false prompts.
      Expected (from causal validation): SN3 has A_true > A_false; SN2 ≈ equal;
      SN1 has A_true < A_false (fires more on false).

  (b) Supernode separability
      Train a linear classifier on the 3D vector [A_SN1, A_SN2, A_SN3] to separate
      true from false prompts (leave-one-out or 5-fold CV).
      Accuracy > probe accuracy → supernode decomposition is sufficient.
      Accuracy ≈ probe accuracy → supernodes capture most of the truth signal.

  (c) Individual feature stability within supernodes
      For each prompt, record which features in each SN appear with non-zero attribution.
      Report: mean number of features active per prompt (true vs. false),
      and within-SN presence consistency (Jaccard of feature subsets).
      This tests whether the *supernode* is the stable unit (not individual features).

  (d) Attribution contribution breakdown
      What fraction of the total probe score is explained by SN1+SN2+SN3 combined?
      Plot stacked bar: SN1 / SN2 / SN3 / residual for true and false prompts.

  (e) Empirical discriminator discovery
      From per-feature attribution weights across all 200 prompts, compute
        disc_score(j) = mean_true_attr(j) - mean_false_attr(j)
      Report the top features by |disc_score|.  These are the empirically strongest
      discriminators and serve as candidates for a refined SN2 definition.

Results written to --out_dir/circuit_consistency.json and
--out_dir/plots/circuit_consistency.png.

Usage:
    python experiments/circuit_consistency.py \\
        --model      google/gemma-2-2b \\
        --scan       mntss/clt-gemma-2-2b-426k \\
        --probe      vis_graph/probe_best \\
        --got_dir    geometry-of-truth/datasets \\
        --out_dir    vis_graph/circuit_consistency \\
        --n_prompts  200 \\
        --max_token_len 60 \\
        --checkpoint_every 20 \\
        --device     cuda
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
# Supernodes (from decoder alignment + feature labeling)
# ---------------------------------------------------------------------------

SUPERNODES: dict[str, list[tuple[int, int]]] = {
    # Causal validation (50 pairs): gap_change = +0.127 → fires more on FALSE, narrows gap
    "SN1_gap_reducers": [
        (1, 3148),   # subword entity tokens, δ=-5.69 (attr. graph)
        (0, 7081),   # possessives/'has', δ=-4.16
        (1, 3872),   # relational predicates, δ=-2.21
        (0, 4135),   # commas in enumeration, δ=-0.82
    ],
    # Causal validation: gap_change = -0.017 ≈ 0 → geometrically aligned but NOT discriminating
    "SN2_entity_aligned": [
        (7,  8836),  # proper noun starts, promotes 18c English tokens, δ=+1.37
        (10, 6146),  # compound entity prefixes, δ=+1.17
        (9,  3396),  # capitalized content words, δ=+0.83
        (8,  8388),  # proper noun starts, δ=+0.80
        (14, 9117),  # international proper noun subwords, δ=+0.36
    ],
    # Causal validation: gap_change = -0.329 → BEST discriminator despite 'scaffolding' label
    "SN3_discriminators": [
        (13, 10283),  # general-knowledge '.', cos=0.217
        (0,  9784),   # sentence-final '.', cos=0.179
        (0,  9147),   # abbreviated sentence '.', cos=0.139
        (4,  6461),   # superlative statement '.', cos=0.129
        (6,  7607),   # location statement '.', cos=0.083
    ],
}

# Flat lookup: (enc_layer, feat_idx) -> supernode name
FEAT_TO_SN: dict[tuple[int, int], str] = {
    feat: sn_name
    for sn_name, feats in SUPERNODES.items()
    for feat in feats
}

ALL_SN_FEATS: set[tuple[int, int]] = set(FEAT_TO_SN.keys())


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_prompts(got_dir: Path, n: int, seed: int = 42) -> list[dict]:
    records: list[dict] = []
    for fname, ds_name in [
        ("counterfact_true_false.csv", "counterfact"),
        ("cities.csv",                 "cities"),
        ("companies_true_false.csv",   "companies"),
    ]:
        path = got_dir / fname
        if not path.exists():
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                stmt  = row.get("statement", "").strip()
                label = row.get("label", "").strip()
                if stmt and label in ("0", "1"):
                    records.append({"statement": stmt, "label": label, "dataset": ds_name})
    rng = random.Random(seed)
    rng.shuffle(records)
    out = records[:n]
    n_true  = sum(1 for r in out if r["label"] == "1")
    n_false = sum(1 for r in out if r["label"] == "0")
    print(f"  [data] {len(out)} prompts  (true={n_true}, false={n_false})")
    return out


# ---------------------------------------------------------------------------
# Extract per-supernode attributions from a graph
# ---------------------------------------------------------------------------

def extract_supernode_attributions(graph) -> dict:
    """
    From a probe attribution graph, compute:
      - total_score: sum of all edge weights into probe node
      - sn_attr[sn_name]: total attribution from that supernode
      - sn_features_active[sn_name]: set of (enc_layer, feat_idx) in SN that fired
      - residual_attr: total_score - sum of sn attributions

    Returns dict with all of the above plus per-feature weights.
    """
    adj      = graph.adjacency_matrix   # (total_nodes, total_nodes)
    active   = graph.active_features    # (total_active, 3): [enc_layer, pos, feat_idx]
    selected = graph.selected_features  # (n_selected,)
    n_feats  = len(selected)

    if n_feats == 0:
        return {
            "total_score": 0.0,
            "sn_attr": {sn: 0.0 for sn in SUPERNODES},
            "sn_features_active": {sn: [] for sn in SUPERNODES},
            "per_feature": {},
            "residual_attr": 0.0,
        }

    # Probe node is last row; edge weights into probe from each feature
    effects = adj[-1, :n_feats]   # (n_feats,)
    total_score = float(effects.sum())

    sn_attr: dict[str, float] = {sn: 0.0 for sn in SUPERNODES}
    sn_features_active: dict[str, list] = {sn: [] for sn in SUPERNODES}
    per_feature: dict[str, float] = {}

    for sel_idx in range(n_feats):
        g_idx = selected[sel_idx].item()
        enc_layer, _, feat_idx = active[g_idx].tolist()
        key = (int(enc_layer), int(feat_idx))
        w = float(effects[sel_idx])

        per_feature[f"{enc_layer}_{feat_idx}"] = w

        sn_name = FEAT_TO_SN.get(key)
        if sn_name is not None:
            sn_attr[sn_name] += w
            if abs(w) > 1e-6:
                sn_features_active[sn_name].append(key)

    sn_total = sum(sn_attr.values())
    residual = total_score - sn_total

    return {
        "total_score":          total_score,
        "sn_attr":              sn_attr,
        "sn_features_active":   {sn: list(v) for sn, v in sn_features_active.items()},
        "per_feature":          per_feature,
        "residual_attr":        residual,
    }


# ---------------------------------------------------------------------------
# Analysis (a): Supernode attribution consistency
# ---------------------------------------------------------------------------

def analyze_attribution_consistency(per_prompt: list[dict]) -> dict:
    """
    For each supernode, report mean ± std of total attribution on true vs. false.
    Also compute t-statistic (proxy for effect size).
    """
    true_recs  = [r for r in per_prompt if r["label"] == "1"]
    false_recs = [r for r in per_prompt if r["label"] == "0"]

    results = {}
    print(f"\n[consist] (a) Supernode attribution consistency:")
    print(f"  {'Supernode':25s}  {'True mean':>10}  {'True std':>9}  "
          f"{'False mean':>10}  {'False std':>9}  {'Δ (T-F)':>9}  {'t-stat':>7}")

    for sn_name in SUPERNODES:
        t_vals = [r["sn_attr"][sn_name] for r in true_recs]
        f_vals = [r["sn_attr"][sn_name] for r in false_recs]

        t_mean, t_std = float(np.mean(t_vals)), float(np.std(t_vals))
        f_mean, f_std = float(np.mean(f_vals)), float(np.std(f_vals))
        delta = t_mean - f_mean

        # Welch t-statistic
        nt, nf = len(t_vals), len(f_vals)
        se = np.sqrt(t_std**2 / nt + f_std**2 / nf) if (nt > 1 and nf > 1) else 1e-8
        t_stat = delta / (se + 1e-12)

        print(f"  {sn_name:25s}  {t_mean:+10.4f}  {t_std:9.4f}  "
              f"{f_mean:+10.4f}  {f_std:9.4f}  {delta:+9.4f}  {t_stat:+7.2f}")

        results[sn_name] = {
            "true_mean":  round(t_mean, 5),
            "true_std":   round(t_std,  5),
            "false_mean": round(f_mean, 5),
            "false_std":  round(f_std,  5),
            "delta":      round(delta,  5),
            "t_stat":     round(float(t_stat), 3),
            "n_true":     nt,
            "n_false":    nf,
            "true_vals":  [round(v, 5) for v in t_vals],
            "false_vals": [round(v, 5) for v in f_vals],
        }

    return results


# ---------------------------------------------------------------------------
# Analysis (b): Supernode separability
# ---------------------------------------------------------------------------

def _logistic_cv(X: np.ndarray, y: np.ndarray, n_folds: int = 5) -> tuple[float, float]:
    """
    Logistic regression with gradient descent, k-fold CV.
    Falls back here when sklearn is unavailable.
    """
    from scipy.special import expit as sigmoid

    n, d = X.shape
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mu) / sd

    rng = np.random.RandomState(42)
    idx = np.arange(n); rng.shuffle(idx)
    folds = np.array_split(idx, n_folds)

    accs = []
    for fi in range(n_folds):
        val_idx = folds[fi]
        tr_idx  = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
        Xtr, ytr   = Xs[tr_idx], y[tr_idx]
        Xval, yval = Xs[val_idx], y[val_idx]

        Xtr_b  = np.column_stack([Xtr,  np.ones(len(Xtr))])
        Xval_b = np.column_stack([Xval, np.ones(len(Xval))])
        w = np.zeros(d + 1)
        lr, C, n_iter = 0.5, 1.0, 600
        for _ in range(n_iter):
            p    = sigmoid(Xtr_b @ w)
            reg  = np.append(w[:-1] / C, 0.0)
            grad = Xtr_b.T @ (p - ytr) / len(ytr) + reg / n
            w   -= lr * grad

        preds = (sigmoid(Xval_b @ w) >= 0.5).astype(int)
        accs.append(float((preds == yval).mean()))

    return float(np.mean(accs)), float(np.std(accs))


def analyze_separability(per_prompt: list[dict]) -> dict:
    """
    Train a logistic regression on [A_SN1, A_SN2, A_SN3] to separate true/false.
    Uses sklearn if available, otherwise falls back to numpy logistic regression.
    5-fold CV for n > 100, LOO otherwise.
    """
    _sklearn_ok = False
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score, LeaveOneOut
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        _sklearn_ok = True
    except ImportError:
        print("  [warn] sklearn not found — using numpy logistic regression fallback")

    sn_names = list(SUPERNODES.keys())
    X = np.array([[r["sn_attr"][sn] for sn in sn_names] for r in per_prompt])
    y = np.array([1 if r["label"] == "1" else 0 for r in per_prompt])

    n = len(per_prompt)
    n_folds = n if n <= 100 else 5
    cv_label = "LOO" if n <= 100 else "5-fold"

    results = {}
    print(f"\n[consist] (b) Supernode separability (LR, {cv_label} CV):")

    def _cv_acc(Xsub: np.ndarray) -> tuple[float, float]:
        if _sklearn_ok:
            pipe = Pipeline([("sc", StandardScaler()),
                             ("lr", LogisticRegression(C=1.0, max_iter=500))])
            cv   = LeaveOneOut() if n <= 100 else 5
            sc   = cross_val_score(pipe, Xsub, y, cv=cv, scoring="accuracy")
            return float(sc.mean()), float(sc.std())
        else:
            return _logistic_cv(Xsub, y, n_folds=n_folds)

    acc_all, std_all = _cv_acc(X)
    print(f"  [SN1+SN2+SN3]:  acc={acc_all:.3f} ± {std_all:.3f}")
    results["all_supernodes"] = {"accuracy": round(acc_all, 4), "std": round(std_all, 4)}

    for i, sn in enumerate(sn_names):
        acc_i, std_i = _cv_acc(X[:, i:i+1])
        print(f"  [{sn}]: acc={acc_i:.3f} ± {std_i:.3f}")
        results[sn] = {"accuracy": round(acc_i, 4), "std": round(std_i, 4)}

    sn2_idx = sn_names.index("SN2_entity_aligned")
    sn3_idx = sn_names.index("SN3_discriminators")
    acc_23, std_23 = _cv_acc(X[:, [sn2_idx, sn3_idx]])
    print(f"  [SN2+SN3]:      acc={acc_23:.3f} ± {std_23:.3f}")
    results["SN2_SN3"] = {"accuracy": round(acc_23, 4), "std": round(std_23, 4)}

    X_probe = np.array([[r["total_score"]] for r in per_prompt])
    acc_probe, std_probe = _cv_acc(X_probe)
    print(f"  [total probe score (baseline)]: acc={acc_probe:.3f} ± {std_probe:.3f}")
    results["probe_score_baseline"] = {"accuracy": round(acc_probe, 4), "std": round(std_probe, 4)}

    return results


# ---------------------------------------------------------------------------
# Analysis (c): Individual feature stability within supernodes
# ---------------------------------------------------------------------------

def analyze_feature_stability(per_prompt: list[dict]) -> dict:
    """
    For each supernode, per prompt:
      - How many of its member features are active (have non-zero attribution)?
      - Jaccard of the active-feature subsets across prompts (true vs. false separately)

    This tests whether the supernode is the stable unit vs. individual features.
    """
    def jaccard(a: set, b: set) -> float:
        if not a and not b:
            return 1.0
        u = len(a | b)
        return len(a & b) / u if u else 0.0

    def sample_pairwise(sets: list[set], max_pairs: int = 500) -> list[float]:
        rng = random.Random(42)
        n = len(sets)
        pairs = [(i, j) for i in range(n) for j in range(i+1, n)]
        if len(pairs) > max_pairs:
            pairs = rng.sample(pairs, max_pairs)
        return [jaccard(sets[i], sets[j]) for i, j in pairs]

    true_recs  = [r for r in per_prompt if r["label"] == "1"]
    false_recs = [r for r in per_prompt if r["label"] == "0"]

    results = {}
    print(f"\n[consist] (c) Individual feature stability within supernodes:")
    print(f"  {'SN':25s}  {'SN size':>7}  "
          f"{'T active/prompt':>15}  {'F active/prompt':>15}  "
          f"{'Jaccard TT':>11}  {'Jaccard FF':>11}  {'Jaccard TF':>11}")

    for sn_name, sn_feats in SUPERNODES.items():
        sn_size = len(sn_feats)
        sn_feat_set = set(sn_feats)

        # Active feature subsets per prompt (only SN members)
        true_active_sets  = [set(r["sn_features_active"][sn_name]) for r in true_recs]
        false_active_sets = [set(r["sn_features_active"][sn_name]) for r in false_recs]

        t_counts = [len(s) for s in true_active_sets]
        f_counts = [len(s) for s in false_active_sets]

        t_active_mean = float(np.mean(t_counts)) if t_counts else 0.0
        f_active_mean = float(np.mean(f_counts)) if f_counts else 0.0

        tt_jac = sample_pairwise(true_active_sets)
        ff_jac = sample_pairwise(false_active_sets)

        # Cross Jaccard (true vs. false)
        rng = random.Random(42)
        cross_pairs = [(i, j) for i in range(len(true_active_sets))
                               for j in range(len(false_active_sets))]
        if len(cross_pairs) > 500:
            cross_pairs = rng.sample(cross_pairs, 500)
        tf_jac_vals = [jaccard(true_active_sets[i], false_active_sets[j])
                       for i, j in cross_pairs]

        tt_mean = float(np.mean(tt_jac))  if tt_jac  else 0.0
        ff_mean = float(np.mean(ff_jac))  if ff_jac  else 0.0
        tf_mean = float(np.mean(tf_jac_vals)) if tf_jac_vals else 0.0

        print(f"  {sn_name:25s}  {sn_size:>7}  "
              f"{t_active_mean:>15.2f}  {f_active_mean:>15.2f}  "
              f"{tt_mean:>11.4f}  {ff_mean:>11.4f}  {tf_mean:>11.4f}")

        # Per-feature frequency within each supernode
        feat_freq_true  = defaultdict(int)
        feat_freq_false = defaultdict(int)
        for r in true_recs:
            for f in r["sn_features_active"][sn_name]:
                feat_freq_true[f] += 1
        for r in false_recs:
            for f in r["sn_features_active"][sn_name]:
                feat_freq_false[f] += 1

        per_feature_freq = []
        for feat in sn_feats:
            ft = feat_freq_true[feat]  / max(len(true_recs),  1)
            ff = feat_freq_false[feat] / max(len(false_recs), 1)
            per_feature_freq.append({
                "enc_layer": feat[0], "feat_idx": feat[1],
                "freq_true": round(ft, 4), "freq_false": round(ff, 4),
                "delta_freq": round(ft - ff, 4),
            })

        results[sn_name] = {
            "sn_size":           sn_size,
            "true_active_mean":  round(t_active_mean,  4),
            "false_active_mean": round(f_active_mean,  4),
            "jaccard_tt_mean":   round(tt_mean, 4),
            "jaccard_ff_mean":   round(ff_mean, 4),
            "jaccard_tf_mean":   round(tf_mean, 4),
            "per_feature_freq":  per_feature_freq,
            "true_active_counts":  t_counts,
            "false_active_counts": f_counts,
        }

    return results


# ---------------------------------------------------------------------------
# Analysis (d): Attribution contribution breakdown
# ---------------------------------------------------------------------------

def analyze_contribution_breakdown(per_prompt: list[dict]) -> dict:
    """
    Per prompt, fraction of total probe score explained by each supernode
    and the residual. Report as mean across true and false prompts.
    """
    true_recs  = [r for r in per_prompt if r["label"] == "1"]
    false_recs = [r for r in per_prompt if r["label"] == "0"]

    results = {}
    print(f"\n[consist] (d) Attribution breakdown (fraction of total probe score):")
    print(f"  {'Component':25s}  {'True mean':>10}  {'False mean':>10}  {'Δ':>8}")

    components = list(SUPERNODES.keys()) + ["residual_attr"]
    for comp in components:
        if comp == "residual_attr":
            t_fracs = [r["residual_attr"] / (abs(r["total_score"]) + 1e-9) for r in true_recs]
            f_fracs = [r["residual_attr"] / (abs(r["total_score"]) + 1e-9) for r in false_recs]
        else:
            t_fracs = [r["sn_attr"][comp] / (abs(r["total_score"]) + 1e-9) for r in true_recs]
            f_fracs = [r["sn_attr"][comp] / (abs(r["total_score"]) + 1e-9) for r in false_recs]

        t_m = float(np.mean(t_fracs))
        f_m = float(np.mean(f_fracs))
        print(f"  {comp:25s}  {t_m:+10.4f}  {f_m:+10.4f}  {t_m-f_m:+8.4f}")

        results[comp] = {
            "true_mean_frac":  round(t_m, 5),
            "false_mean_frac": round(f_m, 5),
            "delta_frac":      round(t_m - f_m, 5),
            "true_fracs":      [round(v, 5) for v in t_fracs],
            "false_fracs":     [round(v, 5) for v in f_fracs],
        }

    # Total SN coverage
    sn_names = list(SUPERNODES.keys())
    for label, recs in [("true", true_recs), ("false", false_recs)]:
        total_fracs = [
            sum(r["sn_attr"][sn] for sn in sn_names) / (abs(r["total_score"]) + 1e-9)
            for r in recs
        ]
        print(f"  SN1+SN2+SN3 total ({label}): {float(np.mean(total_fracs)):+.4f}")

    return results


# ---------------------------------------------------------------------------
# Analysis (e): Empirical discriminator discovery
# ---------------------------------------------------------------------------

def analyze_empirical_discriminators(per_prompt: list[dict], top_k: int = 20) -> dict:
    """
    From per-feature attribution weights across all prompts, identify which features
    actually discriminate true from false.

    For each feature seen in enough prompts, compute:
      disc_score = mean_attr_on_true - mean_attr_on_false

    Positive disc_score → feature has higher attribution on true statements (pro-truth).
    Negative disc_score → feature has higher attribution on false statements (pro-false).

    Features with high |disc_score| that are NOT already in our supernodes are
    candidates for a refined SN2 definition.
    """
    true_recs  = [r for r in per_prompt if r["label"] == "1"]
    false_recs = [r for r in per_prompt if r["label"] == "0"]
    n_true, n_false = len(true_recs), len(false_recs)

    # Collect per-feature attribution values (absent = 0.0)
    true_feat_attrs:  dict[str, list[float]] = defaultdict(list)
    false_feat_attrs: dict[str, list[float]] = defaultdict(list)

    for r in true_recs:
        for feat_key, w in r.get("per_feature", {}).items():
            true_feat_attrs[feat_key].append(float(w))
    for r in false_recs:
        for feat_key, w in r.get("per_feature", {}).items():
            false_feat_attrs[feat_key].append(float(w))

    all_feat_keys = set(true_feat_attrs.keys()) | set(false_feat_attrs.keys())

    # Require feature seen in at least 5% of prompts total
    min_seen = max(5, len(per_prompt) // 20)

    feat_stats = []
    for feat_key in all_feat_keys:
        t_vals = true_feat_attrs.get(feat_key, [])
        f_vals = false_feat_attrs.get(feat_key, [])
        if len(t_vals) + len(f_vals) < min_seen:
            continue

        # Pad with zeros for prompts where the feature was inactive
        t_full = t_vals + [0.0] * (n_true  - len(t_vals))
        f_full = f_vals + [0.0] * (n_false - len(f_vals))

        t_mean = float(np.mean(t_full))
        f_mean = float(np.mean(f_full))
        disc   = t_mean - f_mean

        parts = feat_key.split("_", 1)
        enc_layer = int(parts[0])
        feat_idx  = int(parts[1])

        feat_stats.append({
            "feat_key":           feat_key,
            "enc_layer":          enc_layer,
            "feat_idx":           feat_idx,
            "true_mean_attr":     round(t_mean, 5),
            "false_mean_attr":    round(f_mean, 5),
            "discriminator_score": round(disc, 5),
            "n_true_active":      len(t_vals),
            "n_false_active":     len(f_vals),
            "in_supernode":       FEAT_TO_SN.get((enc_layer, feat_idx)),
        })

    # Sort by discriminator score
    feat_stats.sort(key=lambda x: x["discriminator_score"], reverse=True)

    top_true_disc  = feat_stats[:top_k]                    # highest positive disc_score
    top_false_disc = feat_stats[-(top_k):][::-1]           # most negative disc_score

    print(f"\n[consist] (e) Empirical discriminators  (n_features analysed={len(feat_stats)}):")
    print(f"  Top TRUE-discriminators  (fire MORE on true → pro-truth):")
    print(f"    {'Feature':15s}  {'disc_score':>12}  {'true_mean':>10}  {'false_mean':>10}  {'SN':20s}")
    for f in top_true_disc[:10]:
        sn = f["in_supernode"] or "—"
        print(f"    L{f['enc_layer']}F{f['feat_idx']:<8d}  {f['discriminator_score']:+12.4f}  "
              f"{f['true_mean_attr']:+10.4f}  {f['false_mean_attr']:+10.4f}  {sn}")

    print(f"  Top FALSE-discriminators (fire MORE on false → anti-truth):")
    print(f"    {'Feature':15s}  {'disc_score':>12}  {'true_mean':>10}  {'false_mean':>10}  {'SN':20s}")
    for f in top_false_disc[:10]:
        sn = f["in_supernode"] or "—"
        print(f"    L{f['enc_layer']}F{f['feat_idx']:<8d}  {f['discriminator_score']:+12.4f}  "
              f"{f['true_mean_attr']:+10.4f}  {f['false_mean_attr']:+10.4f}  {sn}")

    return {
        "n_features_analyzed":    len(feat_stats),
        "top_true_discriminators":  top_true_disc,
        "top_false_discriminators": top_false_disc,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(
    consistency: dict,
    separability: dict,
    stability: dict,
    breakdown: dict,
    out_dir: Path,
) -> None:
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
    RED    = "#DC2626"
    GREEN  = "#16A34A"
    ORANGE = "#EA580C"
    GRAY   = "#6B7280"
    PURPLE = "#7C3AED"

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    sn_names  = list(SUPERNODES.keys())
    sn_labels = ["SN1\nGap-Red.", "SN2\nEntity-Aln.", "SN3\nDiscr."]

    # ── (0,0) Supernode attribution: true vs false box+strip ──────────────
    ax = axes[0, 0]
    x_pos = np.arange(len(sn_names))
    width = 0.35

    for ci, (label, color, offset) in enumerate([("true", BLUE, -width/2), ("false", RED, width/2)]):
        key = f"{label}_vals"
        for si, sn in enumerate(sn_names):
            vals = consistency[sn][key]
            bp = ax.boxplot(vals, positions=[x_pos[si] + offset], widths=width*0.8,
                            patch_artist=True, notch=False,
                            boxprops=dict(facecolor=color, alpha=0.5),
                            medianprops=dict(color="white", linewidth=2),
                            whiskerprops=dict(color=color),
                            capprops=dict(color=color),
                            flierprops=dict(marker="o", markersize=2, color=color, alpha=0.4),
                            )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(sn_labels, fontsize=10)
    ax.set_ylabel("Total attribution to probe", fontsize=11)
    ax.set_title("(a) Supernode Attribution: True vs. False", fontsize=11, fontweight="bold")

    # Legend
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=BLUE, alpha=0.6, label="True"),
                        Patch(facecolor=RED,  alpha=0.6, label="False")],
              fontsize=9, loc="upper right")

    # Annotate t-stats
    for si, sn in enumerate(sn_names):
        t = consistency[sn]["t_stat"]
        d = consistency[sn]["delta"]
        ax.annotate(f"t={t:+.1f}\nΔ={d:+.3f}", xy=(x_pos[si], ax.get_ylim()[1] * 0.92),
                    ha="center", fontsize=7.5, color=GRAY)

    # ── (0,1) Separability bar chart ──────────────────────────────────────
    ax2 = axes[0, 1]
    sep_keys   = ["probe_score_baseline", "SN1_gap_reducers", "SN2_entity_aligned",
                  "SN3_discriminators", "SN2_SN3", "all_supernodes"]
    sep_labels = ["Probe\n(baseline)", "SN1\nalone", "SN2\nalone",
                  "SN3\nalone", "SN2+SN3", "SN1+2+3"]
    sep_accs   = [separability.get(k, {}).get("accuracy", 0.0) for k in sep_keys]
    sep_stds   = [separability.get(k, {}).get("std", 0.0) for k in sep_keys]
    colors_bar = [GRAY, RED, BLUE, ORANGE, PURPLE, GREEN]

    bars = ax2.bar(np.arange(len(sep_keys)), sep_accs, yerr=sep_stds,
                   color=colors_bar, edgecolor="white", alpha=0.85,
                   capsize=4, linewidth=0.5)
    ax2.set_xticks(np.arange(len(sep_keys)))
    ax2.set_xticklabels(sep_labels, fontsize=9)
    ax2.set_ylim(0.4, 1.05)
    ax2.axhline(0.5, color=GRAY, linewidth=1, linestyle="--", label="Chance (50%)")
    ax2.set_ylabel("Classification accuracy (CV)", fontsize=11)
    ax2.set_title("(b) Separability: Linear Classifier on Supernode Attributions",
                  fontsize=11, fontweight="bold")
    ax2.legend(fontsize=9)

    for bar, acc in zip(bars, sep_accs):
        ax2.text(bar.get_x() + bar.get_width()/2, acc + 0.01, f"{acc:.2f}",
                 ha="center", va="bottom", fontsize=8)

    # ── (1,0) Feature stability: SN2 + SN3 side by side ─────────────────
    ax3 = axes[1, 0]
    all_feat_rows = []
    feat_sn_color = []
    for sn_key, color in [("SN2_entity_aligned", BLUE), ("SN3_discriminators", ORANGE)]:
        for f in stability.get(sn_key, {}).get("per_feature_freq", []):
            all_feat_rows.append(f)
            feat_sn_color.append(color)
    if all_feat_rows:
        feat_labels = [f"L{f['enc_layer']}F{f['feat_idx']}" for f in all_feat_rows]
        freq_true  = [f["freq_true"]  for f in all_feat_rows]
        freq_false = [f["freq_false"] for f in all_feat_rows]
        x3 = np.arange(len(feat_labels))
        w3 = 0.35
        ax3.bar(x3 - w3/2, freq_true,  w3, color=feat_sn_color, alpha=0.8, label="_nolegend_")
        ax3.bar(x3 + w3/2, freq_false, w3, color=feat_sn_color, alpha=0.4, label="_nolegend_")
        ax3.set_xticks(x3)
        ax3.set_xticklabels(feat_labels, fontsize=7, rotation=35, ha="right")
        ax3.set_ylim(0, 1.1)
        ax3.set_ylabel("Fraction of prompts active", fontsize=11)
        ax3.set_title("(c) Feature Activity (SN2+SN3): True (dark) vs. False (light)",
                      fontsize=11, fontweight="bold")
        from matplotlib.patches import Patch
        ax3.legend(handles=[Patch(facecolor=BLUE,   alpha=0.8, label="SN2 entity-aligned"),
                             Patch(facecolor=ORANGE, alpha=0.8, label="SN3 discriminators")],
                   fontsize=8)

    # ── (1,1) Attribution breakdown stacked bar ───────────────────────────
    ax4 = axes[1, 1]
    components = list(SUPERNODES.keys()) + ["residual_attr"]
    comp_labels = ["SN1\nGap-Red.", "SN2\nEnt-Aln.", "SN3\nDiscr.", "Residual"]
    comp_colors = [RED, BLUE, ORANGE, GRAY]

    for ci, (label, x_off) in enumerate([("true", 0.0), ("false", 1.0)]):
        bottom = 0.0
        for comp, clr in zip(components, comp_colors):
            val = breakdown.get(comp, {}).get(f"{label}_mean_frac", 0.0)
            if val >= 0:
                ax4.bar(x_off, val, bottom=bottom, color=clr, alpha=0.8,
                        edgecolor="white", linewidth=0.5)
                bottom += val

    ax4.set_xticks([0.0, 1.0])
    ax4.set_xticklabels(["True", "False"], fontsize=11)
    ax4.set_ylabel("Fraction of probe score", fontsize=11)
    ax4.set_title("(d) Attribution Breakdown\n(fraction of total probe score)",
                  fontsize=11, fontweight="bold")
    from matplotlib.patches import Patch
    ax4.legend(handles=[Patch(facecolor=c, alpha=0.8, label=l)
                         for c, l in zip(comp_colors, comp_labels)],
               fontsize=9, loc="upper right")

    fig.tight_layout()
    plot_path = out_dir / "plots" / "circuit_consistency.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {plot_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Circuit consistency: supernode-centric validation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model",      required=True)
    parser.add_argument("--scan",       required=True)
    parser.add_argument("--probe",      required=True)
    parser.add_argument("--got_dir",    default="geometry-of-truth/datasets")
    parser.add_argument("--out_dir",    default="vis_graph/circuit_consistency")
    parser.add_argument("--n_prompts",  type=int, default=200)
    parser.add_argument("--max_token_len", type=int, default=60)
    parser.add_argument("--checkpoint_every", type=int, default=20)
    parser.add_argument("--device",     default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "ckpt_consistency.json"

    # Load probe
    from cta.probe import LinearProbe
    probe = LinearProbe.load(args.probe, device=args.device)
    probe_dir   = F.normalize(probe.direction.float(), dim=0).to(args.device)
    probe_layer = probe.layer
    print(f"[consist] Probe: layer={probe_layer}  val_acc={probe.val_accuracy}")

    # Load model
    from circuit_tracer import ReplacementModel
    print(f"[consist] Loading {args.model}...")
    model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)
    print(f"[consist] Model loaded.")

    from cta_modified.attribution import attribute_with_probe

    # Load + filter prompts
    got_dir  = Path(args.got_dir)
    all_recs = load_prompts(got_dir, n=args.n_prompts * 3)
    prompts: list[dict] = []
    for rec in all_recs:
        ids = model.ensure_tokenized(rec["statement"])
        if ids.shape[-1] <= args.max_token_len:
            prompts.append(rec)
        if len(prompts) >= args.n_prompts:
            break
    print(f"[consist] After length filter: {len(prompts)} prompts")

    # Resume from checkpoint
    per_prompt_results: list[dict] = []
    start_idx = 0
    if ckpt_path.exists():
        ckpt = json.loads(ckpt_path.read_text())
        per_prompt_results = ckpt.get("per_prompt", [])
        start_idx = len(per_prompt_results)
        print(f"[consist] Resumed from checkpoint: {start_idx} prompts done")

    # Main attribution loop
    for i, rec in enumerate(prompts):
        if i < start_idx:
            continue
        stmt  = rec["statement"]
        label = rec["label"]
        if i % 10 == 0:
            print(f"  [consist] {i}/{len(prompts)}: {stmt[:55]!r}", flush=True)

        try:
            graph = attribute_with_probe(
                prompt=stmt,
                model=model,
                probe_direction=probe_dir,
                probe_layer=probe_layer,
                max_feature_nodes=2000,
            )
            entry = extract_supernode_attributions(graph)
        except Exception as e:
            torch.cuda.empty_cache()
            print(f"  [warn] {e}")
            entry = {
                "total_score": 0.0,
                "sn_attr": {sn: 0.0 for sn in SUPERNODES},
                "sn_features_active": {sn: [] for sn in SUPERNODES},
                "per_feature": {},
                "residual_attr": 0.0,
            }

        entry["statement"] = stmt
        entry["label"]     = label
        entry["dataset"]   = rec["dataset"]
        # sn_features_active: convert tuples to lists for JSON
        entry["sn_features_active"] = {
            sn: [list(f) for f in v]
            for sn, v in entry["sn_features_active"].items()
        }
        per_prompt_results.append(entry)

        if (i + 1) % args.checkpoint_every == 0:
            ckpt_path.write_text(json.dumps({"per_prompt": per_prompt_results}, indent=1))
            print(f"  [ckpt] {i+1} saved")

    ckpt_path.write_text(json.dumps({"per_prompt": per_prompt_results}, indent=1))
    print(f"[consist] Attribution done. {len(per_prompt_results)} prompts.")

    # Restore tuples in sn_features_active for analysis
    for r in per_prompt_results:
        r["sn_features_active"] = {
            sn: [tuple(f) for f in v]
            for sn, v in r["sn_features_active"].items()
        }

    n_true  = sum(1 for r in per_prompt_results if r["label"] == "1")
    n_false = sum(1 for r in per_prompt_results if r["label"] == "0")
    print(f"[consist] True: {n_true}  False: {n_false}")

    # Run analyses
    consistency   = analyze_attribution_consistency(per_prompt_results)
    separability  = analyze_separability(per_prompt_results)
    stability     = analyze_feature_stability(per_prompt_results)
    breakdown     = analyze_contribution_breakdown(per_prompt_results)
    empirical     = analyze_empirical_discriminators(per_prompt_results, top_k=20)

    # Save
    results = {
        "n_prompts":    len(per_prompt_results),
        "n_true":       n_true,
        "n_false":      n_false,
        "supernodes":   {sn: [list(f) for f in feats] for sn, feats in SUPERNODES.items()},
        "attribution_consistency":     consistency,
        "separability":                separability,
        "feature_stability":           stability,
        "contribution_breakdown":      breakdown,
        "empirical_discriminators":    empirical,
    }

    out_path = out_dir / "circuit_consistency.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[consist] → circuit_consistency.json saved")

    # Key findings summary
    print(f"\n[consist] === Key Findings ===")
    print(f"  SN2 entity-aligned delta (T-F): {consistency['SN2_entity_aligned']['delta']:+.4f}  "
          f"t={consistency['SN2_entity_aligned']['t_stat']:+.2f}")
    print(f"  SN3 discriminator delta (T-F):  {consistency['SN3_discriminators']['delta']:+.4f}  "
          f"t={consistency['SN3_discriminators']['t_stat']:+.2f}")
    print(f"  SN1 gap-reducer delta (T-F):    {consistency['SN1_gap_reducers']['delta']:+.4f}  "
          f"t={consistency['SN1_gap_reducers']['t_stat']:+.2f}")
    print(f"  Separability (SN1+2+3):         {separability['all_supernodes']['accuracy']:.3f}")
    print(f"  Separability (SN3 alone):       {separability['SN3_discriminators']['accuracy']:.3f}")

    # Plot
    plot_results(consistency, separability, stability, breakdown, out_dir)
    print(f"\n[consist] Done. All outputs in {out_dir}/")


if __name__ == "__main__":
    main()
