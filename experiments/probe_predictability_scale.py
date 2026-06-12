"""
Probe Predictability from Graph Structure (SCALE version)

Scaled replication of experiments/probe_predictability.py using 100 probe
attribution graphs per (concept, layer) instead of one representative graph.

Design rationale
----------------
The original analysis had one data point per (concept, layer): a single
representative graph. Its structural features (n_clt_nodes, gini_influence,
graph_density, etc.) carried noise from that one prompt.

At scale we have 100 prompts per (concept, layer) in vis_graph_<concept>_predictor/.
Graph structural properties are predominantly probe-level (a property of the
probe direction being attributed), not prompt-level — different prompts at the
same layer all attribute the SAME probe with fixed thresholds, so the topology
is largely determined by the probe. We therefore AVERAGE the per-prompt
structural feature vectors to obtain a single, much more reliable feature vector
per (concept, layer). Total data points: 4 concepts x 26 layers = 104, same as
the original — only the feature estimates are more reliable.

Layer-confound handling
-----------------------
1. The existing layer_baseline model predicts the mean val_acc per layer across
   concepts. If a regressor's R² does not exceed this baseline, it is only
   learning the layer trend (later layers = higher val_acc).
2. Group-aware CV holds out entire (concept, layer) groups, so the model must
   generalise across layers it has not seen.
3. ADDITIONAL: we report a parallel set of results with the target de-meaned
   within concept (y_demeaned = val_acc - mean_val_acc_for_concept). This
   removes overall concept-level differences in probe accuracy, forcing the
   regressor to explain within-concept layer-to-layer variation only.

Inputs
------
  vis_graph_<concept>_predictor/graph_files/<concept>_L{L}_p{pidx}.json  (100 per layer)
  vis_graph_<orig_dir>/layer_summary.json                                (val_acc per layer)

Outputs
-------
  experiments/predictability_results/probe_predictability_scale.json
  experiments/predictability_results/probe_predictability_scale_features.csv

Usage
-----
  python experiments/probe_predictability_scale.py --root_dir .
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor


# ---------------------------------------------------------------------------
# Concept config — scale graph dir + original dir holding layer_summary.json
# ---------------------------------------------------------------------------

CONCEPT_CONFIGS = {
    "toxicity":     {"scale_dir": "vis_graph_toxicity_predictor",     "orig_dir": "vis_graph_tox"},
    "sentiment":    {"scale_dir": "vis_graph_sentiment_predictor",    "orig_dir": "vis_graph_sentiment"},
    "reasoning":    {"scale_dir": "vis_graph_reasoning_predictor",    "orig_dir": "vis_graph_mem"},
    "truthfulness": {"scale_dir": "vis_graph_truthfulness_predictor", "orig_dir": "vis_graph_truth"},
}
N_PROMPTS = 100
LAYERS    = list(range(0, 26))


# ---------------------------------------------------------------------------
# Helpers (identical to probe_predictability.py)
# ---------------------------------------------------------------------------

def safe_mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else 0.0

def safe_std(xs):
    xs = [x for x in xs if x == x]
    if len(xs) < 2:
        return 0.0
    mu = sum(xs) / len(xs)
    var = sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)
    return math.sqrt(var)

def gini(values):
    arr = sorted(abs(v) for v in values if v == v)
    n = len(arr)
    if n == 0:
        return 0.0
    total = sum(arr)
    if total == 0:
        return 0.0
    weighted = sum((i + 1) * v for i, v in enumerate(arr))
    return (2 * weighted) / (n * total) - (n + 1) / n

def effective_circuit_size(values, threshold=0.90):
    arr = sorted((abs(v) for v in values if v == v), reverse=True)
    total = sum(arr)
    if total == 0:
        return 0
    cumsum = 0.0
    for i, v in enumerate(arr):
        cumsum += v
        if cumsum / total >= threshold:
            return i + 1
    return len(arr)


# ---------------------------------------------------------------------------
# Feature extraction (identical to probe_predictability.py)
# ---------------------------------------------------------------------------

def extract_features(graph_json: dict) -> dict:
    """Mirror of CRV §C.1: Global / Node-stats / Topological."""
    nodes = graph_json.get("nodes", [])
    links = graph_json.get("links", [])
    meta  = graph_json.get("metadata", {})

    feature_nodes = [n for n in nodes if not n.get("is_target_logit", False)]
    clt_nodes  = [n for n in feature_nodes
                  if n.get("feature_type") == "cross layer transcoder"]
    error_nodes = [n for n in feature_nodes
                   if "error" in str(n.get("feature_type", "")).lower()]
    embed_nodes = [n for n in feature_nodes
                   if "embed" in str(n.get("feature_type", "")).lower()]
    target_logits = [n for n in nodes if n.get("is_target_logit", False)]
    target_ids = {n["node_id"] for n in target_logits}

    influences   = [n.get("influence", 0.0) for n in feature_nodes]
    activations  = [n.get("activation", 0.0) for n in feature_nodes
                    if n.get("feature_type") == "cross layer transcoder"]
    edge_weights = [abs(l.get("weight", 0.0)) for l in links]

    clt_layers = []
    for n in clt_nodes:
        try:
            clt_layers.append(int(n["layer"]))
        except (KeyError, ValueError, TypeError):
            pass
    n_early = sum(1 for l in clt_layers if 0 <= l <= 8)
    n_mid   = sum(1 for l in clt_layers if 9 <= l <= 17)
    n_late  = sum(1 for l in clt_layers if 18 <= l <= 25)

    in_counts  = defaultdict(int)
    out_counts = defaultdict(int)
    edge_to_logit = []
    for l in links:
        in_counts[l.get("target", "")] += 1
        out_counts[l.get("source", "")] += 1
        if l.get("target") in target_ids:
            edge_to_logit.append(abs(l.get("weight", 0.0)))

    n_nodes_total = max(len(feature_nodes), 1)
    n_links = len(links)
    density = n_links / (n_nodes_total * (n_nodes_total - 1)) if n_nodes_total > 1 else 0.0

    return {
        "n_feature_nodes":    len(feature_nodes),
        "n_clt_nodes":        len(clt_nodes),
        "n_error_nodes":      len(error_nodes),
        "n_embed_nodes":      len(embed_nodes),
        "n_target_logits":    len(target_logits),
        "log_n_links":        math.log1p(n_links),
        "replacement_score":  meta.get("replacement_score", float("nan")),
        "completeness_score": meta.get("completeness_score", float("nan")),
        "mean_influence":   safe_mean(influences),
        "max_influence":    max(influences) if influences else 0.0,
        "std_influence":    safe_std(influences),
        "mean_activation":  safe_mean(activations),
        "max_activation":   max(activations) if activations else 0.0,
        "std_activation":   safe_std(activations),
        "gini_influence":   gini(influences),
        "ecs_90":           effective_circuit_size(influences, 0.90),
        "ecs_75":           effective_circuit_size(influences, 0.75),
        "frac_ecs_90":      effective_circuit_size(influences, 0.90) / n_nodes_total,
        "n_clt_early":      n_early,
        "n_clt_mid":        n_mid,
        "n_clt_late":       n_late,
        "frac_clt_late":    n_late / max(len(clt_nodes), 1),
        "mean_clt_layer":   safe_mean(clt_layers),
        "graph_density":    density,
        "mean_edge_weight": safe_mean(edge_weights),
        "max_edge_weight":  max(edge_weights) if edge_weights else 0.0,
        "std_edge_weight":  safe_std(edge_weights),
        "gini_edge_weight": gini(edge_weights),
        "indegree_gini":    gini(list(in_counts.values())),
        "outdegree_gini":   gini(list(out_counts.values())),
        "mean_indegree":    safe_mean(list(in_counts.values())),
        "max_indegree":     max(in_counts.values()) if in_counts else 0,
        "sum_logit_edge":   sum(edge_to_logit),
        "max_logit_edge":   max(edge_to_logit) if edge_to_logit else 0.0,
        "n_logit_edges":    len(edge_to_logit),
    }


FEATURE_FAMILIES = {
    "global": ["n_feature_nodes", "n_clt_nodes", "n_error_nodes", "n_embed_nodes",
               "n_target_logits", "log_n_links", "replacement_score", "completeness_score"],
    "node":   ["mean_influence", "max_influence", "std_influence",
               "mean_activation", "max_activation", "std_activation",
               "gini_influence", "ecs_90", "ecs_75", "frac_ecs_90",
               "n_clt_early", "n_clt_mid", "n_clt_late", "frac_clt_late", "mean_clt_layer"],
    "topo":   ["graph_density", "mean_edge_weight", "max_edge_weight", "std_edge_weight",
               "gini_edge_weight", "indegree_gini", "outdegree_gini",
               "mean_indegree", "max_indegree",
               "sum_logit_edge", "max_logit_edge", "n_logit_edges"],
}
ALL_FEATURES = FEATURE_FAMILIES["global"] + FEATURE_FAMILIES["node"] + FEATURE_FAMILIES["topo"]


# ---------------------------------------------------------------------------
# Data loading — average structural features across 100 prompts per (c, L)
# ---------------------------------------------------------------------------

def load_dataset_scale(root: Path, concepts: list[str]) -> list[dict]:
    """One row per (concept, layer), with structural features averaged across
    the up-to-100 prompts available in vis_graph_<concept>_predictor/graph_files/.

    val_acc is read from the original layer_summary.json (probe_val_accs) so the
    target is identical to probe_predictability.py.
    """
    rows = []
    for concept in concepts:
        cfg       = CONCEPT_CONFIGS[concept]
        scale_dir = root / cfg["scale_dir"] / "graph_files"
        orig_dir  = root / cfg["orig_dir"]

        if not scale_dir.exists():
            print(f"  [skip] scale dir missing: {scale_dir}")
            continue
        ls_path = orig_dir / "layer_summary.json"
        if not ls_path.exists():
            print(f"  [skip] layer_summary.json missing: {ls_path}")
            continue

        ls = json.loads(ls_path.read_text())
        val_accs_raw = ls.get("probe_val_accs", {})
        if isinstance(val_accs_raw, dict):
            val_acc_by_layer = {int(k): float(v) for k, v in val_accs_raw.items()}
        else:
            layers = ls.get("layers", list(range(len(val_accs_raw))))
            val_acc_by_layer = {int(L): float(v) for L, v in zip(layers, val_accs_raw)}

        n_added = 0
        for L in LAYERS:
            if L not in val_acc_by_layer:
                continue

            per_prompt_feats = []
            for pidx in range(N_PROMPTS):
                fp = scale_dir / f"{concept}_L{L}_p{pidx}.json"
                if not fp.exists():
                    continue
                try:
                    g = json.loads(fp.read_text())
                except Exception as e:
                    print(f"  [warn] {fp.name}: {e}")
                    continue
                per_prompt_feats.append(extract_features(g))

            if not per_prompt_feats:
                continue

            # Average each feature across prompts. safe_mean drops NaNs.
            avg_feats = {f: safe_mean([pf[f] for pf in per_prompt_feats])
                         for f in ALL_FEATURES}

            rows.append({
                "concept":   concept,
                "layer":     L,
                "n_prompts": len(per_prompt_feats),
                "val_acc":   val_acc_by_layer[L],
                **avg_feats,
            })
            n_added += 1
            print(f"  [{concept}] L{L:>2}  n_prompts={len(per_prompt_feats):>3}  "
                  f"val_acc={val_acc_by_layer[L]:.4f}", end="\r")
        print(f"  [{concept:<13}] loaded {n_added} (concept, layer) rows from "
              f"{N_PROMPTS}-prompt scale graphs")
    return rows


# ---------------------------------------------------------------------------
# Models and metrics (identical to probe_predictability.py)
# ---------------------------------------------------------------------------

def to_xy(rows, features, target_key="val_acc"):
    X = np.array([[r[f] if r[f] == r[f] else 0.0 for f in features]
                  for r in rows], dtype=float)
    y = np.array([r[target_key] for r in rows], dtype=float)
    return X, y

def r2_score(y_true, y_pred):
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

def spearman_corr(y_true, y_pred):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho, _ = spearmanr(y_true, y_pred)
    return float(rho) if rho == rho else 0.0

def mae_score(y_true, y_pred):
    return float(np.abs(y_true - y_pred).mean())


def fit_predict(model_name, X_tr, y_tr, X_te, y_te,
                layer_idx_tr=None, layer_idx_te=None):
    if model_name == "layer_baseline":
        layer_means = {}
        for L, y in zip(layer_idx_tr, y_tr):
            layer_means.setdefault(L, []).append(float(y))
        layer_means = {L: sum(v) / len(v) for L, v in layer_means.items()}
        global_mean = float(np.mean(y_tr))
        preds_te = np.array([layer_means.get(L, global_mean) for L in layer_idx_te])
        preds_tr = np.array([layer_means.get(L, global_mean) for L in layer_idx_tr])
        return preds_te, preds_tr, None

    if model_name == "ridge":
        scaler = StandardScaler().fit(X_tr)
        X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
        m = Ridge(alpha=10.0)
        m.fit(X_tr_s, y_tr)
        return m.predict(X_te_s), m.predict(X_tr_s), m

    if model_name == "gb":
        m = GradientBoostingRegressor(n_estimators=200, max_depth=3,
                                      learning_rate=0.05, random_state=0,
                                      subsample=0.8)
        m.fit(X_tr, y_tr)
        return m.predict(X_te), m.predict(X_tr), m

    raise ValueError(model_name)


def evaluate_split(rows_tr, rows_te, features, split_name, target_key="val_acc"):
    X_tr, y_tr = to_xy(rows_tr, features, target_key)
    X_te, y_te = to_xy(rows_te, features, target_key)
    L_tr = [r["layer"] for r in rows_tr]
    L_te = [r["layer"] for r in rows_te]

    out = {"split": split_name, "n_train": len(rows_tr), "n_test": len(rows_te)}
    for model in ["layer_baseline", "ridge", "gb"]:
        preds_te, preds_tr, m = fit_predict(model, X_tr, y_tr, X_te, y_te, L_tr, L_te)
        out[model] = {
            "r2_test":   r2_score(y_te, preds_te),
            "r2_train":  r2_score(y_tr, preds_tr),
            "spearman":  spearman_corr(y_te, preds_te),
            "mae":       mae_score(y_te, preds_te),
        }
        if model == "gb" and m is not None:
            out[model]["feature_importance"] = dict(
                zip(features, m.feature_importances_.tolist()))
    return out


# ---------------------------------------------------------------------------
# Splits (identical to probe_predictability.py)
# ---------------------------------------------------------------------------

def group_kfold_splits(rows, k=5, seed=0):
    rng = random.Random(seed)
    groups = sorted({(r["concept"], r["layer"]) for r in rows})
    rng.shuffle(groups)
    folds: list[list] = [[] for _ in range(k)]
    for i, g in enumerate(groups):
        folds[i % k].append(g)
    splits = []
    for fold_idx in range(k):
        test_groups = set(folds[fold_idx])
        tr = [r for r in rows if (r["concept"], r["layer"]) not in test_groups]
        te = [r for r in rows if (r["concept"], r["layer"]) in test_groups]
        splits.append((tr, te))
    return splits


def split_by_concept(rows, hold_out: str):
    return ([r for r in rows if r["concept"] != hold_out],
            [r for r in rows if r["concept"] == hold_out])


def split_by_layer_range(rows, layers_test: set):
    return ([r for r in rows if r["layer"] not in layers_test],
            [r for r in rows if r["layer"] in layers_test])


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def cv_evaluate(rows, features, k=5, seed=0, target_key="val_acc"):
    splits = group_kfold_splits(rows, k=k, seed=seed)
    fold_results = []
    for i, (tr, te) in enumerate(splits):
        fold_results.append(evaluate_split(tr, te, features, f"fold_{i}", target_key))

    agg: dict = {}
    for model in ["layer_baseline", "ridge", "gb"]:
        agg[model] = {}
        for metric in ["r2_test", "spearman", "mae"]:
            vals = [f[model][metric] for f in fold_results
                    if not math.isnan(f[model][metric])]
            agg[model][metric + "_mean"] = sum(vals) / len(vals) if vals else float("nan")
            agg[model][metric + "_std"]  = safe_std(vals)
    return {"folds": fold_results, "aggregate": agg, "k": k}


# ---------------------------------------------------------------------------
# Permutation test (identical to probe_predictability.py)
# ---------------------------------------------------------------------------

def permutation_test(rows, features, n_perm=200, seed=0, k=5, target_key="val_acc"):
    rng = random.Random(seed)

    obs = cv_evaluate(rows, features, k=k, seed=seed, target_key=target_key)
    obs_r2  = obs["aggregate"]["gb"]["r2_test_mean"]
    obs_rho = obs["aggregate"]["gb"]["spearman_mean"]

    group_list = sorted({(r["concept"], r["layer"]) for r in rows})
    group_vals = {}
    for g in group_list:
        group_vals[g] = next(
            r[target_key] for r in rows
            if r["concept"] == g[0] and r["layer"] == g[1])

    null_r2, null_rho = [], []
    for _ in range(n_perm):
        shuffled = list(group_vals.values())
        rng.shuffle(shuffled)
        perm_map = dict(zip(group_list, shuffled))
        perm_rows = [{**r, target_key: perm_map[(r["concept"], r["layer"])]}
                     for r in rows]
        res = cv_evaluate(perm_rows, features, k=k, seed=0, target_key=target_key)
        null_r2.append(res["aggregate"]["gb"]["r2_test_mean"])
        null_rho.append(res["aggregate"]["gb"]["spearman_mean"])

    p_r2  = sum(1 for v in null_r2  if v >= obs_r2)  / n_perm
    p_rho = sum(1 for v in null_rho if v >= obs_rho) / n_perm
    return {
        "observed_r2":  obs_r2,
        "observed_rho": obs_rho,
        "null_r2_mean":  sum(null_r2)  / n_perm,
        "null_r2_std":   safe_std(null_r2),
        "null_rho_mean": sum(null_rho) / n_perm,
        "null_rho_std":  safe_std(null_rho),
        "p_r2":   p_r2,
        "p_rho":  p_rho,
        "n_perm": n_perm,
    }


# ---------------------------------------------------------------------------
# Bootstrap CI (identical to probe_predictability.py)
# ---------------------------------------------------------------------------

def bootstrap_ci(rows, features, n_boot=500, seed=0, alpha=0.05, target_key="val_acc"):
    rng = random.Random(seed)
    groups = sorted({(r["concept"], r["layer"]) for r in rows})
    n = len(groups)

    boot_r2, boot_rho = [], []
    for _ in range(n_boot):
        sampled = set(rng.choices(groups, k=n))
        oob = set(groups) - sampled
        if len(oob) < 3:
            continue
        tr = [r for r in rows if (r["concept"], r["layer"]) in sampled]
        te = [r for r in rows if (r["concept"], r["layer"]) in oob]
        if len(te) < 5:
            continue
        res = evaluate_split(tr, te, features, "boot", target_key)
        if not math.isnan(res["gb"]["r2_test"]):
            boot_r2.append(res["gb"]["r2_test"])
        if not math.isnan(res["gb"]["spearman"]):
            boot_rho.append(res["gb"]["spearman"])

    boot_r2.sort()
    boot_rho.sort()
    if not boot_r2 or not boot_rho:
        return {"n_boot": 0}
    lo_r2  = int(alpha / 2 * len(boot_r2))
    hi_r2  = int((1 - alpha / 2) * len(boot_r2))
    lo_rho = int(alpha / 2 * len(boot_rho))
    hi_rho = int((1 - alpha / 2) * len(boot_rho))
    return {
        "r2_mean":   sum(boot_r2)  / len(boot_r2),
        "r2_ci_lo":  boot_r2[lo_r2],
        "r2_ci_hi":  boot_r2[hi_r2],
        "rho_mean":  sum(boot_rho) / len(boot_rho),
        "rho_ci_lo": boot_rho[lo_rho],
        "rho_ci_hi": boot_rho[hi_rho],
        "n_boot":    len(boot_r2),
    }


# ---------------------------------------------------------------------------
# Mechanistic analysis (identical to probe_predictability.py)
# ---------------------------------------------------------------------------

def feature_distribution_analysis(rows, features):
    out = {}
    for concept in sorted(set(r["concept"] for r in rows)):
        crows = [r for r in rows if r["concept"] == concept]
        vals = sorted({r["val_acc"] for r in crows})
        if len(vals) < 4:
            continue
        q25 = vals[len(vals) // 4]
        q75 = vals[3 * len(vals) // 4]
        lo = [r for r in crows if r["val_acc"] <= q25]
        hi = [r for r in crows if r["val_acc"] >= q75]
        if not lo or not hi:
            continue
        concept_out = {"q25_val_acc": q25, "q75_val_acc": q75,
                       "n_lo": len(lo), "n_hi": len(hi), "features": {}}
        for f in features:
            xs_lo = np.array([r[f] for r in lo if r[f] == r[f]])
            xs_hi = np.array([r[f] for r in hi if r[f] == r[f]])
            if len(xs_lo) < 2 or len(xs_hi) < 2:
                continue
            pooled_std = math.sqrt(0.5 * (xs_lo.var() + xs_hi.var())) or 1e-9
            cohens_d = float((xs_hi.mean() - xs_lo.mean()) / pooled_std)
            concept_out["features"][f] = {
                "mean_lo":  float(xs_lo.mean()),
                "mean_hi":  float(xs_hi.mean()),
                "cohens_d": cohens_d,
            }
        out[concept] = concept_out
    return out


# ---------------------------------------------------------------------------
# Within-concept de-meaning (layer-confound stress test)
# ---------------------------------------------------------------------------

def add_demeaned_target(rows):
    """Add `val_acc_demeaned` = val_acc - mean(val_acc within this concept).

    This removes concept-level differences in probe accuracy so the regressor
    cannot use "this concept just has higher accuracy" as a shortcut. The
    within-concept layer trend is preserved; what gets removed is the offset.
    """
    by_concept = defaultdict(list)
    for r in rows:
        by_concept[r["concept"]].append(r["val_acc"])
    concept_means = {c: sum(v) / len(v) for c, v in by_concept.items()}

    for r in rows:
        r["val_acc_demeaned"] = r["val_acc"] - concept_means[r["concept"]]
    return concept_means


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root_dir",  default=".")
    parser.add_argument("--concepts",  nargs="+", default=list(CONCEPT_CONFIGS.keys()),
                        choices=list(CONCEPT_CONFIGS.keys()))
    parser.add_argument("--out_dir",   default="experiments/predictability_results")
    parser.add_argument("--cv_k",      type=int, default=5)
    parser.add_argument("--n_perm",    type=int, default=200)
    parser.add_argument("--n_boot",    type=int, default=500)
    parser.add_argument("--seed",      type=int, default=0)
    args = parser.parse_args()

    root    = Path(args.root_dir).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[predictability-scale] Loading dataset from {root}")
    rows = load_dataset_scale(root, args.concepts)
    print(f"[predictability-scale] Total (concept, layer) rows: {len(rows)}")

    if not rows:
        print("[predictability-scale] No data — aborting.")
        return

    coverage = defaultdict(lambda: defaultdict(int))
    for r in rows:
        coverage[r["concept"]][r["layer"]] = r["n_prompts"]
    for c in args.concepts:
        ls = sorted(coverage[c].keys())
        if not ls: continue
        n_total = sum(coverage[c].values())
        print(f"  {c:<14}: {len(ls)} layers, {n_total} graphs total "
              f"(L{min(ls)}-L{max(ls)})")

    # Within-concept de-meaning for the stress-test pass
    concept_means = add_demeaned_target(rows)
    print("\n[demean] Within-concept mean val_acc:")
    for c, m in concept_means.items():
        print(f"  {c:<14}  mean val_acc = {m:.4f}")

    # Save raw averaged-feature CSV
    csv_path = out_dir / "probe_predictability_scale_features.csv"
    keys = ["concept", "layer", "n_prompts", "val_acc", "val_acc_demeaned"] + ALL_FEATURES
    with csv_path.open("w") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"[predictability-scale] Wrote {csv_path}")

    # =========================================================================
    # Run the full pipeline twice: once with raw val_acc, once with demeaned
    # =========================================================================
    all_out = {"n_samples": len(rows),
               "features":  ALL_FEATURES,
               "coverage":  {c: dict(coverage[c]) for c in args.concepts},
               "concept_means_for_demean": concept_means}

    for target_key, target_label in [("val_acc", "RAW"), ("val_acc_demeaned", "DEMEANED")]:
        print(f"\n{'='*70}")
        print(f"  TARGET: {target_label}  (key={target_key})")
        print(f"{'='*70}")

        # 5-fold group-aware CV
        print(f"\n[{target_label} cv] {args.cv_k}-fold group-aware cross-validation")
        cv_res = cv_evaluate(rows, ALL_FEATURES, k=args.cv_k,
                             seed=args.seed, target_key=target_key)
        agg = cv_res["aggregate"]
        for model in ["layer_baseline", "ridge", "gb"]:
            a = agg[model]
            print(f"  {model:<16}  "
                  f"rho = {a['spearman_mean']:+.3f} +/- {a['spearman_std']:.3f}  "
                  f"R2 = {a['r2_test_mean']:+.3f} +/- {a['r2_test_std']:.3f}  "
                  f"MAE = {a['mae_mean']:.4f} +/- {a['mae_std']:.4f}")

        # Permutation test
        print(f"\n[{target_label} perm] Permutation test (n={args.n_perm}, GB model)")
        perm_res = permutation_test(rows, ALL_FEATURES, n_perm=args.n_perm,
                                    seed=args.seed, k=args.cv_k,
                                    target_key=target_key)
        print(f"  Observed:  rho = {perm_res['observed_rho']:+.3f}  R2 = {perm_res['observed_r2']:+.3f}")
        print(f"  Null mean: rho = {perm_res['null_rho_mean']:+.3f} +/- {perm_res['null_rho_std']:.3f}  "
              f"R2 = {perm_res['null_r2_mean']:+.3f} +/- {perm_res['null_r2_std']:.3f}")
        print(f"  p(rho) = {perm_res['p_rho']:.4f}   p(R2) = {perm_res['p_r2']:.4f}")

        # Bootstrap CI
        print(f"\n[{target_label} boot] Out-of-bag bootstrap CI (n={args.n_boot})")
        boot_res = bootstrap_ci(rows, ALL_FEATURES, n_boot=args.n_boot,
                                seed=args.seed, alpha=0.05, target_key=target_key)
        if boot_res.get("n_boot", 0) > 0:
            print(f"  rho = {boot_res['rho_mean']:+.3f}  "
                  f"95% CI [{boot_res['rho_ci_lo']:+.3f}, {boot_res['rho_ci_hi']:+.3f}]")
            print(f"  R2  = {boot_res['r2_mean']:+.3f}  "
                  f"95% CI [{boot_res['r2_ci_lo']:+.3f}, {boot_res['r2_ci_hi']:+.3f}]")

        # Hold-out concept
        print(f"\n[{target_label} split-concept] Hold-out concept")
        res_concept = {}
        for c in args.concepts:
            tr, te = split_by_concept(rows, c)
            if not te:
                continue
            res = evaluate_split(tr, te, ALL_FEATURES, f"holdout_{c}", target_key)
            res_concept[c] = res
            gb, bl = res["gb"], res["layer_baseline"]
            print(f"  test={c:<14}  GB: rho={gb['spearman']:+.3f}  R2={gb['r2_test']:+.3f}  "
                  f"| baseline: rho={bl['spearman']:+.3f}  R2={bl['r2_test']:+.3f}")

        # Hold-out layer range
        print(f"\n[{target_label} split-layer] Hold-out layer range")
        early_layers = set(range(0, 13))
        late_layers  = set(range(13, 26))
        tr, te = split_by_layer_range(rows, late_layers)
        res_layer_late = evaluate_split(tr, te, ALL_FEATURES,
                                        "holdout_late_L13_25", target_key)
        tr, te = split_by_layer_range(rows, early_layers)
        res_layer_early = evaluate_split(tr, te, ALL_FEATURES,
                                         "holdout_early_L0_12", target_key)
        for label, res in [("late (L13-25)", res_layer_late),
                           ("early (L0-12)", res_layer_early)]:
            gb, bl = res["gb"], res["layer_baseline"]
            print(f"  test={label}  GB: rho={gb['spearman']:+.3f}  R2={gb['r2_test']:+.3f}  "
                  f"| baseline: rho={bl['spearman']:+.3f}  R2={bl['r2_test']:+.3f}")

        # Feature family ablation
        print(f"\n[{target_label} ablation] Leave-one-family-out")
        ablation = {}
        for hold in ["global", "node", "topo"]:
            keep = [f for fam, fs in FEATURE_FAMILIES.items() if fam != hold for f in fs]
            ab_cv = cv_evaluate(rows, keep, k=args.cv_k,
                                seed=args.seed, target_key=target_key)
            ablation[f"without_{hold}"] = ab_cv
            a = ab_cv["aggregate"]["gb"]
            print(f"  w/o {hold:<6} (n={len(keep):>2} feats)  "
                  f"rho = {a['spearman_mean']:+.3f} +/- {a['spearman_std']:.3f}  "
                  f"R2 = {a['r2_test_mean']:+.3f} +/- {a['r2_test_std']:.3f}")

        all_out[target_key] = {
            "cv":                     cv_res,
            "permutation_test":       perm_res,
            "bootstrap_ci":           boot_res,
            "split_holdout_concept":  res_concept,
            "split_holdout_late":     res_layer_late,
            "split_holdout_early":    res_layer_early,
            "feature_family_ablation": ablation,
        }

    # Mechanistic feature distribution (on raw val_acc only — quartile split)
    print("\n[mech] Top features by |Cohen's d| (hi val_acc vs lo val_acc layers)")
    feat_dist = feature_distribution_analysis(rows, ALL_FEATURES)
    for c, cdat in feat_dist.items():
        ranked = sorted(cdat["features"].items(),
                        key=lambda kv: abs(kv[1]["cohens_d"]), reverse=True)[:5]
        print(f"  {c:<14}")
        for fname, fdat in ranked:
            print(f"    {fname:<22} d={fdat['cohens_d']:+.3f}  "
                  f"lo={fdat['mean_lo']:.3f}  hi={fdat['mean_hi']:.3f}")
    all_out["mechanistic_feature_distributions"] = feat_dist

    out_path = out_dir / "probe_predictability_scale.json"
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"\n[predictability-scale] Full results -> {out_path}")


if __name__ == "__main__":
    main()
