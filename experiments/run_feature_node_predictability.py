"""
Feature-Node Predictability Experiment
=======================================
Question: Do the *identities* of CLT feature nodes in a probe attribution graph
predict the probe's validation accuracy at that layer?

Design
------
  X : sparse matrix (n_samples x n_clt_features)
      Two variants:
        binary    — 1 if feature appears in graph, 0 otherwise
        weighted  — sum of |influence| of that feature across context positions
  Y : probe validation accuracy at (concept, layer)

Samples: one per (concept, layer, prompt_idx) for every multi-prompt graph file.
         ~380 samples across 4 concepts and 9–10 sampled layers.

Dimensionality reduction:
  TruncatedSVD  : n_components ∈ {50, 100, 200, 300}

Models: Ridge (L2), HistGradientBoosting

Validation: 5-fold group-aware CV (group = concept×layer) + Spearman ρ.
Also reports: hold-out-concept × 4, hold-out layer range (early→late, late→early).

Output: experiments/predictability_results/feature_node_predictability.json
"""

import json
import re
import warnings
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent

CONCEPTS = {
    "toxicity":     ("vis_graph_tox",       "toxic"),
    "sentiment":    ("vis_graph_sentiment",  "positive"),
    "reasoning":    ("vis_graph_mem",        "reasoning"),
    "truthfulness": ("vis_graph_truth",      "true"),
}

# ─────────────────────────────────────────────────────────────────────────────
# Data collection
# ─────────────────────────────────────────────────────────────────────────────

def find_multi_prompt_files(vis_dir: Path, label: str):
    pattern = re.compile(r".*_probe_L(\d+)_" + re.escape(label) + r"_p(\d+)\.json$")
    result = {}
    for f in vis_dir.glob("graph_files/*_probe_L*_p*.json"):
        m = pattern.match(f.name)
        if m:
            result[(int(m.group(1)), int(m.group(2)))] = f
    return result


def extract_features(graph_path: Path):
    """Return (binary_dict, weighted_dict) keyed by global CLT feature id."""
    d = json.loads(graph_path.read_text())
    binary = {}
    weighted = defaultdict(float)
    for node in d.get("nodes", []):
        if node.get("feature_type") != "cross layer transcoder":
            continue
        gfid = node["feature"]
        binary[gfid] = 1
        weighted[gfid] += abs(node.get("influence", 0.0))
    return binary, dict(weighted)


def collect_samples():
    samples = []
    all_fids = set()
    for concept, (vis_dirname, label) in CONCEPTS.items():
        vis_dir = BASE / vis_dirname
        accs = {int(k): v for k, v in
                json.loads((vis_dir / "layer_summary.json").read_text())["probe_val_accs"].items()}
        files = find_multi_prompt_files(vis_dir, label)
        for (layer, pidx), fpath in sorted(files.items()):
            binary, weighted = extract_features(fpath)
            all_fids |= binary.keys()
            samples.append({
                "concept":  concept,
                "layer":    layer,
                "group":    f"{concept}_L{layer}",
                "val_acc":  accs[layer],
                "binary":   binary,
                "weighted": weighted,
            })
        print(f"  {concept:12s}: {len(files)} files, layers {sorted(set(l for l, _ in files))}")
    return samples, all_fids


# ─────────────────────────────────────────────────────────────────────────────
# Sparse matrix construction
# ─────────────────────────────────────────────────────────────────────────────

def build_sparse(samples, fid2col, mode):
    rows, cols, vals = [], [], []
    for row_idx, s in enumerate(samples):
        for fid, v in s[mode].items():
            rows.append(row_idx)
            cols.append(fid2col[fid])
            vals.append(float(v))
    n_vocab = len(fid2col)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(samples), n_vocab), dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Model / pipeline helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_model(name):
    if name == "ridge":
        return Ridge(alpha=10.0)
    return HistGradientBoostingRegressor(max_iter=200, max_depth=3,
                                         learning_rate=0.05, random_state=42)


def fit_predict(X_tr_sparse, X_te_sparse, Y_tr, reducer_name, n_comp, model_name):
    r = TruncatedSVD(n_components=n_comp, random_state=42)
    Xtr_r = r.fit_transform(X_tr_sparse)
    Xte_r = r.transform(X_te_sparse)
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(Xtr_r)
    Xte_s = sc.transform(Xte_r)
    m = make_model(model_name)
    m.fit(Xtr_s, Y_tr)
    return m.predict(Xte_s)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation protocols
# ─────────────────────────────────────────────────────────────────────────────

def run_cv(X_sparse, Y, groups, reducer_name, n_comp, model_name):
    rhos = []
    for train_idx, test_idx in GroupKFold(n_splits=5).split(X_sparse, Y, groups):
        pred = fit_predict(X_sparse[train_idx], X_sparse[test_idx],
                           Y[train_idx], reducer_name, n_comp, model_name)
        rhos.append(float(spearmanr(Y[test_idx], pred)[0]))
    return float(np.mean(rhos)), float(np.std(rhos)), rhos


def run_holdout(X_sparse, Y, train_mask, test_mask, reducer_name, n_comp, model_name):
    if train_mask.sum() < 5 or test_mask.sum() < 5:
        return float("nan")
    pred = fit_predict(X_sparse[train_mask], X_sparse[test_mask],
                       Y[train_mask], reducer_name, n_comp, model_name)
    return float(spearmanr(Y[test_mask], pred)[0])


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Collecting samples ===")
    samples, all_fids = collect_samples()
    vocab   = sorted(all_fids)
    fid2col = {fid: col for col, fid in enumerate(vocab)}
    n_samples, n_vocab = len(samples), len(vocab)
    print(f"\nTotal samples: {n_samples}")
    print(f"Vocabulary: {n_vocab:,} unique CLT features")

    X_bin = build_sparse(samples, fid2col, "binary")
    X_wgt = build_sparse(samples, fid2col, "weighted")
    Y           = np.array([s["val_acc"] for s in samples], dtype=np.float64)
    groups      = np.array([s["group"]   for s in samples])
    concepts_arr = np.array([s["concept"] for s in samples])
    layers_arr   = np.array([s["layer"]   for s in samples], dtype=int)

    print(f"X_bin  shape: {X_bin.shape},  nnz: {X_bin.nnz:,}")
    print(f"X_wgt  shape: {X_wgt.shape},  nnz: {X_wgt.nnz:,}")

    REDUCERS = [("svd", k) for k in (50, 100, 200, 300)]
    MODELS   = ["ridge", "gb"]
    INPUTS   = [("binary", X_bin), ("weighted", X_wgt)]

    results = []
    total_runs = len(REDUCERS) * len(MODELS) * len(INPUTS)

    for run_i, (input_name, X_sparse, (rname, ncomp), mname) in enumerate(
            ((inp, X, red, mod) for inp, X in INPUTS for red, mod in product(REDUCERS, MODELS)), 1):
            label = f"{input_name}|{rname}{ncomp}|{mname}"
            print(f"[{run_i:3d}/{total_runs}] {label} ...", end=" ", flush=True)
            try:
                rho_mean, rho_std, rho_folds = run_cv(X_sparse, Y, groups, rname, ncomp, mname)

                holdout_concept = {
                    c: run_holdout(X_sparse, Y,
                                   concepts_arr != c, concepts_arr == c,
                                   rname, ncomp, mname)
                    for c in CONCEPTS
                }
                early_to_late = run_holdout(X_sparse, Y,
                                            layers_arr <= 12, layers_arr > 12,
                                            rname, ncomp, mname)
                late_to_early = run_holdout(X_sparse, Y,
                                            layers_arr > 12, layers_arr <= 12,
                                            rname, ncomp, mname)

                results.append({
                    "label":             label,
                    "input":             input_name,
                    "reducer":           rname,
                    "n_components":      ncomp,
                    "model":             mname,
                    "rho_mean":          rho_mean,
                    "rho_std":           rho_std,
                    "rho_folds":         [float(r) for r in rho_folds],
                    "holdout_concept":   holdout_concept,
                    "holdout_early_late": early_to_late,
                    "holdout_late_early": late_to_early,
                })
                print(f"ρ={rho_mean:+.3f} ± {rho_std:.3f}")
            except Exception as e:
                print(f"ERROR: {e}")
                results.append({"label": label, "error": str(e)})

    out_path = BASE / "experiments/predictability_results/feature_node_predictability.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "n_samples":   n_samples,
        "n_features":  n_vocab,
        "concepts":    list(CONCEPTS.keys()),
        "layers_used": sorted(set(int(l) for l in layers_arr)),
        "results":     results,
    }, indent=2))
    print(f"\nSaved → {out_path}")

    valid = sorted([r for r in results if "rho_mean" in r], key=lambda r: r["rho_mean"], reverse=True)
    print("\n=== Top-10 configurations by 5-fold CV ρ ===")
    print(f"{'Label':<45}  {'ρ mean':>7}  {'ρ std':>6}")
    print("-" * 62)
    for r in valid[:10]:
        print(f"{r['label']:<45}  {r['rho_mean']:+7.3f}  {r['rho_std']:6.3f}")
