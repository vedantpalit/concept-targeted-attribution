"""
Probe Accuracy Predictability — Within-Layer Analysis (v2)
==========================================================
Consumes experiments/predictability_scale_data/<concept>_L{L}.json and produces:

  experiments/predictability_results/
    accuracy_scale_within_layer.json
    accuracy_scale_prompt_trajectories.json
    accuracy_scale_rise_features.json

Changes vs v1
-------------
Phase 1: regression target is probe score margin (score − threshold) rather
         than binary correctness.  Ridge (primary) + HistGBM (secondary).
         Metrics: 5-fold CV R² and Spearman r.
Phase 3: comparison group is the bottom tercile by overall accuracy rather
         than "always-wrong" (which had only 1-5 prompts per concept).
         Switch-on prompts are excluded from the bottom-tercile group.
"""
from __future__ import annotations

import json
import math
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import fisher_exact, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

BASE     = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "experiments" / "predictability_scale_data"
OUT_DIR  = BASE / "experiments" / "predictability_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONCEPTS            = ["toxicity", "sentiment", "reasoning", "truthfulness"]
LAYERS              = list(range(0, 26))
TOPK                = 100
MIN_SAMPLES         = 10
BOTTOM_TERCILE_FRAC = 1 / 3


# ── Helpers ────────────────────────────────────────────────────────────────

def invert_cantor(z: int) -> tuple[int, int]:
    w = int((math.sqrt(8 * z + 1) - 1) / 2)
    t = (w * w + w) // 2
    y = z - t
    return w - y, y


def load_concept(concept: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for L in LAYERS:
        fp = DATA_DIR / f"{concept}_L{L}.json"
        if fp.exists():
            out[L] = json.loads(fp.read_text())
    return out


def build_xy(records: list, threshold: float, fid2col: dict[int, int]):
    """Sparse feature matrix X and score-margin vector y."""
    rows, cols, vals, y, pidx = [], [], [], [], []
    for r in records:
        if r.get("n_features", 0) == 0:
            continue
        ri = len(y)
        for fid_str, w in r["features"].items():
            fid = int(fid_str)
            if fid in fid2col:
                rows.append(ri); cols.append(fid2col[fid]); vals.append(float(w))
        y.append(float(r["score"]) - threshold)
        pidx.append(int(r["prompt_idx"]))
    X = sparse.csr_matrix(
        (vals, (rows, cols)), shape=(len(y), len(fid2col)), dtype=np.float32
    )
    return X, np.array(y, dtype=np.float32), pidx


def _r2(y_true, y_pred) -> float:
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-10 else 0.0


def _sp(y_true, y_pred) -> float:
    try:
        return float(spearmanr(y_true, y_pred)[0])
    except Exception:
        return float("nan")


# ── Phase 1: within-layer regressors ───────────────────────────────────────

def fit_within_layer(layer_data: dict, fid2col: dict[int, int]) -> dict:
    records   = layer_data["records"]
    threshold = float(layer_data["threshold"])
    X, y, _  = build_xy(records, threshold, fid2col)

    if len(y) < MIN_SAMPLES:
        return {"n_used": int(len(y)), "skipped": True}

    ridge_r2, ridge_sp = [], []
    gbm_r2,   gbm_sp   = [], []
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for tr, te in kf.split(X):
        X_tr, X_te = X[tr], X[te]
        y_tr, y_te = y[tr], y[te]

        m = Ridge(alpha=1.0)
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)
        ridge_r2.append(_r2(y_te, pred))
        ridge_sp.append(_sp(y_te, pred))

        g = HistGradientBoostingRegressor(
            max_iter=100, max_leaf_nodes=15, min_samples_leaf=5, random_state=42
        )
        g.fit(X_tr.toarray(), y_tr)
        gpred = g.predict(X_te.toarray())
        gbm_r2.append(_r2(y_te, gpred))
        gbm_sp.append(_sp(y_te, gpred))

    # Refit Ridge on all data for coefficient ranking
    full = RidgeCV(alphas=np.logspace(-2, 3, 20))
    full.fit(X, y)
    coefs = full.coef_
    col2fid = {c: f for f, c in fid2col.items()}
    top_idx = np.argsort(np.abs(coefs))[::-1][:TOPK]
    top_features = []
    for i in top_idx:
        i = int(i)
        c = float(coefs[i])
        if abs(c) < 1e-8:
            break
        enc_layer, local_idx = invert_cantor(col2fid[i])
        top_features.append({
            "fid": col2fid[i], "coef": c, "abs_coef": abs(c),
            "enc_layer": enc_layer, "local_idx": local_idx,
        })

    return {
        "n_used":        int(len(y)),
        "y_std":         float(np.std(y)),
        "ridge_r2_mean": float(np.mean(ridge_r2)),
        "ridge_r2_std":  float(np.std(ridge_r2)),
        "ridge_sp_mean": float(np.mean(ridge_sp)),
        "ridge_sp_std":  float(np.std(ridge_sp)),
        "gbm_r2_mean":   float(np.mean(gbm_r2)),
        "gbm_r2_std":    float(np.std(gbm_r2)),
        "gbm_sp_mean":   float(np.mean(gbm_sp)),
        "gbm_sp_std":    float(np.std(gbm_sp)),
        "top_features":  top_features,
        "skipped":       False,
    }


# ── Phase 2: per-prompt accuracy trajectories ──────────────────────────────

def categorize(correct_by_layer: dict[int, int]) -> dict:
    layers = sorted(correct_by_layer.keys())
    if not layers:
        return {"category": "missing"}
    correct = [correct_by_layer[L] for L in layers]
    n = len(layers)
    overall = sum(correct) / n

    if overall >= 0.85:
        return {"category": "always-correct", "overall_acc": overall, "n_layers": n}
    if overall <= 0.15:
        return {"category": "always-wrong",   "overall_acc": overall, "n_layers": n}

    best = None
    for i in range(2, n - 2):
        pre  = sum(correct[:i]) / i
        post = sum(correct[i:]) / (n - i)
        if pre <= 0.3 and post >= 0.7:
            best = {"i": i, "pre": pre, "post": post}
            break
    if best is not None:
        return {
            "category":     "switch-on",
            "switch_layer": int(layers[best["i"]]),
            "pre_acc":      best["pre"],
            "post_acc":     best["post"],
            "overall_acc":  overall,
            "n_layers":     n,
        }
    return {"category": "mixed", "overall_acc": overall, "n_layers": n}


def build_bottom_tercile(traj: dict[int, dict]) -> set[int]:
    """Bottom BOTTOM_TERCILE_FRAC of prompts by overall_acc, excluding switch-on."""
    non_switch = [
        (p, info["overall_acc"])
        for p, info in traj.items()
        if info.get("category") != "switch-on" and "overall_acc" in info
    ]
    if not non_switch:
        return set()
    non_switch.sort(key=lambda x: x[1])
    k = max(1, int(len(non_switch) * BOTTOM_TERCILE_FRAC))
    return {p for p, _ in non_switch[:k]}


# ── Phase 3: rise-driving feature hypothesis test ──────────────────────────

def test_rise_feature(
    concept: str,
    fid: int,
    rise_L: int,
    by_layer_data: dict[int, dict],
    traj: dict[int, dict],
    bottom_tercile: set[int],
) -> dict | None:
    fid_str = str(fid)
    active_layers: dict[int, set[int]] = defaultdict(set)
    for L, layer_data in by_layer_data.items():
        for r in layer_data["records"]:
            if fid_str in r.get("features", {}):
                active_layers[int(r["prompt_idx"])].add(int(L))

    switch_on = [int(p) for p, info in traj.items() if info.get("category") == "switch-on"]
    low_perf  = sorted(bottom_tercile)
    if not switch_on or not low_perf:
        return None

    sw_active   = sum(1 for p in switch_on if any(L >= rise_L for L in active_layers.get(p, set())))
    sw_inactive = len(switch_on) - sw_active
    lp_active   = sum(1 for p in low_perf  if any(L >= rise_L for L in active_layers.get(p, set())))
    lp_inactive = len(low_perf) - lp_active

    try:
        odds, pval = fisher_exact(
            [[sw_active, sw_inactive], [lp_active, lp_inactive]],
            alternative="greater",
        )
    except Exception:
        odds, pval = None, None

    enc_layer, local_idx = invert_cantor(fid)
    return {
        "concept":     concept,
        "fid":         fid,
        "enc_layer":   enc_layer,
        "local_idx":   local_idx,
        "rise_layer":  rise_L,
        "n_switch_on": len(switch_on),
        "n_low_perf":  len(low_perf),
        "sw_active":   sw_active,
        "sw_rate":     sw_active / max(1, len(switch_on)),
        "lp_active":   lp_active,
        "lp_rate":     lp_active / max(1, len(low_perf)),
        "odds_ratio":  float(odds) if odds is not None else None,
        "fisher_p":    float(pval) if pval is not None else None,
    }


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    print("Loading data...")
    all_data = {c: load_concept(c) for c in CONCEPTS}
    for c, by_L in all_data.items():
        print(f"  {c:13s}  {len(by_L)} layer files")

    # ─ Phase 1 ────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Phase 1: Within-layer regression (features → score margin)")
    print("=" * 70)

    within_layer_results: dict[str, dict[int, dict]] = {}
    for concept in CONCEPTS:
        by_L = all_data[concept]
        if not by_L:
            continue
        all_fids: set[int] = set()
        for L, ld in by_L.items():
            for r in ld["records"]:
                all_fids.update(int(f) for f in r.get("features", {}).keys())
        fid2col = {fid: c for c, fid in enumerate(sorted(all_fids))}
        print(f"\n[{concept}]  vocab={len(fid2col):,}")

        within_layer_results[concept] = {}
        for L in sorted(by_L.keys()):
            res = fit_within_layer(by_L[L], fid2col)
            within_layer_results[concept][L] = res
            if res.get("skipped"):
                print(f"  L{L:>2}  SKIP (n={res['n_used']})")
            else:
                top1 = res["top_features"][0] if res["top_features"] else None
                top1_str = f"fid={top1['fid']} coef={top1['coef']:+.3f}" if top1 else "—"
                print(f"  L{L:>2}  Ridge R²={res['ridge_r2_mean']:+.3f}±{res['ridge_r2_std']:.3f} "
                      f"sp={res['ridge_sp_mean']:+.3f}  "
                      f"GBM R²={res['gbm_r2_mean']:+.3f}±{res['gbm_r2_std']:.3f}  "
                      f"top1: {top1_str}")

    out_a = OUT_DIR / "accuracy_scale_within_layer.json"
    out_a.write_text(json.dumps(
        {c: {str(L): v for L, v in by_L.items()} for c, by_L in within_layer_results.items()},
        indent=2,
    ))
    print(f"\n→ saved {out_a.name}")

    # ─ Phase 2 ────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Phase 2: Per-prompt trajectories + bottom-tercile groups")
    print("=" * 70)

    prompt_trajectories: dict[str, dict[int, dict]] = {}
    bottom_terciles:     dict[str, set[int]]         = {}
    for concept in CONCEPTS:
        by_L = all_data[concept]
        by_prompt: dict[int, dict[int, int]] = defaultdict(dict)
        for L, ld in by_L.items():
            for r in ld["records"]:
                by_prompt[int(r["prompt_idx"])][int(L)] = int(r["correct"])

        traj = {pidx: categorize(corr) for pidx, corr in by_prompt.items()}
        prompt_trajectories[concept] = traj
        bottom_terciles[concept]     = build_bottom_tercile(traj)

        counts: dict[str, int] = defaultdict(int)
        for v in traj.values():
            counts[v["category"]] += 1
        bt_size = len(bottom_terciles[concept])
        print(f"[{concept}]  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items()))
              + f"  bottom-tercile={bt_size}")

    out_b = OUT_DIR / "accuracy_scale_prompt_trajectories.json"
    out_b.write_text(json.dumps(
        {c: {str(p): v for p, v in t.items()} for c, t in prompt_trajectories.items()},
        indent=2,
    ))
    print(f"→ saved {out_b.name}")

    # ─ Phase 3 ────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Phase 3: Rise-driving features (switch-on vs bottom-tercile)")
    print("=" * 70)

    rise_features_all: list[dict] = []
    for concept in CONCEPTS:
        if concept not in within_layer_results:
            continue
        prev_top: set[int] = set()
        for L in sorted(within_layer_results[concept].keys()):
            res = within_layer_results[concept][L]
            if res.get("skipped"):
                prev_top = set()
                continue
            current_top_pos = [f for f in res["top_features"] if f["coef"] > 0]
            for f in current_top_pos:
                if f["fid"] not in prev_top:
                    rec = test_rise_feature(
                        concept, f["fid"], L,
                        all_data[concept],
                        prompt_trajectories[concept],
                        bottom_terciles[concept],
                    )
                    if rec is not None:
                        rec["coef"] = f["coef"]
                        rise_features_all.append(rec)
            prev_top = {f["fid"] for f in current_top_pos}

    rise_features_all.sort(
        key=lambda r: (r["fisher_p"] if r["fisher_p"] is not None else 1.0)
    )

    out_c = OUT_DIR / "accuracy_scale_rise_features.json"
    out_c.write_text(json.dumps(rise_features_all, indent=2))

    print(f"\nTop-30 rise features (by Fisher's p, switch-on > bottom-tercile):\n")
    print(f"  {'concept':>13}  {'fid':>9}  {'enc_L':>5}  {'L*':>3}  "
          f"{'sw_act':>8}  {'lp_act':>8}  {'OR':>7}  {'p':>10}  coef")
    print("  " + "-" * 92)
    for r in rise_features_all[:30]:
        odds_str = f"{r['odds_ratio']:.2f}" if r["odds_ratio"] is not None else "—"
        p_str    = f"{r['fisher_p']:.2e}"   if r["fisher_p"]   is not None else "—"
        print(f"  {r['concept']:>13}  {r['fid']:>9}  {r['enc_layer']:>5}  {r['rise_layer']:>3}  "
              f"{r['sw_active']:>3}/{r['n_switch_on']:<4}  "
              f"{r['lp_active']:>3}/{r['n_low_perf']:<4}  "
              f"{odds_str:>7}  {p_str:>10}  {r['coef']:+.3f}")

    print(f"\n→ saved {out_c.name}")
    print(f"\nAll three artefacts in {OUT_DIR}")


if __name__ == "__main__":
    main()
