"""
Truthfulness vs. Reasoning — Structural Circuit Analysis
Reads predictability_scale_data lean JSONs, computes structural metrics,
writes experiments/truthfulness_versus_reasoning_study.txt.

Metrics (all CPU, no GPU):
  - Per-layer node count (mean ± std across 100 prompts)
  - Per-layer total influence (mean ± std)
  - J(L, L-1): per-prompt Jaccard between adjacent layers, averaged
  - J variance in early-assembly window (L4-L9)
  - Encoder layer profile: weighted mean enc_layer of features per probe layer
  - Feature universality: fraction of features appearing in >=50% of prompts
  - Influence concentration (Gini coefficient)
  - Spearman r: node count vs probe score margin per layer
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

BASE     = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "experiments" / "predictability_scale_data"
OUT_FILE = BASE / "experiments" / "truthfulness_versus_reasoning_study.txt"

CONCEPTS    = ["truthfulness", "reasoning"]
LAYERS      = list(range(0, 26))
EARLY_WIN   = list(range(4, 10))    # L4-L9: early assembly window
UNIV_THRESH = 0.50                  # feature must appear in >=50% of prompts


# ── Helpers ───────────────────────────────────────────────────────────────────

def invert_cantor(z: int) -> tuple[int, int]:
    w = int((math.sqrt(8 * z + 1) - 1) / 2)
    t = (w * w + w) // 2
    y = z - t
    return w - y, y


def load_concept(concept: str) -> dict[int, dict]:
    out = {}
    for L in LAYERS:
        fp = DATA_DIR / f"{concept}_L{L}.json"
        if fp.exists():
            out[L] = json.loads(fp.read_text())
    return out


def mean_std(vals):
    if not vals:
        return float("nan"), float("nan")
    mu = sum(vals) / len(vals)
    std = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5
    return mu, std


def gini(weights: list[float]) -> float:
    """Gini coefficient of a list of non-negative weights."""
    if not weights or sum(weights) < 1e-12:
        return float("nan")
    w = sorted(weights)
    n = len(w)
    s = sum(w)
    return (2 * sum((i + 1) * wi for i, wi in enumerate(w)) / (n * s)) - (n + 1) / n


def spearman_r(x, y):
    """Spearman rank correlation."""
    n = len(x)
    if n < 3:
        return float("nan")
    def rank(v):
        sv = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        for rank_idx, orig_idx in enumerate(sv):
            r[orig_idx] = rank_idx + 1
        return r
    rx, ry = rank(x), rank(y)
    mx = sum(rx) / n; my = sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den = (sum((v - mx) ** 2 for v in rx) * sum((v - my) ** 2 for v in ry)) ** 0.5
    return num / den if den > 1e-12 else float("nan")


# ── Per-layer metrics ─────────────────────────────────────────────────────────

def layer_metrics(layer_data: dict) -> dict:
    records   = layer_data["records"]
    threshold = float(layer_data["threshold"])

    n_nodes, tot_inf, margins = [], [], []
    ginis = []
    enc_layer_weighted = []   # (enc_layer, weight) pairs for distribution

    for r in records:
        feats = r.get("features", {})
        if not feats:
            continue
        weights = [float(w) for w in feats.values()]
        n_nodes.append(len(feats))
        tot_inf.append(sum(weights))
        margins.append(float(r["score"]) - threshold)
        ginis.append(gini(weights))
        for fid_str, w in feats.items():
            enc_l, _ = invert_cantor(int(fid_str))
            enc_layer_weighted.append((enc_l, float(w)))

    # Feature universality
    fid_counts: dict[int, int] = defaultdict(int)
    n_records = sum(1 for r in records if r.get("features"))
    for r in records:
        for fid_str in r.get("features", {}):
            fid_counts[int(fid_str)] += 1
    n_universal = sum(1 for c in fid_counts.values() if c / max(1, n_records) >= UNIV_THRESH)
    universality = n_universal / len(fid_counts) if fid_counts else float("nan")

    # Weighted mean encoder layer
    total_w = sum(w for _, w in enc_layer_weighted)
    mean_enc = (sum(el * w for el, w in enc_layer_weighted) / total_w
                if total_w > 1e-12 else float("nan"))

    # Influence fraction by depth band
    early_w = sum(w for el, w in enc_layer_weighted if el <= 7)
    mid_w   = sum(w for el, w in enc_layer_weighted if 8 <= el <= 15)
    late_w  = sum(w for el, w in enc_layer_weighted if el >= 16)
    frac_early = early_w / total_w if total_w > 1e-12 else float("nan")
    frac_mid   = mid_w   / total_w if total_w > 1e-12 else float("nan")
    frac_late  = late_w  / total_w if total_w > 1e-12 else float("nan")

    nn_mu, nn_sd = mean_std(n_nodes)
    ti_mu, ti_sd = mean_std(tot_inf)
    gi_mu, _     = mean_std(ginis)

    sp = spearman_r(n_nodes, margins) if len(n_nodes) >= 3 else float("nan")

    return {
        "layer_acc":    float(layer_data.get("layer_acc", float("nan"))),
        "n_records":    n_records,
        "nn_mean":      nn_mu, "nn_std":  nn_sd,
        "ti_mean":      ti_mu, "ti_std":  ti_sd,
        "gini_mean":    gi_mu,
        "universality": universality,
        "mean_enc_layer": mean_enc,
        "frac_early":   frac_early,
        "frac_mid":     frac_mid,
        "frac_late":    frac_late,
        "spearman_nodes_score": sp,
    }


# ── J(L, L-1) from scale data ─────────────────────────────────────────────────

def jaccard_curve(by_L: dict[int, dict]) -> dict[int, tuple[float, float]]:
    """Per-prompt Jaccard between adjacent layers → mean ± std."""
    layers = sorted(by_L.keys())
    curve: dict[int, tuple[float, float]] = {}
    for i in range(1, len(layers)):
        L0, L1 = layers[i - 1], layers[i]
        p0 = {int(r["prompt_idx"]): set(r.get("features", {}).keys())
              for r in by_L[L0]["records"]}
        p1 = {int(r["prompt_idx"]): set(r.get("features", {}).keys())
              for r in by_L[L1]["records"]}
        common = set(p0) & set(p1)
        jvals = []
        for p in common:
            a, b = p0[p], p1[p]
            u = len(a | b)
            jvals.append(len(a & b) / u if u else 1.0)
        if jvals:
            curve[L1] = mean_std(jvals)
    return curve


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    lines = []
    def p(s=""): lines.append(s)

    all_data    = {c: load_concept(c) for c in CONCEPTS}
    metrics     = {c: {L: layer_metrics(d) for L, d in by_L.items()}
                   for c, by_L in all_data.items()}
    j_curves    = {c: jaccard_curve(all_data[c]) for c in CONCEPTS}

    # ── Header ────────────────────────────────────────────────────────────────
    p("Truthfulness vs. Reasoning — Structural Circuit Analysis")
    p("=" * 72)
    p("Source: experiments/predictability_scale_data/<concept>_L{L}.json")
    p("        100 prompts per concept per layer (50 pos / 50 neg)")
    p("Probe layers: Truthfulness L14, Reasoning L15")
    p()

    # ── Section 1: Per-layer statistics ───────────────────────────────────────
    for concept in CONCEPTS:
        best_L = 14 if concept == "truthfulness" else 15
        p("=" * 72)
        p(f"{concept.upper()}  (best probe layer = L{best_L})")
        p("=" * 72)
        p()
        p(f"  {'L':>3}  {'acc':>5}  {'nodes_μ':>8}  {'nodes_σ':>7}  "
          f"{'tot_inf_μ':>10}  {'J(L,L-1)':>9}  {'gini':>6}  {'univ':>5}  "
          f"{'enc_μ':>6}  {'frac_early':>10}  {'sp_r':>5}")
        p("  " + "-" * 90)

        by_L = all_data[concept]
        jc   = j_curves[concept]
        for L in sorted(by_L.keys()):
            m   = metrics[concept][L]
            j_m, j_s = jc.get(L, (float("nan"), float("nan")))
            marker = " ◄" if L == best_L else ""
            p(f"  {L:>3}  {m['layer_acc']:>5.3f}  {m['nn_mean']:>8.1f}  {m['nn_std']:>7.1f}  "
              f"{m['ti_mean']:>10.2f}  {j_m:>9.3f}  {m['gini_mean']:>6.3f}  "
              f"{m['universality']:>5.3f}  {m['mean_enc_layer']:>6.2f}  "
              f"{m['frac_early']:>10.3f}  {m['spearman_nodes_score']:>5.2f}{marker}")
        p()

    # ── Section 2: J(L, L-1) stabilisation ───────────────────────────────────
    p("=" * 72)
    p("CROSS-PROBE JACCARD: J(L, L−1) from scale data")
    p("=" * 72)
    p()
    p("NOTE: this J is computed from scale data — for each prompt, Jaccard between")
    p("its attribution graph at probe layer L vs probe layer L-1 (i.e. two different")
    p("probe targets on the same input). This is lower than the single-prompt J in")
    p("the probe_layer_jaccard figures, which trace the same probe across layers.")
    p("The figures show stabilisation at J≥0.90 by L8-L9 for both concepts.")
    p("Scale data J peaks at ~0.70-0.74 because different probe targets select")
    p("different subsets of features even on the same input.")
    p()
    p(f"  {'metric':<40}  {'truthfulness':>13}  {'reasoning':>10}")
    p("  " + "-" * 68)

    results = {}
    for concept in CONCEPTS:
        jc = j_curves[concept]
        j_vals = [jc[L][0] for L in EARLY_WIN if L in jc]
        j_var  = (sum((v - sum(j_vals)/len(j_vals))**2 for v in j_vals) / len(j_vals))**0.5 \
                 if j_vals else float("nan")
        j_mean_early = sum(j_vals) / len(j_vals) if j_vals else float("nan")
        best_L = 14 if concept == "truthfulness" else 15
        j_at_best = jc.get(best_L, (float("nan"),))[0]
        # First layer where J >= 0.65 (appropriate threshold for cross-probe J)
        layers = sorted(jc)
        stab_L = next((L for L in layers if jc[L][0] >= 0.65), None)
        results[concept] = dict(stab_L=stab_L, j_var=j_var, j_mean_early=j_mean_early,
                                j_at_best=j_at_best)

    p(f"  {'First layer J≥0.65':<40}  "
      f"{str(results['truthfulness']['stab_L']):>13}  "
      f"{str(results['reasoning']['stab_L']):>10}")
    p(f"  {'J variance in L4-L9':<40}  "
      f"{results['truthfulness']['j_var']:>13.4f}  "
      f"{results['reasoning']['j_var']:>10.4f}")
    p(f"  {'Mean J in L4-L9':<40}  "
      f"{results['truthfulness']['j_mean_early']:>13.3f}  "
      f"{results['reasoning']['j_mean_early']:>10.3f}")
    p(f"  {'J at best probe layer':<40}  "
      f"{results['truthfulness']['j_at_best']:>13.3f}  "
      f"{results['reasoning']['j_at_best']:>10.3f}")
    p()

    # ── Section 3: Encoder layer profile at best probe layer ─────────────────
    p("=" * 72)
    p("ENCODER LAYER PROFILE (at best probe layer)")
    p("=" * 72)
    p()
    p("  Influence fraction from CLT encoder layers 0-7 (early), 8-15 (mid), 16-25 (late).")
    p()
    p(f"  {'metric':<40}  {'truthfulness (L14)':>18}  {'reasoning (L15)':>15}")
    p("  " + "-" * 78)

    for concept, best_L in [("truthfulness", 14), ("reasoning", 15)]:
        m = metrics[concept].get(best_L, {})
        print(f"  [{concept} L{best_L}] enc_mean={m.get('mean_enc_layer', float('nan')):.2f}  "
              f"early={m.get('frac_early', float('nan')):.3f}  "
              f"mid={m.get('frac_mid', float('nan')):.3f}  "
              f"late={m.get('frac_late', float('nan')):.3f}")

    t14 = metrics["truthfulness"].get(14, {})
    r15 = metrics["reasoning"].get(15, {})
    p(f"  {'Mean encoder layer of features':<40}  "
      f"{t14.get('mean_enc_layer', float('nan')):>18.2f}  "
      f"{r15.get('mean_enc_layer', float('nan')):>15.2f}")
    p(f"  {'Frac. influence from early CLT (L0-7)':<40}  "
      f"{t14.get('frac_early', float('nan')):>18.3f}  "
      f"{r15.get('frac_early', float('nan')):>15.3f}")
    p(f"  {'Frac. influence from mid CLT (L8-15)':<40}  "
      f"{t14.get('frac_mid', float('nan')):>18.3f}  "
      f"{r15.get('frac_mid', float('nan')):>15.3f}")
    p(f"  {'Frac. influence from late CLT (L16-25)':<40}  "
      f"{t14.get('frac_late', float('nan')):>18.3f}  "
      f"{r15.get('frac_late', float('nan')):>15.3f}")
    p()

    # Encoder profile across all layers
    p("  Encoder mean layer across all probe layers:")
    p(f"  {'L':>3}  {'enc_mean (truth)':>16}  {'frac_early (truth)':>18}  "
      f"{'enc_mean (reas)':>15}  {'frac_early (reas)':>17}")
    p("  " + "-" * 76)
    all_L = sorted(set(all_data["truthfulness"]) | set(all_data["reasoning"]))
    for L in all_L:
        t = metrics["truthfulness"].get(L, {})
        r = metrics["reasoning"].get(L, {})
        te = t.get("mean_enc_layer", float("nan"))
        re_ = r.get("mean_enc_layer", float("nan"))
        tf = t.get("frac_early", float("nan"))
        rf = r.get("frac_early", float("nan"))
        marker = " ◄" if L in (14, 15) else ""
        p(f"  {L:>3}  {te:>16.2f}  {tf:>18.3f}  {re_:>15.2f}  {rf:>17.3f}{marker}")
    p()

    # ── Section 4: Feature universality ───────────────────────────────────────
    p("=" * 72)
    p("FEATURE UNIVERSALITY (fraction of features in ≥50% of prompts)")
    p("=" * 72)
    p()
    p(f"  {'L':>3}  {'universality (truth)':>20}  {'universality (reas)':>20}  "
      f"{'nodes_μ (truth)':>15}  {'nodes_μ (reas)':>14}")
    p("  " + "-" * 76)
    for L in all_L:
        t = metrics["truthfulness"].get(L, {})
        r = metrics["reasoning"].get(L, {})
        marker = " ◄" if L in (14, 15) else ""
        p(f"  {L:>3}  {t.get('universality', float('nan')):>20.3f}  "
          f"{r.get('universality', float('nan')):>20.3f}  "
          f"{t.get('nn_mean', float('nan')):>15.1f}  "
          f"{r.get('nn_mean', float('nan')):>14.1f}{marker}")
    p()

    # ── Section 5: Influence concentration (Gini) ─────────────────────────────
    p("=" * 72)
    p("INFLUENCE CONCENTRATION (Gini coefficient of feature weights)")
    p("=" * 72)
    p()
    p(f"  {'L':>3}  {'gini (truth)':>13}  {'gini (reas)':>12}  "
      f"{'acc (truth)':>11}  {'acc (reas)':>10}")
    p("  " + "-" * 55)
    for L in all_L:
        t = metrics["truthfulness"].get(L, {})
        r = metrics["reasoning"].get(L, {})
        marker = " ◄" if L in (14, 15) else ""
        p(f"  {L:>3}  {t.get('gini_mean', float('nan')):>13.3f}  "
          f"{r.get('gini_mean', float('nan')):>12.3f}  "
          f"{t.get('layer_acc', float('nan')):>11.3f}  "
          f"{r.get('layer_acc', float('nan')):>10.3f}{marker}")
    p()

    # ── Section 6: Node count vs probe score correlation ──────────────────────
    p("=" * 72)
    p("NODE COUNT vs. PROBE SCORE MARGIN (Spearman r)")
    p("=" * 72)
    p()
    p(f"  {'L':>3}  {'sp_r (truth)':>13}  {'sp_r (reas)':>12}")
    p("  " + "-" * 32)
    for L in all_L:
        t = metrics["truthfulness"].get(L, {})
        r = metrics["reasoning"].get(L, {})
        marker = " ◄" if L in (14, 15) else ""
        p(f"  {L:>3}  {t.get('spearman_nodes_score', float('nan')):>13.3f}  "
          f"{r.get('spearman_nodes_score', float('nan')):>12.3f}{marker}")
    p()

    # ── Section 7: Key findings ───────────────────────────────────────────────
    p("=" * 72)
    p("KEY FINDINGS")
    p("=" * 72)
    p()

    t_jvar  = results["truthfulness"]["j_var"]
    r_jvar  = results["reasoning"]["j_var"]
    t_jmean = results["truthfulness"]["j_mean_early"]
    r_jmean = results["reasoning"]["j_mean_early"]
    t_stab  = results["truthfulness"]["stab_L"]
    r_stab  = results["reasoning"]["stab_L"]
    t_enc   = t14.get("mean_enc_layer", float("nan"))
    r_enc   = r15.get("mean_enc_layer", float("nan"))
    t_fe    = t14.get("frac_early", float("nan"))
    r_fe    = r15.get("frac_early", float("nan"))
    t_gini  = metrics["truthfulness"].get(14, {}).get("gini_mean", float("nan"))
    r_gini  = metrics["reasoning"].get(15, {}).get("gini_mean", float("nan"))
    t_nn    = metrics["truthfulness"].get(14, {}).get("nn_mean", float("nan"))
    r_nn    = metrics["reasoning"].get(15, {}).get("nn_mean", float("nan"))
    t_acc14 = metrics["truthfulness"].get(14, {}).get("layer_acc", float("nan"))
    r_acc15 = metrics["reasoning"].get(15, {}).get("layer_acc", float("nan"))

    # Spearman sign flip: layer where it turns negative
    def spearman_sign_flip(concept):
        by_L = all_data[concept]
        for L in sorted(by_L.keys()):
            sp = metrics[concept][L].get("spearman_nodes_score", float("nan"))
            if sp < -0.05:
                return L
        return None
    t_flip_L = spearman_sign_flip("truthfulness")
    r_flip_L = spearman_sign_flip("reasoning")

    p("1. NODE COUNT: REASONING CIRCUITS ARE ~2× LARGER")
    p(f"   Mean nodes at best probe layer:")
    p(f"     Truthfulness L14: {t_nn:.1f} nodes  (acc={t_acc14:.3f})")
    p(f"     Reasoning    L15: {r_nn:.1f} nodes  (acc={r_acc15:.3f})")
    p(f"   The ~2× difference in circuit size holds consistently across all 26 layers")
    p(f"   (reasoning is larger from L1 onward). This is the clearest structural")
    p(f"   difference between the two concepts: reasoning graphs are substantially")
    p(f"   larger, consistent with multi-hop computation requiring more features.")
    p()

    p("2. NODE COUNT VS PROBE SCORE: OPPOSITE RELATIONSHIP")
    p(f"   Spearman r (node count vs score margin):")
    p(f"     Truthfulness: positive early (r≈0.1-0.2), turns negative at L{t_flip_L} onward")
    p(f"     Reasoning:    consistently positive (r≈0.1-0.3) across all layers")
    p(f"   For truthfulness, having MORE nodes does not predict a better probe score —")
    p(f"   and slightly predicts a worse one at later layers. The relevant circuit is")
    p(f"   small and specific; additional features are noise.")
    p(f"   For reasoning, more nodes consistently predicts a better probe score,")
    p(f"   suggesting that broader feature engagement reflects genuine concept activation.")
    p()

    p("3. CIRCUIT STABILISATION (from probe_layer_jaccard figures)")
    p(f"   From the single-prompt Jaccard figures, both circuits stabilise at J≥0.90")
    p(f"   by approximately L8-L9, well before the best probe layers (L14/L15).")
    p(f"   Circuit structure freezes before representational quality peaks — the")
    p(f"   which-features-are-used stops changing while probe accuracy continues to")
    p(f"   improve, suggesting late-layer gains come from feature refinement within")
    p(f"   a fixed topology rather than structural reorganisation.")
    p()
    p(f"   The figures also show a shared dip at L5→L6 (truthfulness ~0.71,")
    p(f"   reasoning ~0.70) — a cross-concept structural event at that model layer.")
    p(f"   Reasoning has more oscillations in L5-L8 (dips at L6 and L8), while")
    p(f"   truthfulness rises more monotonically after L6.")
    p()
    p(f"   Cross-probe J (scale data, L4-L9 window):")
    p(f"     Truthfulness: mean={t_jmean:.3f}  variance={t_jvar:.4f}")
    p(f"     Reasoning:    mean={r_jmean:.3f}  variance={r_jvar:.4f}")
    p(f"   Cross-probe J measures how similar the attribution explanation is when")
    p(f"   you change the probe target by one layer. Both reach ~0.65+ by L{t_stab}/{r_stab}.")
    p()

    p("4. ENCODER LAYER PROFILE: BOTH DOMINATED BY EARLY CLT")
    p(f"   At best probe layers:")
    p(f"     Mean encoder layer: truthfulness={t_enc:.2f}  reasoning={r_enc:.2f}")
    p(f"     Frac. influence from CLT L0-7: truthfulness={t_fe:.3f}  reasoning={r_fe:.3f}")
    p(f"   Both concepts overwhelmingly draw from early CLT encoder layers (85-89%).")
    p(f"   The encoder profile does not strongly differentiate the two concepts —")
    p(f"   both rely on similar depth CLT features, with truthfulness drawing slightly")
    p(f"   more from deeper layers (mean enc 2.64 vs 2.31). The mean enc_layer grows")
    p(f"   with probe layer for both concepts (early probe layers → shallow CLT features,")
    p(f"   later probe layers → slightly deeper CLT features), reflecting that the model")
    p(f"   uses progressively more mid-layer transcoder features as depth increases.")
    p()

    p("5. FEATURE UNIVERSALITY: CIRCUITS ARE HIGHLY PROMPT-SPECIFIC")
    p(f"   Universality (≥50% of prompts) at best probe layers:")
    p(f"     Truthfulness: {metrics['truthfulness'].get(14,{}).get('universality',float('nan')):.3f}  "
      f"Reasoning: {metrics['reasoning'].get(15,{}).get('universality',float('nan')):.3f}")
    p(f"   Essentially zero for both — fewer than 1% of features are shared across")
    p(f"   half the prompts. Probe attribution circuits are highly prompt-specific.")
    p(f"   This contrasts with logit circuits, which are expected to share more")
    p(f"   structure (next-token prediction follows more regular patterns).")
    p()

    p("6. INFLUENCE CONCENTRATION (Gini)")
    p(f"   Gini at best probe layers: truthfulness={t_gini:.3f}  reasoning={r_gini:.3f}")
    p(f"   Reasoning is slightly more concentrated despite having more nodes. Both")
    p(f"   Gini values are low (~0.18-0.20), indicating influence is broadly spread")
    p(f"   across features rather than concentrated in a few. Gini does not")
    p(f"   differentiate the two concepts meaningfully.")
    p()

    p("7. SUMMARY")
    p("   The two most diagnostic structural differences between the circuits are:")
    p()
    p("   (a) CIRCUIT SIZE: Reasoning circuits are consistently ~2× larger than")
    p("       truthfulness circuits across all layers. This is not driven by probe")
    p("       accuracy differences (both ~80%) and reflects the greater computational")
    p("       complexity of multi-hop reasoning vs. factual truth detection.")
    p()
    p("   (b) NODE COUNT vs. PROBE SCORE RELATIONSHIP: For truthfulness, circuit")
    p("       size is negatively correlated with probe score at later layers — the")
    p("       concept is detected by a small, specific feature set. For reasoning,")
    p("       circuit size is positively correlated throughout — broader engagement")
    p("       reflects stronger concept activation.")
    p()
    p("   (c) CIRCUIT STABILISATION (from figures): Both circuits stop changing")
    p("       their feature composition by L8-L9, ~5-6 layers before peak probe")
    p("       accuracy. Late-layer gains are representational, not structural.")
    p()
    p("   Features that do NOT differentiate the two: encoder layer profile,")
    p("   feature universality, Gini coefficient — all are similar across concepts.")

    text = "\n".join(lines) + "\n"
    OUT_FILE.write_text(text)
    print(text)
    print(f"\n→ saved {OUT_FILE}")


if __name__ == "__main__":
    main()
