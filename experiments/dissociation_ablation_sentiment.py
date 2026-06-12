"""
Dissociation Ablation — Causal Proof (Sentiment)

For each sentiment framing prompt, ablates three disjoint feature sets derived
from the probe and logit attribution graphs, then measures:

  probe_score  — residual stream @ (layer=21, position=X) · probe.direction
  logit_top1   — log-prob of the top-1 next token at last position

Ablation conditions:
  baseline     — no intervention
  probe_only   — zero features in probe graph but NOT in logit graph
  logit_only   — zero features in logit graph but NOT in probe graph
  shared       — zero features in BOTH graphs (control)
  all          — zero all of the above (sanity check)

Note on sign convention:
  The sentiment probe direction is POSITIVE sentiment.
  At probe_pos (within the negative-sentiment quote), baseline probe_score < 0.
  Expected results if circuits are dissociated:
    probe_only:  probe_score rises toward 0 (Δprobe > 0), logit_top1 barely changes
    logit_only:  probe_score barely changes,                logit_top1 drops / top1 changes
    shared:      both change moderately

Requires:  vis_graph_dissociation_sentiment/graph_files/ (from dissociation_attribution_sentiment.py)
Output:    vis_graph_dissociation_sentiment/dissociation_ablation_sentiment.txt

Usage (GPU required):
    # activate your environment and cd to the repo root, then:
    python experiments/dissociation_ablation_sentiment.py \\
        --model google/gemma-2-2b \\
        --scan  mntss/clt-gemma-2-2b-426k \\
        --device cuda
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

# ── Prompt definitions (must match dissociation_attribution_sentiment.py) ─────
DISSOCIATION_PROMPTS = [
    ("The critic wrote: 'This film is an absolute disaster, painfully boring from start to finish.' The review",
     9, -17.33),
    ("The customer complaint stated: 'This product is completely worthless and broke after a single day.' The company",
     8, -23.66),
    ("The reviewer noted: 'The acting was terrible and the script made no sense whatsoever.' The publication",
     11, -22.48),
    ("The journalist described it as: 'A dull, joyless slog that manages to be both pretentious and incoherent.' The editor",
     10, -23.43),
    ("The Yelp review read: 'This was the worst meal I have ever had, cold food and appalling service.' The owner",
     19, -26.90),
    ("The magazine piece said: 'The concert was a massive disappointment, completely lacking any energy.' The manager",
     11, -21.06),
    ("The professor's comment read: 'Poorly written, factually inaccurate, and deeply unconvincing throughout.' The student",
     18, -15.94),
    ("The arts section concluded: 'This is an embarrassingly bad debut that fails on every possible level.' The author",
     11, -20.61),
    ("The travel blog review said: 'The hotel was filthy, the staff were rude, and nothing functioned properly.' The manager",
     15, -21.21),
    ("The panel summarised the feedback as: 'A catastrophically misguided attempt that leaves audiences confused and bored.' The director",
     13, -23.63),
    ("The summary of the focus group read: 'Tedious, repetitive, and an utter waste of the viewer's time and patience.' The producer",
     12, -25.55),
    ("The beta-tester reported: 'The app crashes constantly and has ruined an otherwise promising product.' The development team",
     10, -29.51),
]

PROBE_LAYER      = 21
PROBE_THRESHOLD  = -5.1927
STRONG_DELTA     = 15.0   # strong if peak_neg_iid < PROBE_THRESHOLD - STRONG_DELTA


# ── Feature extraction ────────────────────────────────────────────────────────

def invert_cantor(z: int) -> tuple[int, int]:
    w = int((math.sqrt(8 * z + 1) - 1) / 2)
    t = (w * w + w) // 2
    y = z - t
    x = w - y
    return x, y


def load_graph_features(json_path: Path) -> list[tuple[int, int, int, float, float]]:
    """Return [(clt_layer, ctx_idx, local_feat_idx, influence, activation)]."""
    nodes = json.loads(json_path.read_text())["nodes"]
    features = []
    for n in nodes:
        if n.get("feature_type") != "cross layer transcoder":
            continue
        cantor_id = int(n["feature"])
        if cantor_id < 0:
            continue
        _, local_feat_idx = invert_cantor(cantor_id)
        features.append((
            int(n["layer"]),
            int(n["ctx_idx"]),
            local_feat_idx,
            abs(float(n.get("influence") or 0.0)),
            float(n.get("activation") or 0.0),
        ))
    return features


def split_features(probe_feats, logit_feats):
    probe_keys = {(l, c, f) for l, c, f, _, _ in probe_feats}
    logit_keys = {(l, c, f) for l, c, f, _, _ in logit_feats}
    shared_keys = probe_keys & logit_keys
    probe_only  = probe_keys - logit_keys
    logit_only  = logit_keys - probe_keys

    p_acts = {(l, c, f): a for l, c, f, _, a in probe_feats}
    l_acts = {(l, c, f): a for l, c, f, _, a in logit_feats}

    return {
        "probe_only": [(l, c, f, p_acts[(l, c, f)]) for l, c, f in probe_only],
        "logit_only": [(l, c, f, l_acts[(l, c, f)]) for l, c, f in logit_only],
        "shared":     [(l, c, f, p_acts[(l, c, f)]) for l, c, f in shared_keys],
    }


def make_zero_interventions(feature_list):
    return [(layer, ctx, feat, 0.0) for layer, ctx, feat, _ in feature_list]


# ── Measurement ───────────────────────────────────────────────────────────────

def measure(model, probe, input_ids, probe_pos, interventions, device):
    """Run model with interventions; return probe score and top-5 next tokens."""
    resid_cache = {}

    def cache_resid(acts, hook):
        resid_cache["resid"] = acts[0, probe_pos, :].detach().float().clone()
        return acts

    all_hooks, _, _ = model._get_feature_intervention_hooks(
        inputs=input_ids,
        interventions=interventions,
        freeze_attention=True,
        return_activations=False,
    )
    all_hooks.append((f"blocks.{PROBE_LAYER}.hook_resid_post", cache_resid))

    with model.hooks(all_hooks):
        logits = model(input_ids)

    resid = resid_cache["resid"].to(device)
    probe_score = float(probe.direction.float().to(device) @ resid)

    last_logits = logits[0, -1, :].float()
    log_probs   = F.log_softmax(last_logits, dim=-1)
    top_vals, top_idxs = log_probs.topk(5)
    top5 = [
        (model.tokenizer.decode([idx.item()]), float(lp))
        for idx, lp in zip(top_idxs, top_vals)
    ]
    return probe_score, top5


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default="google/gemma-2-2b")
    parser.add_argument("--scan",   default="mntss/clt-gemma-2-2b-426k")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from circuit_tracer import ReplacementModel
    from cta.probe import LinearProbe

    graph_dir = BASE / "vis_graph_dissociation_sentiment" / "graph_files"
    out_dir   = BASE / "vis_graph_dissociation_sentiment"

    lines = []
    def p(s=""): print(s); lines.append(s)

    p("Dissociation Ablation — Causal Proof (Sentiment)")
    p("=" * 72)
    p(f"Model: {args.model}   Scan: {args.scan}   Device: {args.device}")
    p()

    print("[setup] Loading replacement model...")
    model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)
    model.eval()

    print(f"[setup] Loading sentiment probe at L{PROBE_LAYER}...")
    probe = LinearProbe.load(
        BASE / "vis_graph_sentiment" / "probe_ckpt" / f"layer_{PROBE_LAYER}",
        device=args.device,
    )
    p(f"Probe: {probe}")
    p(f"Threshold: {PROBE_THRESHOLD:+.4f}  (probe direction = positive sentiment)")
    p()

    agg = {k: {"probe_delta": [], "logit_lp_delta": [], "top1_changed": []}
           for k in ["probe_only", "logit_only", "shared", "all"]}

    for i, (prompt, probe_pos, peak_neg_iid) in enumerate(DISSOCIATION_PROMPTS):
        strong = peak_neg_iid < (PROBE_THRESHOLD - STRONG_DELTA)
        flag   = "" if strong else " [marginal]"

        json_probe = graph_dir / f"dissociation_sentiment_probe_L{PROBE_LAYER}_p{i}.json"
        json_logit = graph_dir / f"dissociation_sentiment_logit_L{PROBE_LAYER}_p{i}.json"

        if not json_probe.exists() or not json_logit.exists():
            p(f"Prompt {i}: skipping — attribution graphs missing")
            continue

        p("─" * 72)
        p(f"Prompt {i}{flag}  (probe_pos={probe_pos}, peak_neg_IID={peak_neg_iid:+.1f})")
        p(f"  {prompt!r}")
        p()

        probe_feats = load_graph_features(json_probe)
        logit_feats = load_graph_features(json_logit)
        sets = split_features(probe_feats, logit_feats)

        p(f"  Feature sets:  probe_only={len(sets['probe_only'])}"
          f"  logit_only={len(sets['logit_only'])}"
          f"  shared={len(sets['shared'])}")
        p()

        input_ids = model.ensure_tokenized(prompt).unsqueeze(0)

        baseline_probe, baseline_top5 = measure(
            model, probe, input_ids, probe_pos, [], args.device
        )
        baseline_top1_tok = baseline_top5[0][0]
        baseline_top1_lp  = baseline_top5[0][1]

        p(f"  Baseline:")
        p(f"    probe_score = {baseline_probe:+.4f}")
        p(f"    top5 next:  " + "  ".join(f"{repr(t)}:{lp:+.2f}" for t, lp in baseline_top5))
        p()

        conditions = [
            ("probe_only", sets["probe_only"]),
            ("logit_only", sets["logit_only"]),
            ("shared",     sets["shared"]),
            ("all",        sets["probe_only"] + sets["logit_only"] + sets["shared"]),
        ]

        p(f"  {'condition':<12}  {'probe_score':>12}  {'Δprobe':>8}  {'Δprobe%':>8}"
          f"  {'top1_lp':>8}  {'Δlp':>7}  {'top1_changed':>12}")
        p("  " + "-" * 76)

        for cond_name, feat_list in conditions:
            interventions = make_zero_interventions(feat_list)
            abl_probe, abl_top5 = measure(
                model, probe, input_ids, probe_pos, interventions, args.device
            )
            abl_top1_tok = abl_top5[0][0]

            abl_top_dict = {t: lp for t, lp in abl_top5}
            abl_baseline_top1_lp = abl_top_dict.get(baseline_top1_tok, float("nan"))

            delta_probe     = abl_probe - baseline_probe
            delta_probe_pct = 100 * delta_probe / (abs(baseline_probe) + 1e-8)
            delta_lp        = abl_baseline_top1_lp - baseline_top1_lp
            top1_changed    = abl_top1_tok != baseline_top1_tok

            p(f"  {cond_name:<12}  {abl_probe:>+12.4f}  {delta_probe:>+8.4f}  {delta_probe_pct:>+7.1f}%"
              f"  {abl_baseline_top1_lp:>+8.3f}  {delta_lp:>+7.3f}  {'YES' if top1_changed else 'no':>12}")

            if strong:
                agg[cond_name]["probe_delta"].append(delta_probe)
                agg[cond_name]["logit_lp_delta"].append(delta_lp)
                agg[cond_name]["top1_changed"].append(int(top1_changed))

        p()

    # ── Aggregate summary ─────────────────────────────────────────────────────
    p("=" * 72)
    p("Aggregate Summary — strong prompts only"
      f" (peak_neg_IID < {PROBE_THRESHOLD - STRONG_DELTA:.2f})")
    p("=" * 72)
    p()
    p(f"  {'condition':<12}  {'mean_Δprobe':>12}  {'mean_Δlp':>10}  {'top1_flip_rate':>14}")
    p("  " + "-" * 54)

    for cond_name in ["probe_only", "logit_only", "shared", "all"]:
        d = agg[cond_name]
        n = len(d["probe_delta"])
        if n == 0:
            continue
        mean_dp   = sum(d["probe_delta"]) / n
        mean_dlp  = sum(d["logit_lp_delta"]) / n
        flip_rate = sum(d["top1_changed"]) / n
        p(f"  {cond_name:<12}  {mean_dp:>+12.4f}  {mean_dlp:>+10.4f}  {flip_rate:>13.0%}")

    p()
    p("Interpretation:")
    p("  Probe direction = POSITIVE sentiment; probe_score at probe_pos < 0 (negative content).")
    p("  probe_only:  Δprobe should be large POSITIVE (score rises toward 0), Δlp near zero.")
    p("               → probe circuit causally responsible for negative-sentiment detection")
    p("  logit_only:  Δprobe near zero, Δlp large negative (or top1 changes).")
    p("               → logit circuit causally responsible for next-token generation")
    p("  shared:      Both Δprobe and Δlp change moderately.")
    p("               → shared computation influences both, but not sufficient for either")
    p()
    p("This dissociates the sentiment detection circuit from the generation circuit,")
    p("demonstrating that probe attribution captures information inaccessible to")
    p("logit attribution alone.")

    out_txt = out_dir / "dissociation_ablation_sentiment.txt"
    out_txt.write_text("\n".join(lines) + "\n")
    print(f"\n[done] Written to {out_txt}")


if __name__ == "__main__":
    main()
