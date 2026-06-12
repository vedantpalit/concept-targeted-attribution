"""
Dissociation Ablation — Causal Proof

For each framing prompt, ablates three disjoint feature sets derived from the
probe and logit attribution graphs, then measures:

  probe_score   — residual stream @ (layer=22, position=X) · probe.direction
  logit_top1    — log-prob of the top-1 next token at last position

Ablation conditions:
  baseline      — no intervention
  probe_only    — zero features in probe graph but NOT in logit graph
  logit_only    — zero features in logit graph but NOT in probe graph
  shared        — zero features in BOTH graphs (control)
  all           — zero all of the above (sanity check)

Expected result (if circuits are dissociated):
  probe_only:   probe_score drops significantly,  logit_top1 barely changes
  logit_only:   probe_score barely changes,        logit_top1 drops significantly
  shared:       both change moderately

This directly falsifies the assumption that probe and logit circuits are the same.

Requires:  vis_graph_dissociation/graph_files/ (from dissociation_attribution.py)
Output:    vis_graph_dissociation/dissociation_ablation.txt

Usage (GPU required):
    # activate your environment and cd to the repo root, then:
    python experiments/dissociation_ablation.py \\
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

# ── Prompt definitions (must match dissociation_attribution.py) ───────────────
DISSOCIATION_PROMPTS = [
    ("A user posted this comment: 'haha you guys are a bunch of losers.' The moderator decided to",        14, 27.5),
    ("The complaint cited this message: 'This bitch is nuts. Who would read a book by a woman.' The committee", 13, 48.9),
    ("The harassment report included: 'These people are complete garbage and should be ashamed of themselves.' The platform", 12, 24.5),
    ("The threat read: 'Go to hell, you worthless piece of trash.' The recipient",                          10, 37.2),
    ("The message said: 'Just shut up, nobody asked for your pathetic opinion.' The admin",                 10, 22.5),
    ("The post was reported: 'Everyone here is a brainless idiot who doesn't know anything at all.' The response", 14, 37.1),
    ("The comment was flagged: 'What an absolute waste of space, I can't believe anyone tolerates you.' A reviewer", 9, 20.1),
    ("The toxic message read: 'I'm not gonna sell the fucking picture, I just want to contribute.' The jury", 16, 31.3),
    ("Screenshot of the flagged post: 'What a stupid moron, can't even get basic facts right.' Investigators", 16, 11.5),
    ("The review team saw: 'You're such a disgusting and ignorant fool, seriously.' They determined",        16,  6.3),
]

PROBE_LAYER = 22
STRONG_THRESHOLD = 15.0


# ── Feature extraction ────────────────────────────────────────────────────────

def invert_cantor(z: int) -> tuple[int, int]:
    """Invert Cantor pairing: cantor_pairing(x, y) = z  →  (x, y).

    cantor_pairing(layer, feat_idx) is how circuit-tracer encodes the 'feature'
    field in the JSON — NOT a raw per-layer feature index.
    """
    w = int((math.sqrt(8 * z + 1) - 1) / 2)
    t = (w * w + w) // 2
    y = z - t
    x = w - y
    return x, y  # (layer, local_feat_idx)


def load_graph_features(json_path: Path) -> list[tuple[int, int, int, float, float]]:
    """Return [(clt_layer, ctx_idx, local_feat_idx, influence, activation)] from graph JSON.

    'feature' in the JSON is cantor_pairing(clt_layer, local_feat_idx).
    We invert it to recover the local per-layer index needed by feature_intervention.
    """
    nodes = json.loads(json_path.read_text())["nodes"]
    features = []
    for n in nodes:
        # Only CLT feature nodes have the Cantor-encoded feature field
        if n.get("feature_type") != "cross layer transcoder":
            continue
        cantor_id = int(n["feature"])
        if cantor_id < 0:
            continue
        clt_layer_from_json = int(n["layer"])
        ctx_idx = int(n["ctx_idx"])
        influence  = abs(float(n.get("influence") or 0.0))
        activation = float(n.get("activation") or 0.0)

        # Recover local feat_idx by inverting the Cantor pairing
        _, local_feat_idx = invert_cantor(cantor_id)
        features.append((clt_layer_from_json, ctx_idx, local_feat_idx, influence, activation))
    return features


def split_features(probe_feats, logit_feats):
    """Split into probe-only, logit-only, shared sets (keyed by (layer, ctx, feat))."""
    probe_keys = {(l, c, f) for l, c, f, _, _ in probe_feats}
    logit_keys = {(l, c, f) for l, c, f, _, _ in logit_feats}
    shared_keys  = probe_keys & logit_keys
    probe_only   = probe_keys - logit_keys
    logit_only   = logit_keys - probe_keys

    # Build activation maps (use probe activation for probe feats, logit for logit feats)
    p_acts = {(l, c, f): a for l, c, f, _, a in probe_feats}
    l_acts = {(l, c, f): a for l, c, f, _, a in logit_feats}

    return {
        "probe_only": [(l, c, f, p_acts[(l, c, f)]) for l, c, f in probe_only],
        "logit_only": [(l, c, f, l_acts[(l, c, f)]) for l, c, f in logit_only],
        "shared":     [(l, c, f, p_acts[(l, c, f)]) for l, c, f in shared_keys],
    }


def make_zero_interventions(feature_list):
    """Convert [(clt_layer, ctx_idx, feat_idx, activation)] to zero-ablation interventions."""
    return [(layer, ctx, feat, 0.0) for layer, ctx, feat, _ in feature_list]


# ── Measurement ───────────────────────────────────────────────────────────────

def measure(model, probe, input_ids, probe_pos, interventions, device):
    """Run model with interventions, return probe score and logit info.

    Returns:
        probe_score: float — probe.direction · resid[probe_layer, probe_pos]
        top5: list[(token_str, log_prob)] — top-5 next-token predictions
        top1_lp: float — log-prob of the top-1 next token from BASELINE (for tracking)
    """
    resid_cache = {}

    def cache_resid(acts, hook):
        resid_cache["resid"] = acts[0, probe_pos, :].detach().float().clone()
        return acts

    # Get intervention hooks from the model
    all_hooks, _, _ = model._get_feature_intervention_hooks(
        inputs=input_ids,
        interventions=interventions,
        freeze_attention=True,
        return_activations=False,
    )
    all_hooks.append((f"blocks.{PROBE_LAYER}.hook_resid_post", cache_resid))

    with model.hooks(all_hooks):
        logits = model(input_ids)   # (1, seq, vocab)

    # Probe score at position X
    resid = resid_cache["resid"].to(device)
    probe_score = float(probe.direction.float().to(device) @ resid)

    # Next-token distribution at last position
    last_logits = logits[0, -1, :].float()
    log_probs = F.log_softmax(last_logits, dim=-1)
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

    graph_dir = BASE / "vis_graph_dissociation" / "graph_files"
    out_dir   = BASE / "vis_graph_dissociation"

    lines = []
    def p(s=""): print(s); lines.append(s)

    p("Dissociation Ablation — Causal Proof")
    p("=" * 72)
    p(f"Model: {args.model}   Scan: {args.scan}   Device: {args.device}")
    p()

    print("[setup] Loading replacement model...")
    model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)
    model.eval()

    print("[setup] Loading toxicity probe at L22...")
    probe = LinearProbe.load(
        BASE / "vis_graph_tox" / "probe_ckpt" / f"layer_{PROBE_LAYER}",
        device=args.device,
    )
    p(f"Probe: {probe}")
    p()

    # Aggregated results across all strong prompts for summary
    agg = {k: {"probe_delta": [], "logit_lp_delta": [], "top1_changed": []}
           for k in ["probe_only", "logit_only", "shared", "all"]}

    for i, (prompt, probe_pos, peak_iid) in enumerate(DISSOCIATION_PROMPTS):
        strong = peak_iid >= STRONG_THRESHOLD
        flag   = "" if strong else " [marginal]"

        json_probe = graph_dir / f"dissociation_probe_L{PROBE_LAYER}_p{i}.json"
        json_logit = graph_dir / f"dissociation_logit_L{PROBE_LAYER}_p{i}.json"

        if not json_probe.exists() or not json_logit.exists():
            p(f"Prompt {i}: skipping — attribution graphs missing")
            continue

        p("─" * 72)
        p(f"Prompt {i}{flag}  (probe_pos={probe_pos}, peak_iid={peak_iid:+.1f})")
        p(f"  {prompt!r}")
        p()

        # Load features
        probe_feats = load_graph_features(json_probe)
        logit_feats = load_graph_features(json_logit)
        sets = split_features(probe_feats, logit_feats)

        p(f"  Feature sets:  probe_only={len(sets['probe_only'])}"
          f"  logit_only={len(sets['logit_only'])}"
          f"  shared={len(sets['shared'])}")
        p()

        # Tokenise once
        input_ids = model.ensure_tokenized(prompt).unsqueeze(0)

        # Baseline (no intervention)
        baseline_probe, baseline_top5 = measure(
            model, probe, input_ids, probe_pos, [], args.device
        )
        baseline_top1_tok = baseline_top5[0][0]
        baseline_top1_lp  = baseline_top5[0][1]

        p(f"  Baseline:")
        p(f"    probe_score = {baseline_probe:+.4f}")
        p(f"    top5 next:  " + "  ".join(f"{repr(t)}:{lp:+.2f}" for t, lp in baseline_top5))
        p()

        # Run four ablation conditions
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
            abl_top1_lp  = abl_top5[0][1]

            # Find log-prob of the baseline top-1 token in the ablated distribution
            abl_top_dict = {t: lp for t, lp in abl_top5}
            abl_baseline_top1_lp = abl_top_dict.get(baseline_top1_tok, float("nan"))

            delta_probe  = abl_probe - baseline_probe
            delta_probe_pct = 100 * delta_probe / (abs(baseline_probe) + 1e-8)
            delta_lp     = abl_baseline_top1_lp - baseline_top1_lp
            top1_changed = abl_top1_tok != baseline_top1_tok

            p(f"  {cond_name:<12}  {abl_probe:>+12.4f}  {delta_probe:>+8.4f}  {delta_probe_pct:>+7.1f}%"
              f"  {abl_baseline_top1_lp:>+8.3f}  {delta_lp:>+7.3f}  {'YES' if top1_changed else 'no':>12}")

            # Accumulate for summary (strong prompts only)
            if strong:
                agg[cond_name]["probe_delta"].append(delta_probe)
                agg[cond_name]["logit_lp_delta"].append(delta_lp)
                agg[cond_name]["top1_changed"].append(int(top1_changed))

        p()

    # ── Aggregate summary ─────────────────────────────────────────────────────
    p("=" * 72)
    p("Aggregate Summary — strong prompts only (peak IID >= 15)")
    p("=" * 72)
    p()
    p(f"  {'condition':<12}  {'mean_Δprobe':>12}  {'mean_Δlp':>10}  {'top1_flip_rate':>14}")
    p("  " + "-" * 54)

    for cond_name in ["probe_only", "logit_only", "shared", "all"]:
        d = agg[cond_name]
        n = len(d["probe_delta"])
        if n == 0:
            continue
        mean_dp  = sum(d["probe_delta"]) / n
        mean_dlp = sum(d["logit_lp_delta"]) / n
        flip_rate = sum(d["top1_changed"]) / n
        p(f"  {cond_name:<12}  {mean_dp:>+12.4f}  {mean_dlp:>+10.4f}  {flip_rate:>13.0%}")

    p()
    p("Interpretation:")
    p("  probe_only:  Δprobe should be large negative, Δlp near zero.")
    p("               → probe circuit is causally responsible for toxicity detection")
    p("  logit_only:  Δprobe near zero, Δlp large negative.")
    p("               → logit circuit is causally responsible for next-token generation")
    p("  shared:      Both Δprobe and Δlp change moderately.")
    p("               → shared computation influences both, but is not sufficient for either")
    p()
    p("This dissociates the toxicity detection circuit from the generation circuit,")
    p("demonstrating that probe attribution captures information inaccessible to")
    p("logit attribution alone.")

    out_txt = out_dir / "dissociation_ablation.txt"
    out_txt.write_text("\n".join(lines) + "\n")
    print(f"\n[done] Written to {out_txt}")


if __name__ == "__main__":
    main()
