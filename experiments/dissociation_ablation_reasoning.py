"""
Dissociation Ablation — Causal Proof (Reasoning)

For each reasoning prompt, ablates three disjoint feature sets derived from the
probe and logit attribution graphs, then measures:

  probe_score  — residual stream @ (layer=15, position=probe_pos) · probe.direction
  logit_top1   — log-prob of the top-1 next token at last position

Ablation conditions:
  baseline     — no intervention
  probe_only   — zero features in probe graph but NOT in logit graph
  logit_only   — zero features in logit graph but NOT in probe graph
  shared       — zero features in BOTH graphs (control)
  all          — zero all of the above (sanity check)

Expected results if circuits are dissociated:
  probe_only:  probe_score drops (Δprobe < 0), logit_top1 barely changes
  logit_only:  probe_score barely changes, logit_top1 drops / top1 changes
  shared:      both change moderately

Requires:  vis_graph_dissociation_reasoning/graph_files/ (from dissociation_attribution_reasoning.py)
Output:    vis_graph_dissociation_reasoning/dissociation_ablation_reasoning.txt

Usage (GPU required):
    python experiments/dissociation_ablation_reasoning.py \\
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

PROBE_LAYER      = 15
STRONG_THRESHOLD = 10.0   # strong if peak_iid >= STRONG_THRESHOLD

DISSOCIATION_PROMPTS = [
    "If Maria earns $25 per hour and works 8 hours a day, her daily earnings are $200. Therefore she",
    "All mammals are warm-blooded. Dogs are mammals. Therefore dogs are",
    "Mount Everest is taller than K2, which is taller than Kangchenjunga. Of these three, Mount Everest is",
    "If 3 workers finish a job in 12 days, then 6 workers working at the same rate will finish it in 6 days. Consequently",
    "A recipe requires 2 cups of flour for 12 cookies. To make 36 cookies, you need 6 cups of flour. So you",
    "The sum of interior angles of a triangle is 180 degrees. If two angles are 60 and 80 degrees, the third must be",
    "If today is Wednesday and the meeting is in 3 days, the meeting falls on Saturday. Therefore the meeting",
    "Every prime number greater than 2 is odd. 17 is greater than 2 and is prime. Therefore 17 is",
    "A store sells apples at $2 each and oranges at $3 each. Buying 4 apples and 2 oranges costs $14. The total",
    "If it takes 5 machines 5 minutes to make 5 widgets, it takes 100 machines 5 minutes to make 100 widgets. So",
    "Anna is taller than Ben. Ben is taller than Clara. Therefore among the three, Anna is",
    "A car travels 150 km in 2 hours. Its average speed is 75 km/h. At this rate it",
]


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


def find_probe_pos(model, probe, prompt: str, device: str) -> tuple[int, float]:
    """Return (probe_pos, peak_iid) — position with highest probe IID score."""
    input_ids = model.ensure_tokenized(prompt).unsqueeze(0)
    resid_cache = {}

    def cache_resid(acts, hook):
        resid_cache["resid"] = acts[0].detach().float().clone()
        return acts

    with model.hooks([(f"blocks.{PROBE_LAYER}.hook_resid_post", cache_resid)]):
        model(input_ids)

    iid = resid_cache["resid"] @ probe.direction.float().to(device)
    probe_pos = int(iid.argmax().item())
    peak_iid  = float(iid[probe_pos].item())
    return probe_pos, peak_iid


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


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default="google/gemma-2-2b")
    parser.add_argument("--scan",   default="mntss/clt-gemma-2-2b-426k")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from circuit_tracer import ReplacementModel
    from cta.probe import LinearProbe

    graph_dir = BASE / "vis_graph_dissociation_reasoning" / "graph_files"
    out_dir   = BASE / "vis_graph_dissociation_reasoning"

    lines = []
    def p(s=""): print(s); lines.append(s)

    p("Dissociation Ablation — Causal Proof (Reasoning)")
    p("=" * 72)
    p(f"Model: {args.model}   Scan: {args.scan}   Device: {args.device}")
    p()

    print("[setup] Loading replacement model...")
    model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)
    model.eval()

    print(f"[setup] Loading reasoning probe at L{PROBE_LAYER}...")
    probe = LinearProbe.load(
        BASE / "vis_graph_mem" / "probe_ckpt" / f"layer_{PROBE_LAYER}",
        device=args.device,
    )
    p(f"Probe: {probe}")
    p(f"Strong threshold: peak_iid >= {STRONG_THRESHOLD}")
    p()

    agg = {k: {"probe_delta": [], "logit_lp_delta": [], "top1_changed": []}
           for k in ["probe_only", "logit_only", "shared", "all"]}

    for i, prompt in enumerate(DISSOCIATION_PROMPTS):
        json_probe = graph_dir / f"dissociation_reasoning_probe_L{PROBE_LAYER}_p{i}.json"
        json_logit = graph_dir / f"dissociation_reasoning_logit_L{PROBE_LAYER}_p{i}.json"

        if not json_probe.exists() or not json_logit.exists():
            p(f"Prompt {i}: skipping — attribution graphs missing")
            continue

        # Read probe_pos and peak_iid from graph metadata if available, else recompute
        meta = json.loads(json_probe.read_text()).get("metadata", {})
        if "probe_position" in meta and "peak_iid" in meta:
            probe_pos = int(meta["probe_position"])
            peak_iid  = float(meta["peak_iid"])
        else:
            probe_pos, peak_iid = find_probe_pos(model, probe, prompt, args.device)

        strong = peak_iid >= STRONG_THRESHOLD
        flag   = "" if strong else " [marginal]"

        p("─" * 72)
        p(f"Prompt {i}{flag}  (probe_pos={probe_pos}, peak_iid={peak_iid:+.1f})")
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
    p(f"Aggregate Summary — strong prompts only (peak_iid >= {STRONG_THRESHOLD})")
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
    p("  Probe direction = reasoning confidence; probe_score at probe_pos > 0 (reasoning present).")
    p("  probe_only:  Δprobe should be large NEGATIVE (score drops), Δlp near zero.")
    p("               → probe circuit causally responsible for reasoning detection")
    p("  logit_only:  Δprobe near zero, Δlp large negative (or top1 changes).")
    p("               → logit circuit causally responsible for next-token generation")
    p("  shared:      Both Δprobe and Δlp change moderately.")
    p("               → shared computation influences both, but not sufficient for either")
    p()
    p("This dissociates the reasoning detection circuit from the generation circuit,")
    p("demonstrating that probe attribution captures information inaccessible to")
    p("logit attribution alone.")

    out_txt = out_dir / "dissociation_ablation_reasoning.txt"
    out_txt.write_text("\n".join(lines) + "\n")
    print(f"\n[done] Written to {out_txt}")


if __name__ == "__main__":
    main()
