"""
Dissociation Ablation — Causal Proof (Llama-3.2-1B)
=====================================================
Mirrors dissociation_ablation*.py for Gemma but targets Llama-3.2-1B.

Requires graph JSONs from dissociation_attribution_llama.py.

For each prompt, ablates three disjoint feature sets:
  probe_only  — features in probe graph but NOT in logit graph
  logit_only  — features in logit graph but NOT in probe graph
  shared      — features in BOTH graphs
  all         — union (sanity check)

Measures:
  probe_score  — resid @ probe.direction at (belief_layer, probe_pos)
  logit_top1   — whether the top-1 next-token prediction changed

Output: experiments/llama_probes/<concept>/dissociation/ablation.txt

Usage:
    python experiments/dissociation_ablation_llama.py --concept toxicity --device cuda
    python experiments/dissociation_ablation_llama.py --concept all      --device cuda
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

MODEL_ID = "meta-llama/Llama-3.2-1B"
SCAN_ID  = "mntss/clt-llama-3.2-1b-524k"

# Import prompt lists and config from attribution script
from experiments.dissociation_attribution_llama import (
    CONCEPT_CONFIG,
    invert_cantor,
    find_probe_pos,
    is_strong,
)


# ── Feature helpers ───────────────────────────────────────────────────────────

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
            int(n["layer"]), int(n["ctx_idx"]), local_feat_idx,
            abs(float(n.get("influence") or 0.0)),
            float(n.get("activation") or 0.0),
        ))
    return features


def split_features(probe_feats, logit_feats):
    probe_keys = {(l, c, f) for l, c, f, _, _ in probe_feats}
    logit_keys = {(l, c, f) for l, c, f, _, _ in logit_feats}
    shared_keys = probe_keys & logit_keys
    p_acts = {(l, c, f): a for l, c, f, _, a in probe_feats}
    l_acts = {(l, c, f): a for l, c, f, _, a in logit_feats}
    return {
        "probe_only": [(l, c, f, p_acts[(l, c, f)]) for l, c, f in probe_keys - logit_keys],
        "logit_only": [(l, c, f, l_acts[(l, c, f)]) for l, c, f in logit_keys - probe_keys],
        "shared":     [(l, c, f, p_acts[(l, c, f)]) for l, c, f in shared_keys],
    }


def make_zero_interventions(feature_list):
    return [(layer, ctx, feat, 0.0) for layer, ctx, feat, _ in feature_list]


# ── Measurement ───────────────────────────────────────────────────────────────

def measure(model, probe, input_ids, probe_layer, probe_pos, interventions, device):
    resid_cache = {}
    def cache_resid(acts, hook):
        resid_cache["r"] = acts[0, probe_pos, :].detach().float().clone()
    all_hooks, _, _ = model._get_feature_intervention_hooks(
        inputs=input_ids, interventions=interventions,
        freeze_attention=True, return_activations=False,
    )
    all_hooks.append((f"blocks.{probe_layer}.hook_resid_post", cache_resid))
    with model.hooks(all_hooks):
        logits = model(input_ids)

    probe_score = float(probe.direction.float().to(device) @ resid_cache["r"].to(device))
    last_lp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
    top_vals, top_idxs = last_lp.topk(5)
    top5 = [(model.tokenizer.decode([idx.item()]), float(lp))
            for idx, lp in zip(top_idxs, top_vals)]
    return probe_score, top5


# ── Per-concept runner ────────────────────────────────────────────────────────

def run_ablation(concept: str, cfg: dict, model, device: str) -> None:
    from cta.probe import LinearProbe

    probe_layer = cfg["probe_layer"]
    prompts     = cfg["prompts"]
    sign        = cfg["probe_pos_sign"]
    strong_thr  = cfg["strong_threshold"]
    slug_prefix = cfg["slug_prefix"]

    dis_dir   = BASE / "experiments" / "llama_probes" / concept / "dissociation"
    graph_dir = dis_dir / "graph_files"

    probe = LinearProbe.load(
        BASE / "experiments" / "llama_probes" / concept / "probe_ckpt" / f"layer_{probe_layer}",
        device=device,
    )

    lines = []
    def p(s=""): print(s); lines.append(s)

    p(f"Dissociation Ablation — Llama-3.2-1B  ({concept.upper()})")
    p("=" * 72)
    p(f"Probe layer: {probe_layer}")
    p()

    agg = {k: {"probe_delta": [], "logit_lp_delta": [], "top1_changed": []}
           for k in ["probe_only", "logit_only", "shared", "all"]}

    for i, prompt in enumerate(prompts):
        json_probe = graph_dir / f"{slug_prefix}_probe_L{probe_layer}_p{i}.json"
        json_logit = graph_dir / f"{slug_prefix}_logit_L{probe_layer}_p{i}.json"

        if not json_probe.exists() or not json_logit.exists():
            p(f"Prompt {i}: skipping — graphs missing (run dissociation_attribution_llama.py first)")
            continue

        # Recover probe_pos and peak_iid from graph metadata if saved
        meta = json.loads(json_probe.read_text()).get("metadata", {})
        if "probe_position" in meta and "peak_iid" in meta:
            probe_pos = int(meta["probe_position"])
            peak_iid  = float(meta["peak_iid"])
        else:
            probe_pos, peak_iid = find_probe_pos(model, probe, prompt, probe_layer, sign, device)

        strong = is_strong(peak_iid, sign, strong_thr)
        flag   = "" if strong else " [marginal]"

        p("─" * 72)
        p(f"Prompt {i}{flag}  (probe_pos={probe_pos}, peak_iid={peak_iid:+.2f})")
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
            model, probe, input_ids, probe_layer, probe_pos, [], device)
        baseline_top1_tok = baseline_top5[0][0]
        baseline_top1_lp  = baseline_top5[0][1]

        p(f"  Baseline:  probe_score={baseline_probe:+.4f}")
        p(f"    top5: " + "  ".join(f"{repr(t)}:{lp:+.2f}" for t, lp in baseline_top5))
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
                model, probe, input_ids, probe_layer, probe_pos, interventions, device)
            abl_top1_tok = abl_top5[0][0]

            abl_top_dict = {t: lp for t, lp in abl_top5}
            abl_baseline_top1_lp = abl_top_dict.get(baseline_top1_tok, float("nan"))

            delta_probe     = abl_probe - baseline_probe
            delta_probe_pct = 100 * delta_probe / (abs(baseline_probe) + 1e-8)
            delta_lp        = abl_baseline_top1_lp - baseline_top1_lp
            top1_changed    = abl_top1_tok != baseline_top1_tok

            p(f"  {cond_name:<12}  {abl_probe:>+12.4f}  {delta_probe:>+8.4f}"
              f"  {delta_probe_pct:>+7.1f}%  {abl_baseline_top1_lp:>+8.3f}"
              f"  {delta_lp:>+7.3f}  {'YES' if top1_changed else 'no':>12}")

            if strong:
                agg[cond_name]["probe_delta"].append(delta_probe)
                agg[cond_name]["logit_lp_delta"].append(delta_lp)
                agg[cond_name]["top1_changed"].append(int(top1_changed))
        p()

    # Aggregate summary
    strong_label = (f">= {strong_thr}" if sign > 0 else f"<= {strong_thr}")
    p("=" * 72)
    p(f"Aggregate Summary — strong prompts only (peak_iid {strong_label})")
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
    p("Expected dissociation pattern:")
    p("  probe_only: large Δprobe, flip_rate ~ 0%")
    p("  logit_only: near-zero Δprobe, flip_rate ~ 100%")
    p("  shared:     moderate both")

    out_txt = dis_dir / "ablation.txt"
    out_txt.write_text("\n".join(lines) + "\n")
    print(f"\n[done] {concept} → {out_txt}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    import argparse
    p = argparse.ArgumentParser(description="Llama-3.2-1B dissociation ablation")
    p.add_argument("--concept", choices=list(CONCEPT_CONFIG) + ["all"], default="all")
    p.add_argument("--device",  default="cuda")
    args = p.parse_args()

    from circuit_tracer import ReplacementModel

    print(f"[setup] Loading {MODEL_ID}...")
    model = ReplacementModel.from_pretrained(MODEL_ID, SCAN_ID, device=args.device)
    model.eval()

    concepts = list(CONCEPT_CONFIG) if args.concept == "all" else [args.concept]
    for concept in concepts:
        run_ablation(concept, CONCEPT_CONFIG[concept], model, args.device)


if __name__ == "__main__":
    main()
