"""
Dissociation Scale — Probe vs. Logit Circuits (100 prompts per concept)
=======================================================================
Scales the dissociation ablation from n=8-12 hand-picked strong prompts to the
full 100-prompt set used in the predictability scale experiment.

For each prompt at the concept's best probe layer:
  1. Reuses probe attribution graph from vis_graph_<concept>_predictor/
  2. Runs logit attribution (the only new GPU compute)
  3. Splits features: probe-exclusive / logit-exclusive / shared
  4. Ablates each set, measures:
       ΔS    — change in probe score at (best_layer, last_token)
       flip  — whether top-1 next-token prediction changed

Outputs (Vast-local, gitignored):
  vis_graph_<concept>_dissociation_scale/graph_files/  — logit graphs

Output (push to git):
  experiments/predictability_results/<concept>_dissociation_scale.json

Usage:
    python experiments/dissociation_scale.py --concept toxicity --device cuda
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

CONCEPTS = {
    "toxicity":     {"probe_dir": "vis_graph_tox",       "best_layer": 22},
    "sentiment":    {"probe_dir": "vis_graph_sentiment", "best_layer": 21},
    "reasoning":    {"probe_dir": "vis_graph_mem",       "best_layer": 15},
    "truthfulness": {"probe_dir": "vis_graph_truth",     "best_layer": 14},
}


# ── Feature helpers ───────────────────────────────────────────────────────────

def invert_cantor(z: int) -> tuple[int, int]:
    w = int((math.sqrt(8 * z + 1) - 1) / 2)
    t = (w * w + w) // 2
    y = z - t
    return w - y, y


def load_graph_features(json_path: Path) -> list[tuple[int, int, int, float]]:
    """Return [(clt_layer, ctx_idx, local_feat_idx, activation)] from a graph JSON."""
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
            float(n.get("activation") or 0.0),
        ))
    return features


def split_features(probe_feats, logit_feats):
    probe_keys = {(l, c, f) for l, c, f, _ in probe_feats}
    logit_keys = {(l, c, f) for l, c, f, _ in logit_feats}
    p_acts = {(l, c, f): a for l, c, f, a in probe_feats}
    l_acts = {(l, c, f): a for l, c, f, a in logit_feats}
    return {
        "probe_only": [(l, c, f, p_acts[(l, c, f)]) for l, c, f in (probe_keys - logit_keys)],
        "logit_only": [(l, c, f, l_acts[(l, c, f)]) for l, c, f in (logit_keys - probe_keys)],
        "shared":     [(l, c, f, p_acts[(l, c, f)]) for l, c, f in (probe_keys & logit_keys)],
    }


def make_zero_interventions(feature_list):
    return [(layer, ctx, feat, 0.0) for layer, ctx, feat, _ in feature_list]


# ── Measurement ───────────────────────────────────────────────────────────────

def measure(model, probe_direction, input_ids, probe_layer, probe_pos, interventions, device):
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
    all_hooks.append((f"blocks.{probe_layer}.hook_resid_post", cache_resid))

    with model.hooks(all_hooks):
        logits = model(input_ids)

    probe_score = float(probe_direction.to(device) @ resid_cache["resid"].to(device))

    last_logits = logits[0, -1, :].float()
    log_probs   = F.log_softmax(last_logits, dim=-1)
    top_vals, top_idxs = log_probs.topk(5)
    top5 = [(model.tokenizer.decode([idx.item()]), float(lp))
            for idx, lp in zip(top_idxs, top_vals)]

    return probe_score, top5


# ── Aggregation helper ────────────────────────────────────────────────────────

def _agg_cond(per_prompt, cond):
    deltas = [r["conditions"][cond]["delta_probe"] for r in per_prompt]
    flips  = [r["conditions"][cond]["top1_flipped"] for r in per_prompt]
    n = len(deltas)
    mean = sum(deltas) / n
    std  = (sum((x - mean) ** 2 for x in deltas) / n) ** 0.5
    return {
        "delta_probe_mean": float(mean),
        "delta_probe_std":  float(std),
        "flip_rate":        float(sum(flips) / n),
        "n":                n,
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--concept",           choices=list(CONCEPTS), required=True)
    parser.add_argument("--model",             default="google/gemma-2-2b")
    parser.add_argument("--scan",              default="mntss/clt-gemma-2-2b-426k")
    parser.add_argument("--device",            default="cuda")
    parser.add_argument("--batch_size",        type=int, default=256)
    parser.add_argument("--max_feature_nodes", type=int, default=5000)
    parser.add_argument("--node_threshold",    type=float, default=0.8)
    parser.add_argument("--edge_threshold",    type=float, default=0.98)
    parser.add_argument("--force_relogit",     action="store_true")
    args = parser.parse_args()

    from circuit_tracer import ReplacementModel
    from circuit_tracer.attribution.attribute import attribute
    from circuit_tracer.utils.create_graph_files import create_graph_files
    from cta.probe import LinearProbe

    concept = args.concept
    cfg     = CONCEPTS[concept]
    L       = cfg["best_layer"]

    scale_data_path = BASE / "experiments" / "predictability_scale_data" / f"{concept}_L{L}.json"
    if not scale_data_path.exists():
        print(f"ERROR: {scale_data_path} not found — run predictability_probe_accuracy_scale.py first.")
        sys.exit(1)

    records = json.loads(scale_data_path.read_text())["records"]
    print(f"[{concept}] {len(records)} prompts from L{L} scale data")

    probe_graph_dir = BASE / f"vis_graph_{concept}_predictor" / "graph_files"
    logit_graph_dir = BASE / f"vis_graph_{concept}_dissociation_scale" / "graph_files"
    logit_graph_dir.mkdir(parents=True, exist_ok=True)
    results_dir = BASE / "experiments" / "predictability_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"[setup] loading model {args.model}...")
    model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)
    model.eval()

    probe = LinearProbe.load(
        BASE / cfg["probe_dir"] / "probe_ckpt" / f"layer_{L}", device=args.device
    )
    probe_direction = (
        probe.iid_direction if probe.iid_direction is not None else probe.direction
    ).float().to(args.device)
    print(f"[setup] probe: {probe}")

    per_prompt = []

    for r in records:
        pidx     = int(r["prompt_idx"])
        prompt   = r["prompt"]
        last_pos = len(model.tokenizer(prompt).input_ids) - 1

        json_probe = probe_graph_dir / f"{concept}_L{L}_p{pidx}.json"
        if not json_probe.exists():
            print(f"  p{pidx:>3} SKIP — probe graph missing")
            continue

        json_logit = logit_graph_dir / f"{concept}_logit_p{pidx}.json"
        if not json_logit.exists() or args.force_relogit:
            torch.cuda.empty_cache()
            try:
                g = attribute(
                    prompt=prompt,
                    model=model,
                    batch_size=args.batch_size,
                    max_feature_nodes=args.max_feature_nodes,
                )
                create_graph_files(
                    g,
                    slug=f"{concept}_logit_p{pidx}",
                    output_path=str(logit_graph_dir),
                    scan=g.scan,
                    node_threshold=args.node_threshold,
                    edge_threshold=args.edge_threshold,
                )
            except Exception as e:
                print(f"  p{pidx:>3} logit attribution FAILED: {e}")
                continue

        try:
            probe_feats = load_graph_features(json_probe)
            logit_feats = load_graph_features(json_logit)
        except Exception as e:
            print(f"  p{pidx:>3} graph load FAILED: {e}")
            continue

        sets      = split_features(probe_feats, logit_feats)
        input_ids = model.ensure_tokenized(prompt).unsqueeze(0)

        baseline_probe, baseline_top5 = measure(
            model, probe_direction, input_ids, L, last_pos, [], args.device
        )
        baseline_top1 = baseline_top5[0][0]

        result = {
            "prompt_idx":     pidx,
            "n_probe_only":   len(sets["probe_only"]),
            "n_logit_only":   len(sets["logit_only"]),
            "n_shared":       len(sets["shared"]),
            "baseline_probe": baseline_probe,
            "conditions":     {},
        }

        for cond, feat_list in [
            ("probe_only", sets["probe_only"]),
            ("logit_only", sets["logit_only"]),
            ("shared",     sets["shared"]),
        ]:
            abl_probe, abl_top5 = measure(
                model, probe_direction, input_ids, L, last_pos,
                make_zero_interventions(feat_list), args.device,
            )
            result["conditions"][cond] = {
                "probe_score":  abl_probe,
                "delta_probe":  abl_probe - baseline_probe,
                "top1_flipped": int(abl_top5[0][0] != baseline_top1),
            }

        per_prompt.append(result)

        dp = result["conditions"]["probe_only"]["delta_probe"]
        dl = result["conditions"]["logit_only"]["delta_probe"]
        fp = result["conditions"]["probe_only"]["top1_flipped"]
        fl = result["conditions"]["logit_only"]["top1_flipped"]
        print(f"  p{pidx:>3}  baseline={baseline_probe:+.2f}  "
              f"Δprobe_only={dp:+.2f}(flip={fp})  Δlogit_only={dl:+.2f}(flip={fl})")

    if not per_prompt:
        print("No results — exiting.")
        return

    aggregate = {cond: _agg_cond(per_prompt, cond)
                 for cond in ["probe_only", "logit_only", "shared"]}

    print(f"\n{'='*60}")
    print(f"[{concept}]  n={len(per_prompt)} prompts  layer={L}")
    print(f"{'='*60}")
    print(f"  {'condition':<12}  {'mean ΔS':>9}  {'std ΔS':>7}  {'flip_rate':>10}")
    print("  " + "-" * 44)
    for cond, stats in aggregate.items():
        print(f"  {cond:<12}  {stats['delta_probe_mean']:>+9.3f}  "
              f"{stats['delta_probe_std']:>7.3f}  {stats['flip_rate']:>10.1%}")

    out_path = results_dir / f"{concept}_dissociation_scale.json"
    out_path.write_text(json.dumps({
        "concept":    concept,
        "layer":      L,
        "n_prompts":  len(per_prompt),
        "aggregate":  aggregate,
        "per_prompt": per_prompt,
    }, indent=2))
    print(f"\n→ {out_path}")


if __name__ == "__main__":
    main()
