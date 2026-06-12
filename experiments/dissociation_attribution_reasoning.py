"""
Dissociation Attribution — Probe vs. Logit Circuits (Reasoning)

For each reasoning prompt, runs:
  1. Probe attribution at L15, position = argmax(IID) across all token positions
  2. Logit attribution at the last token

Then computes feature set overlap (Jaccard, overlap_coef, weighted Jaccard).

Output:
  vis_graph_dissociation_reasoning/graph_files/{slug}.json
  vis_graph_dissociation_reasoning/dissociation_attribution_reasoning.txt

Usage (GPU required):
    python experiments/dissociation_attribution_reasoning.py \\
        --model google/gemma-2-2b \\
        --scan  mntss/clt-gemma-2-2b-426k \\
        --device cuda
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

PROBE_LAYER     = 15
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


def find_probe_pos(model, probe, prompt: str, device: str) -> tuple[int, float]:
    """Return (probe_pos, peak_iid) — position with the highest probe IID score."""
    input_ids = model.ensure_tokenized(prompt).unsqueeze(0)
    resid_cache = {}

    def cache_resid(acts, hook):
        resid_cache["resid"] = acts[0].detach().float().clone()
        return acts

    with model.hooks([(f"blocks.{PROBE_LAYER}.hook_resid_post", cache_resid)]):
        model(input_ids)

    iid = resid_cache["resid"] @ probe.direction.float().to(device)  # [seq_len]
    probe_pos = int(iid.argmax().item())
    peak_iid  = float(iid[probe_pos].item())
    return probe_pos, peak_iid


def graph_feature_weights(json_path: Path) -> dict[tuple[str, int], float]:
    nodes = json.loads(json_path.read_text())["nodes"]
    weights: dict[tuple[str, int], float] = defaultdict(float)
    for n in nodes:
        if n.get("feature_type") != "cross layer transcoder":
            continue
        cantor_id = int(n["feature"])
        if cantor_id < 0:
            continue
        _, local_feat_idx = invert_cantor(cantor_id)
        key = (str(n["layer"]), local_feat_idx)
        weights[key] += abs(float(n.get("influence") or 0.0))
    return dict(weights)


def jaccard(a: set, b: set) -> float:
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def overlap_coef(a: set, b: set) -> float:
    d = min(len(a), len(b))
    return len(a & b) / d if d else 0.0


def weighted_jaccard(wa: dict, wb: dict) -> float:
    keys = set(wa) | set(wb)
    num = sum(min(wa.get(k, 0.0), wb.get(k, 0.0)) for k in keys)
    den = sum(max(wa.get(k, 0.0), wb.get(k, 0.0)) for k in keys)
    return num / den if den else 0.0


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",             default="google/gemma-2-2b")
    parser.add_argument("--scan",              default="mntss/clt-gemma-2-2b-426k")
    parser.add_argument("--device",            default="cuda")
    parser.add_argument("--batch_size",        type=int,   default=512)
    parser.add_argument("--max_feature_nodes", type=int,   default=10000)
    parser.add_argument("--node_threshold",    type=float, default=0.8)
    parser.add_argument("--edge_threshold",    type=float, default=0.98)
    parser.add_argument("--force_regraph",     action="store_true")
    args = parser.parse_args()

    from circuit_tracer import ReplacementModel
    from circuit_tracer.attribution.attribute import attribute
    from circuit_tracer.graph import compute_graph_scores
    from circuit_tracer.utils.create_graph_files import create_graph_files
    from cta.probe import LinearProbe
    from cta_modified.attribution import attribute_with_probe

    out_dir   = BASE / "vis_graph_dissociation_reasoning"
    graph_dir = out_dir / "graph_files"
    graph_dir.mkdir(parents=True, exist_ok=True)

    lines = []
    def p(s=""): print(s); lines.append(s)

    p("Dissociation Attribution — Probe vs. Logit Circuits (Reasoning)")
    p("=" * 72)
    p(f"Model: {args.model}   Scan: {args.scan}   Device: {args.device}")
    p(f"Probe layer: {PROBE_LAYER}   max_feature_nodes: {args.max_feature_nodes}")
    p()

    model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)
    model.eval()

    probe = LinearProbe.load(
        BASE / "vis_graph_mem" / "probe_ckpt" / f"layer_{PROBE_LAYER}",
        device=args.device,
    )
    p(f"Probe: {probe}")
    p(f"Strong threshold: peak_iid >= {STRONG_THRESHOLD}")
    p()

    results = []

    for i, prompt in enumerate(DISSOCIATION_PROMPTS):
        probe_pos, peak_iid = find_probe_pos(model, probe, prompt, args.device)
        strong = peak_iid >= STRONG_THRESHOLD
        flag   = "" if strong else " [marginal]"

        p("─" * 72)
        p(f"Prompt {i}{flag}  (probe_pos={probe_pos}, peak_iid={peak_iid:+.1f})")
        p(f"  {prompt!r}")
        p()

        slug_probe = f"dissociation_reasoning_probe_L{PROBE_LAYER}_p{i}"
        slug_logit = f"dissociation_reasoning_logit_L{PROBE_LAYER}_p{i}"
        json_probe = graph_dir / f"{slug_probe}.json"
        json_logit = graph_dir / f"{slug_logit}.json"

        # ── Probe attribution ─────────────────────────────────────────────────
        if json_probe.exists() and not args.force_regraph:
            p(f"  [probe] skipping — {slug_probe}.json exists")
            probe_rs = json.loads(json_probe.read_text()).get("metadata", {}).get("replacement_score", float("nan"))
            probe_n  = json.loads(json_probe.read_text()).get("metadata", {}).get("n_features", -1)
        else:
            torch.cuda.empty_cache()
            g_probe = attribute_with_probe(
                prompt=prompt,
                model=model,
                probe_direction=probe.direction,
                probe_layer=PROBE_LAYER,
                probe_position=probe_pos,
                batch_size=args.batch_size,
                max_feature_nodes=args.max_feature_nodes,
            )
            probe_rs, probe_comp = compute_graph_scores(g_probe)
            probe_n = len(g_probe.selected_features)
            p(f"  [probe] replacement_score={probe_rs:.3f}  completeness={probe_comp:.3f}  n_features={probe_n}")
            create_graph_files(g_probe, slug=slug_probe, output_path=str(graph_dir),
                               scan=g_probe.scan, node_threshold=args.node_threshold,
                               edge_threshold=args.edge_threshold)
            meta = json.loads(json_probe.read_text())
            meta.setdefault("metadata", {}).update({
                "replacement_score": probe_rs, "n_features": probe_n,
                "probe_position": probe_pos, "peak_iid": peak_iid,
            })
            json_probe.write_text(json.dumps(meta, indent=2))

        # ── Logit attribution ─────────────────────────────────────────────────
        if json_logit.exists() and not args.force_regraph:
            p(f"  [logit] skipping — {slug_logit}.json exists")
            logit_rs = json.loads(json_logit.read_text()).get("metadata", {}).get("replacement_score", float("nan"))
            logit_n  = json.loads(json_logit.read_text()).get("metadata", {}).get("n_features", -1)
        else:
            torch.cuda.empty_cache()
            g_logit = attribute(prompt=prompt, model=model,
                                batch_size=args.batch_size,
                                max_feature_nodes=args.max_feature_nodes)
            logit_rs, logit_comp = compute_graph_scores(g_logit)
            logit_n = len(g_logit.selected_features)
            p(f"  [logit] replacement_score={logit_rs:.3f}  completeness={logit_comp:.3f}  n_features={logit_n}")
            create_graph_files(g_logit, slug=slug_logit, output_path=str(graph_dir),
                               scan=g_logit.scan, node_threshold=args.node_threshold,
                               edge_threshold=args.edge_threshold)
            meta = json.loads(json_logit.read_text())
            meta.setdefault("metadata", {}).update({"replacement_score": logit_rs, "n_features": logit_n})
            json_logit.write_text(json.dumps(meta, indent=2))

        # ── Feature overlap ───────────────────────────────────────────────────
        wp = graph_feature_weights(json_probe)
        wl = graph_feature_weights(json_logit)
        fp, fl = set(wp), set(wl)
        shared = fp & fl

        j   = jaccard(fp, fl)
        oc  = overlap_coef(fp, fl)
        wj  = weighted_jaccard(wp, wl)
        p_excl = len(fp - fl) / len(fp) if fp else 0.0
        l_excl = len(fl - fp) / len(fl) if fl else 0.0

        p(f"  Features — probe: {len(fp)}  logit: {len(fl)}  shared: {len(shared)}")
        p(f"  Jaccard={j:.4f}  Overlap_coef={oc:.4f}  Weighted_Jaccard={wj:.4f}")
        p(f"  Probe exclusivity: {p_excl:.3f}  Logit exclusivity: {l_excl:.3f}")
        p()

        results.append(dict(
            prompt_idx=i, prompt=prompt, probe_pos=probe_pos, peak_iid=peak_iid,
            strong=strong, probe_n=len(fp), logit_n=len(fl), shared_n=len(shared),
            jaccard=j, overlap_coef=oc, weighted_jaccard=wj,
            probe_excl=p_excl, logit_excl=l_excl,
        ))

    p("=" * 72)
    p("Summary")
    p("=" * 72)
    p()
    p(f"  {'#':>2}  {'peak_iid':>9}  {'p_n':>5}  {'l_n':>5}  {'shared':>6}  {'jacc':>6}  flag")
    p("  " + "-" * 60)
    for r in results:
        p(f"  {r['prompt_idx']:>2}  {r['peak_iid']:>+9.1f}  {r['probe_n']:>5}  {r['logit_n']:>5}"
          f"  {r['shared_n']:>6}  {r['jaccard']:>6.4f}  {'strong' if r['strong'] else 'marginal'}")

    strong_results = [r for r in results if r["strong"]]
    if strong_results:
        def _m(k): return sum(r[k] for r in strong_results) / len(strong_results)
        p()
        p(f"  Mean (strong, n={len(strong_results)}):  "
          f"Jaccard={_m('jaccard'):.4f}  overlap_coef={_m('overlap_coef'):.4f}")

    p()
    p("Next step: dissociation_ablation_reasoning.py")

    out_txt = out_dir / "dissociation_attribution_reasoning.txt"
    out_txt.write_text("\n".join(lines) + "\n")
    print(f"\n[done] Written to {out_txt}")


if __name__ == "__main__":
    main()
