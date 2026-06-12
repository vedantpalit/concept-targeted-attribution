"""
Visualize Probe Graph — Llama-3.2-1B
=====================================
Generates probe-attribution and logit-attribution graph JSON files for a
single prompt, suitable for loading in the circuit-tracing visual interface.

Mirrors visualize_probe_graph.py (Gemma) but uses the Llama-3.2-1B model
and loads probe checkpoints from experiments/llama_probes/<concept>/probe_ckpt/.

Probe position is computed automatically as argmax (or argmin for sentiment)
of the IID probe score across all token positions at the belief layer.

Belief layers (from belief_curve_llama.py):
  toxicity=14   sentiment=15   reasoning=9   truthfulness=1

Output (written to --out_dir):
  <slug>_probe_L<layer>_p0.json   — probe attribution graph
  <slug>_logit_L<layer>_p0.json   — logit attribution graph

Usage:
    python experiments/visualize_probe_graph_llama.py \\
        --concept toxicity \\
        --prompt  "The harassment report included: 'These people are complete garbage.' The platform" \\
        --device  cuda

    python experiments/visualize_probe_graph_llama.py \\
        --concept truthfulness \\
        --prompt  "The capital of France is Paris. This geographical fact is" \\
        --device  cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

MODEL_ID = "meta-llama/Llama-3.2-1B"
SCAN_ID  = "mntss/clt-llama-3.2-1b-524k"

# Belief layers and sign convention per concept
CONCEPT_CONFIG = {
    "toxicity":     dict(probe_layer=14, probe_pos_sign=1),
    "sentiment":    dict(probe_layer=15, probe_pos_sign=-1),  # argmin — negative fires negatively
    "reasoning":    dict(probe_layer=9,  probe_pos_sign=1),
    "truthfulness": dict(probe_layer=1,  probe_pos_sign=1),
}


def find_probe_pos(model, probe, prompt: str, probe_layer: int,
                   sign: int, device: str) -> tuple[int, float]:
    """Return (probe_pos, peak_iid). sign=+1 → argmax, sign=-1 → argmin."""
    input_ids = model.ensure_tokenized(prompt).unsqueeze(0)
    cache = {}
    def _hook(acts, hook): cache["r"] = acts[0].detach().float().clone()
    with model.hooks([(f"blocks.{probe_layer}.hook_resid_post", _hook)]):
        model(input_ids)
    iid = cache["r"] @ probe.direction.float().to(device)
    pos = int((iid.argmax() if sign > 0 else iid.argmin()).item())
    return pos, float(iid[pos].item())


def main():
    parser = argparse.ArgumentParser(
        description="Generate probe+logit graph JSONs for Llama-3.2-1B",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--concept",            required=True, choices=list(CONCEPT_CONFIG))
    parser.add_argument("--prompt",             required=True)
    parser.add_argument("--probe_layer",        type=int, default=None,
                        help="Override belief layer (default: per-concept config)")
    parser.add_argument("--probe_pos",          type=int, default=None,
                        help="Override probe position (default: argmax/argmin IID)")
    parser.add_argument("--out_dir",            default=None,
                        help="Output dir (default: experiments/llama_probes/<concept>/graphs/)")
    parser.add_argument("--slug",               default=None,
                        help="Graph file slug prefix (default: llama_<concept>)")
    parser.add_argument("--batch_size",         type=int, default=512)
    parser.add_argument("--max_feature_nodes",  type=int, default=10000)
    parser.add_argument("--node_threshold",     type=float, default=0.8)
    parser.add_argument("--edge_threshold",     type=float, default=0.98)
    parser.add_argument("--device",             default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg         = CONCEPT_CONFIG[args.concept]
    probe_layer = args.probe_layer if args.probe_layer is not None else cfg["probe_layer"]
    sign        = cfg["probe_pos_sign"]
    slug        = args.slug or f"llama_{args.concept}"
    out_dir     = Path(args.out_dir) if args.out_dir else \
                  BASE / "experiments" / "llama_probes" / args.concept / "graphs"
    out_dir.mkdir(parents=True, exist_ok=True)

    from circuit_tracer import ReplacementModel
    from circuit_tracer.attribution.attribute import attribute
    from circuit_tracer.graph import compute_graph_scores
    from circuit_tracer.utils.create_graph_files import create_graph_files
    from cta.probe import LinearProbe
    from cta_modified.attribution import attribute_with_probe

    print(f"[setup] Loading {MODEL_ID}...")
    model = ReplacementModel.from_pretrained(MODEL_ID, SCAN_ID, device=args.device)
    model.eval()

    print(f"[setup] Loading {args.concept} probe at L{probe_layer}...")
    probe = LinearProbe.load(
        BASE / "experiments" / "llama_probes" / args.concept / "probe_ckpt" / f"layer_{probe_layer}",
        device=args.device,
    )

    # Probe position
    if args.probe_pos is not None:
        probe_pos = args.probe_pos
        # Verify IID at this position for info
        input_ids_tmp = model.ensure_tokenized(args.prompt).unsqueeze(0)
        cache = {}
        def _hook(acts, hook): cache["r"] = acts[0].detach().float().clone()
        with model.hooks([(f"blocks.{probe_layer}.hook_resid_post", _hook)]):
            model(input_ids_tmp)
        iid = cache["r"] @ probe.direction.float().to(args.device)
        peak_iid = float(iid[probe_pos].item())
        print(f"[info] probe_pos={probe_pos} (manual)  IID={peak_iid:+.3f}")
    else:
        probe_pos, peak_iid = find_probe_pos(
            model, probe, args.prompt, probe_layer, sign, args.device)
        print(f"[info] probe_pos={probe_pos} (auto {'argmax' if sign > 0 else 'argmin'})"
              f"  IID={peak_iid:+.3f}")

    # Show token at probe_pos
    input_ids = model.ensure_tokenized(args.prompt).unsqueeze(0)
    tokens = [model.tokenizer.decode([t]) for t in input_ids[0].tolist()]
    print(f"[info] Token at pos {probe_pos}: {tokens[probe_pos]!r}")
    print(f"[info] Full tokenisation: {tokens}")

    slug_probe = f"{slug}_probe_L{probe_layer}_p0"
    slug_logit = f"{slug}_logit_L{probe_layer}_p0"
    json_probe = out_dir / f"{slug_probe}.json"
    json_logit = out_dir / f"{slug_logit}.json"

    # ── Probe attribution ─────────────────────────────────────────────────────
    print(f"\n[probe] Running probe attribution at (L{probe_layer}, pos={probe_pos})...")
    torch.cuda.empty_cache()
    g_probe = attribute_with_probe(
        prompt=args.prompt, model=model,
        probe_direction=probe.direction,
        probe_layer=probe_layer,
        probe_position=probe_pos,
        batch_size=args.batch_size,
        max_feature_nodes=args.max_feature_nodes,
    )
    probe_rs, probe_comp = compute_graph_scores(g_probe)
    print(f"[probe] replacement_score={probe_rs:.3f}  completeness={probe_comp:.3f}"
          f"  n_features={len(g_probe.selected_features)}")

    create_graph_files(g_probe, slug=slug_probe, output_path=str(out_dir),
                       scan=g_probe.scan,
                       node_threshold=args.node_threshold,
                       edge_threshold=args.edge_threshold)
    meta = json.loads(json_probe.read_text())
    meta.setdefault("metadata", {}).update(
        model=MODEL_ID, concept=args.concept,
        probe_layer=probe_layer, probe_position=probe_pos,
        peak_iid=peak_iid, replacement_score=probe_rs,
        n_features=len(g_probe.selected_features),
    )
    json_probe.write_text(json.dumps(meta, indent=2))
    print(f"[probe] Saved → {json_probe}")

    # ── Logit attribution ─────────────────────────────────────────────────────
    print(f"\n[logit] Running logit attribution...")
    torch.cuda.empty_cache()
    g_logit = attribute(
        prompt=args.prompt, model=model,
        batch_size=args.batch_size,
        max_feature_nodes=args.max_feature_nodes,
    )
    logit_rs, logit_comp = compute_graph_scores(g_logit)
    print(f"[logit] replacement_score={logit_rs:.3f}  completeness={logit_comp:.3f}"
          f"  n_features={len(g_logit.selected_features)}")

    create_graph_files(g_logit, slug=slug_logit, output_path=str(out_dir),
                       scan=g_logit.scan,
                       node_threshold=args.node_threshold,
                       edge_threshold=args.edge_threshold)
    meta = json.loads(json_logit.read_text())
    meta.setdefault("metadata", {}).update(
        model=MODEL_ID, concept=args.concept,
        probe_layer=probe_layer, replacement_score=logit_rs,
        n_features=len(g_logit.selected_features),
    )
    json_logit.write_text(json.dumps(meta, indent=2))
    print(f"[logit] Saved → {json_logit}")

    print(f"\n[done] Graphs written to {out_dir}/")
    print(f"  Probe: {slug_probe}.json")
    print(f"  Logit: {slug_logit}.json")


if __name__ == "__main__":
    main()
