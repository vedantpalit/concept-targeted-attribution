"""
Generate multi-prompt logit attribution graphs to match existing probe graphs.

For each concept, the 10 prompts already used in {concept}_probe_L{best}_{label}_p{i}.json
are read from their metadata, then logit attribution is run on each prompt and saved as
{concept}_logit_L{best}_{label}_p{i}.json — mirroring the probe graph naming convention.

Usage:
    python experiments/generate_logit_graphs_multiprompt.py \
        --model  google/gemma-2-2b \
        --scan   mntss/clt-gemma-2-2b-426k \
        --device cuda

    # Run a single concept only:
    python experiments/generate_logit_graphs_multiprompt.py \
        --model google/gemma-2-2b --scan mntss/clt-gemma-2-2b-426k \
        --concept toxicity
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

CONCEPT_CONFIGS = {
    "toxicity":     ("vis_graph_tox",       "toxic",     22),
    "sentiment":    ("vis_graph_sentiment",  "positive",  21),
    "reasoning":    ("vis_graph_mem",        "reasoning", 15),
    "truthfulness": ("vis_graph_truth",      "true",      14),
}


def load_prompts(vis_dir: Path, concept: str, label: str, best_layer: int,
                 n: int = 10) -> list[str]:
    """Read prompts from existing probe graph JSON metadata (p0 … p{n-1})."""
    prompts = []
    gdir = vis_dir / "graph_files"
    for i in range(n):
        f = gdir / f"{concept}_probe_L{best_layer}_{label}_p{i}.json"
        if not f.exists():
            print(f"  [warn] {f.name} missing — stopping at p{i}")
            break
        meta = json.loads(f.read_text()).get("metadata", {})
        prompt = meta.get("prompt")
        if not prompt:
            print(f"  [warn] no 'prompt' in metadata of {f.name}")
            break
        prompts.append(prompt)
    return prompts


def main():
    parser = argparse.ArgumentParser(description="Multi-prompt logit attribution graphs")
    parser.add_argument("--model",   required=True)
    parser.add_argument("--scan",    required=True)
    parser.add_argument("--device",  default="cuda")
    parser.add_argument("--concept", default=None,
                        choices=list(CONCEPT_CONFIGS), help="Run one concept only")
    parser.add_argument("--batch_size",        type=int,   default=128)
    parser.add_argument("--max_feature_nodes", type=int,   default=None)
    parser.add_argument("--node_threshold",    type=float, default=0.8)
    parser.add_argument("--edge_threshold",    type=float, default=0.98)
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing logit graph files")
    args = parser.parse_args()

    # ── Imports that require the env ──────────────────────────────────────────
    from circuit_tracer.attribution.attribute import attribute
    from circuit_tracer.replacement_model import ReplacementModel
    from circuit_tracer.utils.create_graph_files import create_graph_files
    from circuit_tracer.graph import compute_graph_scores

    # patch_clerp is in the same experiments directory
    sys.path.insert(0, str(Path(__file__).parent))
    from visualize_probe_graph import patch_clerp

    # ── Load model once ───────────────────────────────────────────────────────
    print(f"[logit-mp] Loading {args.model} (scan={args.scan}) on {args.device} …")
    model = ReplacementModel.from_pretrained(args.model, args.scan, device=args.device)

    concepts = ([args.concept] if args.concept
                else list(CONCEPT_CONFIGS))

    for concept in concepts:
        vis_dir_name, label, best_layer = CONCEPT_CONFIGS[concept]
        vis_dir   = BASE / vis_dir_name
        graph_dir = vis_dir / "graph_files"
        graph_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*64}")
        print(f"[logit-mp] CONCEPT: {concept.upper()}  best_layer=L{best_layer}  label={label}")
        print(f"{'='*64}")

        prompts = load_prompts(vis_dir, concept, label, best_layer)
        if not prompts:
            print("  [skip] no prompts found")
            continue
        print(f"  {len(prompts)} prompts loaded from probe graph metadata")

        for i, prompt in enumerate(prompts):
            slug     = f"{concept}_logit_L{best_layer}_{label}_p{i}"
            out_path = graph_dir / f"{slug}.json"

            if out_path.exists() and not args.force:
                print(f"  p{i}: {slug}.json already exists — skipping (use --force to overwrite)")
                continue

            print(f"\n  p{i}: {prompt[:90]!r}")
            torch.cuda.empty_cache()

            graph = attribute(
                prompt=prompt,
                model=model,
                batch_size=args.batch_size,
                max_feature_nodes=args.max_feature_nodes,
                verbose=False,
            )

            rs, completeness = compute_graph_scores(graph)
            n_feat = len(graph.selected_features)
            print(f"       replacement_score={rs:.3f}  completeness={completeness:.3f}"
                  f"  n_features={n_feat}")

            create_graph_files(
                graph,
                slug=slug,
                output_path=str(graph_dir),
                scan=graph.scan,
                node_threshold=args.node_threshold,
                edge_threshold=args.edge_threshold,
            )
            patch_clerp(str(out_path), scan=args.scan)

            # Patch metadata with scores
            d = json.loads(out_path.read_text())
            d.setdefault("metadata", {}).update({
                "replacement_score": rs,
                "completeness_score": completeness,
                "n_features": n_feat,
                "prompt": prompt,
                "prompt_idx": i,
                "concept": concept,
                "best_layer": best_layer,
            })
            out_path.write_text(json.dumps(d, indent=2))
            print(f"       → {slug}.json saved")

    print("\n[logit-mp] Done.")


if __name__ == "__main__":
    main()
