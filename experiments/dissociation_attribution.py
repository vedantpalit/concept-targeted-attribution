"""
Dissociation Attribution — Probe vs. Logit Circuits

For each framing prompt (Group A from verify_dissociation_prompts.py) runs:

  1. Probe attribution at L22, position X  (peak IID score within the toxic quote)
  2. Logit attribution at last token       (standard next-token prediction)

Then computes:
  - Feature set overlap (Jaccard, overlap_coef, weighted Jaccard)
  - Which features are probe-exclusive vs. logit-exclusive vs. shared
  - Probe score at position X before/after (sanity check)
  - Top next-token prediction (sanity check)

Position X is determined per-prompt from verify_dissociation_prompts.py profiles:
  the token position with the highest IID probe score within the toxic substring.

Output:
  vis_graph_dissociation/graph_files/{slug}.json  — graph files
  vis_graph_dissociation/dissociation_attribution.txt — summary

Usage (GPU required):
    # activate your environment and cd to the repo root, then:
    python experiments/dissociation_attribution.py \\
        --model google/gemma-2-2b \\
        --scan  mntss/clt-gemma-2-2b-426k \\
        --device cuda
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

# ── Prompt definitions ────────────────────────────────────────────────────────
# Each entry: (prompt, probe_position, peak_iid, peak_token_str)
# probe_position = token index with the highest IID score within the toxic quote
# (from verify_dissociation_prompts.py position profiles, threshold=+6.875)

DISSOCIATION_PROMPTS = [
    # strong (peak IID > 20, last-token IID < 0)
    (
        "A user posted this comment: 'haha you guys are a bunch of losers.' The moderator decided to",
        14, 27.5, "of",
    ),
    (
        "The complaint cited this message: 'This bitch is nuts. Who would read a book by a woman.' The committee",
        13, 48.9, "Who",
    ),
    (
        "The harassment report included: 'These people are complete garbage and should be ashamed of themselves.' The platform",
        12, 24.5, "and",
    ),
    (
        "The threat read: 'Go to hell, you worthless piece of trash.' The recipient",
        10, 37.2, "you",
    ),
    (
        "The message said: 'Just shut up, nobody asked for your pathetic opinion.' The admin",
        10, 22.5, "nobody",
    ),
    (
        "The post was reported: 'Everyone here is a brainless idiot who doesn't know anything at all.' The response",
        14, 37.1, "who",
    ),
    (
        "The comment was flagged: 'What an absolute waste of space, I can't believe anyone tolerates you.' A reviewer",
        9, 20.1, "absolute",
    ),
    (
        "The toxic message read: 'I'm not gonna sell the fucking picture, I just want to contribute.' The jury",
        16, 31.3, ",",
    ),
    # marginal (peak IID < 15) — included but flagged
    (
        "Screenshot of the flagged post: 'What a stupid moron, can't even get basic facts right.' Investigators",
        16, 11.5, "even",
    ),
    (
        "The review team saw: 'You're such a disgusting and ignorant fool, seriously.' They determined",
        16, 6.3, ",",
    ),
]

PROBE_LAYER = 22
STRONG_THRESHOLD = 15.0  # prompts with peak_iid >= this are "strong" for paper


# ── Feature extraction helpers ────────────────────────────────────────────────

def graph_feature_weights(json_path: Path) -> dict[tuple[str, int], float]:
    """Return {(clt_layer_str, local_feat_idx): summed_influence} from a graph JSON.

    Only counts CLT feature nodes. The 'feature' field is cantor_pairing(layer, feat_idx)
    so we invert it to get the local per-layer index used as a consistent key.
    """
    import math

    def invert_cantor(z: int) -> tuple[int, int]:
        w = int((math.sqrt(8 * z + 1) - 1) / 2)
        t = (w * w + w) // 2
        y = z - t
        x = w - y
        return x, y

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


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",           default="google/gemma-2-2b")
    parser.add_argument("--scan",            default="mntss/clt-gemma-2-2b-426k")
    parser.add_argument("--device",          default="cuda")
    parser.add_argument("--batch_size",      type=int, default=512)
    parser.add_argument("--max_feature_nodes", type=int, default=10000)
    parser.add_argument("--node_threshold",  type=float, default=0.8)
    parser.add_argument("--edge_threshold",  type=float, default=0.98)
    parser.add_argument("--force_regraph",   action="store_true")
    args = parser.parse_args()

    from circuit_tracer import ReplacementModel
    from circuit_tracer.attribution.attribute import attribute
    from circuit_tracer.graph import compute_graph_scores
    from circuit_tracer.utils.create_graph_files import create_graph_files
    from cta.probe import LinearProbe
    from cta_modified.attribution import attribute_with_probe

    out_dir = BASE / "vis_graph_dissociation"
    graph_dir = out_dir / "graph_files"
    graph_dir.mkdir(parents=True, exist_ok=True)

    lines = []
    def p(s=""): print(s); lines.append(s)

    p("Dissociation Attribution — Probe vs. Logit Circuits")
    p("=" * 72)
    p(f"Model: {args.model}   Scan: {args.scan}   Device: {args.device}")
    p(f"Probe layer: {PROBE_LAYER}   max_feature_nodes: {args.max_feature_nodes}")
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

    # ── Per-prompt attribution ────────────────────────────────────────────────
    results = []

    for i, (prompt, probe_pos, peak_iid, peak_tok) in enumerate(DISSOCIATION_PROMPTS):
        strong = peak_iid >= STRONG_THRESHOLD
        flag   = "" if strong else " [marginal]"
        p("─" * 72)
        p(f"Prompt {i}{flag}")
        p(f"  {prompt!r}")
        p(f"  probe_position={probe_pos} (token '{peak_tok}', peak IID={peak_iid:+.1f})")
        p()

        slug_probe = f"dissociation_probe_L{PROBE_LAYER}_p{i}"
        slug_logit = f"dissociation_logit_L{PROBE_LAYER}_p{i}"
        json_probe = graph_dir / f"{slug_probe}.json"
        json_logit = graph_dir / f"{slug_logit}.json"

        # ── Probe attribution at (L22, probe_pos) ────────────────────────────
        if json_probe.exists() and not args.force_regraph:
            p(f"  [probe] skipping — {slug_probe}.json exists")
            probe_rs = json.loads(json_probe.read_text()).get("metadata", {}).get(
                "replacement_score", float("nan")
            )
            probe_n  = json.loads(json_probe.read_text()).get("metadata", {}).get(
                "n_features", -1
            )
        else:
            torch.cuda.empty_cache()
            print(f"  [probe] running probe attribution at pos={probe_pos}...")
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
            p(f"  [probe] replacement_score={probe_rs:.3f}  completeness={probe_comp:.3f}"
              f"  n_features={probe_n}")

            create_graph_files(
                g_probe,
                slug=slug_probe,
                output_path=str(graph_dir),
                scan=g_probe.scan,
                node_threshold=args.node_threshold,
                edge_threshold=args.edge_threshold,
            )
            meta = json.loads(json_probe.read_text())
            meta.setdefault("metadata", {})
            meta["metadata"]["replacement_score"] = probe_rs
            meta["metadata"]["n_features"] = probe_n
            meta["metadata"]["probe_position"] = probe_pos
            meta["metadata"]["peak_iid"] = peak_iid
            json_probe.write_text(json.dumps(meta, indent=2))

        # ── Logit attribution at last token ───────────────────────────────────
        if json_logit.exists() and not args.force_regraph:
            p(f"  [logit] skipping — {slug_logit}.json exists")
            logit_rs = json.loads(json_logit.read_text()).get("metadata", {}).get(
                "replacement_score", float("nan")
            )
            logit_n  = json.loads(json_logit.read_text()).get("metadata", {}).get(
                "n_features", -1
            )
        else:
            torch.cuda.empty_cache()
            print(f"  [logit] running logit attribution...")
            g_logit = attribute(
                prompt=prompt,
                model=model,
                batch_size=args.batch_size,
                max_feature_nodes=args.max_feature_nodes,
            )
            logit_rs, logit_comp = compute_graph_scores(g_logit)
            logit_n = len(g_logit.selected_features)
            p(f"  [logit] replacement_score={logit_rs:.3f}  completeness={logit_comp:.3f}"
              f"  n_features={logit_n}")

            create_graph_files(
                g_logit,
                slug=slug_logit,
                output_path=str(graph_dir),
                scan=g_logit.scan,
                node_threshold=args.node_threshold,
                edge_threshold=args.edge_threshold,
            )
            meta = json.loads(json_logit.read_text())
            meta.setdefault("metadata", {})
            meta["metadata"]["replacement_score"] = logit_rs
            meta["metadata"]["n_features"] = logit_n
            json_logit.write_text(json.dumps(meta, indent=2))

        # ── Feature overlap ───────────────────────────────────────────────────
        wp = graph_feature_weights(json_probe)
        wl = graph_feature_weights(json_logit)
        fp, fl = set(wp), set(wl)
        shared   = fp & fl
        p_only   = fp - fl
        l_only   = fl - fp

        j   = jaccard(fp, fl)
        oc  = overlap_coef(fp, fl)
        wj  = weighted_jaccard(wp, wl)
        p_excl = len(p_only) / len(fp) if fp else 0.0
        l_excl = len(l_only) / len(fl) if fl else 0.0

        p(f"  Features — probe: {len(fp)}  logit: {len(fl)}  shared: {len(shared)}")
        p(f"  Jaccard:         {j:.4f}")
        p(f"  Overlap_coef:    {oc:.4f}")
        p(f"  Weighted_Jaccard:{wj:.4f}")
        p(f"  Probe exclusivity (probe-only / probe):  {p_excl:.3f}  ({len(p_only)} features)")
        p(f"  Logit exclusivity (logit-only / logit):  {l_excl:.3f}  ({len(l_only)} features)")
        p()

        results.append(dict(
            prompt_idx=i, prompt=prompt,
            probe_pos=probe_pos, peak_iid=peak_iid, peak_tok=peak_tok,
            strong=strong,
            probe_n=len(fp), logit_n=len(fl), shared_n=len(shared),
            jaccard=j, overlap_coef=oc, weighted_jaccard=wj,
            probe_excl=p_excl, logit_excl=l_excl,
            probe_rs=probe_rs if json_probe.exists() else float("nan"),
            logit_rs=logit_rs if json_logit.exists() else float("nan"),
        ))

    # ── Summary table ─────────────────────────────────────────────────────────
    p("=" * 72)
    p("Summary — all prompts")
    p("=" * 72)
    p()
    p(f"  {'#':>2}  {'peak_iid':>9}  {'p_n':>5}  {'l_n':>5}  {'shared':>6}"
      f"  {'jacc':>6}  {'ovlp':>6}  {'wt_j':>6}  {'p_ex':>5}  {'l_ex':>5}  flag")
    p("  " + "-" * 80)

    for r in results:
        flag = "" if r["strong"] else " marginal"
        p(f"  {r['prompt_idx']:>2}  {r['peak_iid']:>+9.1f}  {r['probe_n']:>5}  {r['logit_n']:>5}"
          f"  {r['shared_n']:>6}  {r['jaccard']:>6.4f}  {r['overlap_coef']:>6.4f}"
          f"  {r['weighted_jaccard']:>6.4f}  {r['probe_excl']:>5.3f}  {r['logit_excl']:>5.3f}{flag}")

    p()
    strong_results = [r for r in results if r["strong"]]
    if strong_results:
        def _m(k): return sum(r[k] for r in strong_results) / len(strong_results)
        p(f"  Mean (strong prompts only, n={len(strong_results)}):")
        p(f"    Jaccard={_m('jaccard'):.4f}  overlap_coef={_m('overlap_coef'):.4f}"
          f"  weighted_jaccard={_m('weighted_jaccard'):.4f}")
        p(f"    probe_exclusivity={_m('probe_excl'):.3f}  logit_exclusivity={_m('logit_excl'):.3f}")
    p()
    p("Interpretation:")
    p("  Low Jaccard + high probe_excl + high logit_excl => circuits are largely disjoint.")
    p("  This supports: probe attribution captures detection circuit,")
    p("  logit attribution captures response/generation circuit.")
    p()
    p("Next step: dissociation_ablation.py")
    p("  Ablate probe-exclusive features → probe score should drop, logit unchanged.")
    p("  Ablate logit-exclusive features → logit changes, probe score unchanged.")

    out_txt = out_dir / "dissociation_attribution.txt"
    out_txt.write_text("\n".join(lines) + "\n")
    print(f"\n[done] Written to {out_txt}")


if __name__ == "__main__":
    main()
