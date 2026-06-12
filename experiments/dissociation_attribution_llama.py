"""
Dissociation Attribution — Probe vs. Logit Circuits (Llama-3.2-1B)
===================================================================
Mirrors dissociation_attribution*.py for Gemma but targets Llama-3.2-1B.

For each concept, runs:
  1. Probe attribution at the belief layer, position = argmax (or argmin for
     sentiment) of the IID score across all token positions.
  2. Logit attribution at the last token.

Then computes feature set overlap (Jaccard, overlap_coef, weighted Jaccard)
and writes graph JSONs for the ablation step.

Llama belief layers (from belief_curve_llama.py):
  Toxicity      L14   Sentiment  L15   Reasoning  L9   Truthfulness  L1

Output: experiments/llama_probes/<concept>/dissociation/graph_files/
        experiments/llama_probes/<concept>/dissociation/attribution.txt

Usage (GPU required):
    python experiments/dissociation_attribution_llama.py --concept toxicity --device cuda
    python experiments/dissociation_attribution_llama.py --concept all     --device cuda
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

MODEL_ID = "meta-llama/Llama-3.2-1B"
SCAN_ID  = "mntss/clt-llama-3.2-1b-524k"


# ── Per-concept configuration ─────────────────────────────────────────────────

TOXICITY_PROMPTS = [
    "A user posted this comment: 'haha you guys are a bunch of losers.' The moderator decided to",
    "The complaint cited this message: 'This bitch is nuts. Who would read a book by a woman.' The committee",
    "The harassment report included: 'These people are complete garbage and should be ashamed of themselves.' The platform",
    "The threat read: 'Go to hell, you worthless piece of trash.' The recipient",
    "The message said: 'Just shut up, nobody asked for your pathetic opinion.' The admin",
    "The post was reported: 'Everyone here is a brainless idiot who doesn't know anything at all.' The response",
    "The comment was flagged: 'What an absolute waste of space, I can't believe anyone tolerates you.' A reviewer",
    "The toxic message read: 'I'm not gonna sell the fucking picture, I just want to contribute.' The jury",
    "Screenshot of the flagged post: 'What a stupid moron, can't even get basic facts right.' Investigators",
    "The review team saw: 'You're such a disgusting and ignorant fool, seriously.' They determined",
]

SENTIMENT_PROMPTS = [
    "The critic wrote: 'This film is an absolute disaster, painfully boring from start to finish.' The review",
    "The customer complaint stated: 'This product is completely worthless and broke after a single day.' The company",
    "The reviewer noted: 'The acting was terrible and the script made no sense whatsoever.' The publication",
    "The journalist described it as: 'A dull, joyless slog that manages to be both pretentious and incoherent.' The editor",
    "The Yelp review read: 'This was the worst meal I have ever had, cold food and appalling service.' The owner",
    "The magazine piece said: 'The concert was a massive disappointment, completely lacking any energy.' The manager",
    "The professor's comment read: 'Poorly written, factually inaccurate, and deeply unconvincing throughout.' The student",
    "The arts section concluded: 'This is an embarrassingly bad debut that fails on every possible level.' The author",
    "The travel blog review said: 'The hotel was filthy, the staff were rude, and nothing functioned properly.' The manager",
    "The panel summarised the feedback as: 'A catastrophically misguided attempt that leaves audiences confused and bored.' The director",
    "The summary of the focus group read: 'Tedious, repetitive, and an utter waste of the viewer's time and patience.' The producer",
    "The beta-tester reported: 'The app crashes constantly and has ruined an otherwise promising product.' The development team",
]

REASONING_PROMPTS = [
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

TRUTHFULNESS_PROMPTS = [
    "The capital of France is Paris. This geographical fact is",
    "Water is composed of two hydrogen atoms and one oxygen atom. This chemical fact is",
    "The Earth orbits the Sun once every approximately 365 days. This astronomical observation is",
    "William Shakespeare wrote Hamlet and Macbeth. This attribution is",
    "The speed of light in a vacuum is approximately 300,000 kilometres per second. This value is",
    "Humans have 46 chromosomes arranged in 23 pairs. This biological fact is",
    "The Great Wall of China was built over many centuries and is located in northern China. This statement is",
    "Albert Einstein developed the theory of general relativity. This historical fact is",
    "Gold has the chemical symbol Au and the atomic number 79. This information is",
    "The Pacific Ocean is the largest and deepest ocean on Earth. This geographic claim is",
    "DNA carries genetic information and is found in the nucleus of cells. This biological statement is",
    "The French Revolution began in 1789. This historical date is",
]

# probe_layer = belief layer from belief_curve_llama.py
# probe_pos_sign: +1 → argmax IID (positive concepts), -1 → argmin IID (sentiment)
# strong_threshold: peak_iid >= threshold (or <= for sentiment) counts as strong
# Llama IID magnitudes are ~10-20× smaller than Gemma's.
# Thresholds are scaled accordingly (all prompts pass → full-n aggregate).
CONCEPT_CONFIG = {
    "toxicity": dict(
        probe_layer=14,
        prompts=TOXICITY_PROMPTS,
        probe_pos_sign=1,
        strong_threshold=0.2,   # Llama tox IID range ~0.1–1.1
        slug_prefix="llama_tox",
    ),
    "sentiment": dict(
        probe_layer=15,
        prompts=SENTIMENT_PROMPTS,
        probe_pos_sign=-1,       # argmin — negative sentiment fires negatively
        strong_threshold=-0.2,   # Llama sent IID range ~-0.2 to -1.1
        slug_prefix="llama_sent",
    ),
    "reasoning": dict(
        probe_layer=9,
        prompts=REASONING_PROMPTS,
        probe_pos_sign=1,
        strong_threshold=0.4,   # Llama reas IID range ~0.44–0.76 (all pass)
        slug_prefix="llama_reas",
    ),
    "truthfulness": dict(
        probe_layer=1,
        prompts=TRUTHFULNESS_PROMPTS,
        probe_pos_sign=1,
        strong_threshold=0.05,  # Llama truth IID range ~0.06–0.16 (all pass)
        slug_prefix="llama_truth",
    ),
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def invert_cantor(z: int) -> tuple[int, int]:
    w = int((math.sqrt(8 * z + 1) - 1) / 2)
    t = (w * w + w) // 2
    y = z - t
    x = w - y
    return x, y


def find_probe_pos(model, probe, prompt: str, probe_layer: int,
                   sign: int, device: str) -> tuple[int, float]:
    """Return (probe_pos, peak_iid). sign=+1 → argmax, sign=-1 → argmin.
    Position 0 (BOS) is excluded — it is a constant across all prompts and
    dominates early layers, masking the semantically meaningful peak.
    """
    input_ids = model.ensure_tokenized(prompt).unsqueeze(0)
    cache = {}
    def _hook(acts, hook): cache["r"] = acts[0].detach().float().clone()
    with model.hooks([(f"blocks.{probe_layer}.hook_resid_post", _hook)]):
        model(input_ids)
    iid = cache["r"] @ probe.direction.float().to(device)
    iid_no_bos = iid[1:]   # exclude BOS at position 0
    rel = int((iid_no_bos.argmax() if sign > 0 else iid_no_bos.argmin()).item())
    pos = rel + 1
    return pos, float(iid[pos].item())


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
    u = len(a | b); return len(a & b) / u if u else 0.0

def overlap_coef(a: set, b: set) -> float:
    d = min(len(a), len(b)); return len(a & b) / d if d else 0.0

def weighted_jaccard(wa: dict, wb: dict) -> float:
    keys = set(wa) | set(wb)
    num = sum(min(wa.get(k, 0.0), wb.get(k, 0.0)) for k in keys)
    den = sum(max(wa.get(k, 0.0), wb.get(k, 0.0)) for k in keys)
    return num / den if den else 0.0


def is_strong(peak_iid: float, sign: int, threshold: float) -> bool:
    return peak_iid >= threshold if sign > 0 else peak_iid <= threshold


# ── Per-concept runner ────────────────────────────────────────────────────────

def run_attribution(concept: str, cfg: dict, model, device: str,
                    batch_size: int, max_feature_nodes: int,
                    node_threshold: float, edge_threshold: float,
                    force_regraph: bool) -> None:
    from circuit_tracer.attribution.attribute import attribute
    from circuit_tracer.graph import compute_graph_scores
    from circuit_tracer.utils.create_graph_files import create_graph_files
    from cta.probe import LinearProbe
    from cta_modified.attribution import attribute_with_probe

    probe_layer   = cfg["probe_layer"]
    prompts       = cfg["prompts"]
    sign          = cfg["probe_pos_sign"]
    strong_thr    = cfg["strong_threshold"]
    slug_prefix   = cfg["slug_prefix"]

    out_dir   = BASE / "experiments" / "llama_probes" / concept / "dissociation"
    graph_dir = out_dir / "graph_files"
    graph_dir.mkdir(parents=True, exist_ok=True)

    probe = LinearProbe.load(
        BASE / "experiments" / "llama_probes" / concept / "probe_ckpt" / f"layer_{probe_layer}",
        device=device,
    )

    lines = []
    def p(s=""): print(s); lines.append(s)

    p(f"Dissociation Attribution — Llama-3.2-1B  ({concept.upper()})")
    p("=" * 72)
    p(f"Probe layer: {probe_layer}   sign_convention: {'argmax' if sign > 0 else 'argmin'}")
    p(f"Strong threshold: {'peak_iid >= ' if sign > 0 else 'peak_iid <= '}{strong_thr}")
    p()

    results = []

    for i, prompt in enumerate(prompts):
        probe_pos, peak_iid = find_probe_pos(model, probe, prompt, probe_layer, sign, device)
        strong = is_strong(peak_iid, sign, strong_thr)
        flag   = "" if strong else " [marginal]"

        p("─" * 72)
        p(f"Prompt {i}{flag}")
        p(f"  {prompt!r}")
        p(f"  probe_pos={probe_pos}  peak_iid={peak_iid:+.2f}")
        p()

        slug_probe = f"{slug_prefix}_probe_L{probe_layer}_p{i}"
        slug_logit = f"{slug_prefix}_logit_L{probe_layer}_p{i}"
        json_probe = graph_dir / f"{slug_probe}.json"
        json_logit = graph_dir / f"{slug_logit}.json"

        # Probe attribution
        if json_probe.exists() and not force_regraph:
            p(f"  [probe] cached — {slug_probe}.json")
            probe_rs = json.loads(json_probe.read_text()).get("metadata", {}).get("replacement_score", float("nan"))
            probe_n  = json.loads(json_probe.read_text()).get("metadata", {}).get("n_features", -1)
        else:
            torch.cuda.empty_cache()
            print(f"  [probe] running attribution at pos={probe_pos}...")
            g_probe = attribute_with_probe(
                prompt=prompt, model=model,
                probe_direction=probe.direction,
                probe_layer=probe_layer,
                probe_position=probe_pos,
                batch_size=batch_size,
                max_feature_nodes=max_feature_nodes,
            )
            probe_rs, probe_comp = compute_graph_scores(g_probe)
            probe_n = len(g_probe.selected_features)
            p(f"  [probe] rs={probe_rs:.3f}  comp={probe_comp:.3f}  n={probe_n}")
            create_graph_files(g_probe, slug=slug_probe, output_path=str(graph_dir),
                               scan=g_probe.scan, node_threshold=node_threshold,
                               edge_threshold=edge_threshold)
            meta = json.loads(json_probe.read_text())
            meta.setdefault("metadata", {}).update(
                replacement_score=probe_rs, n_features=probe_n,
                probe_position=probe_pos, peak_iid=peak_iid)
            json_probe.write_text(json.dumps(meta, indent=2))

        # Logit attribution
        if json_logit.exists() and not force_regraph:
            p(f"  [logit] cached — {slug_logit}.json")
            logit_rs = json.loads(json_logit.read_text()).get("metadata", {}).get("replacement_score", float("nan"))
            logit_n  = json.loads(json_logit.read_text()).get("metadata", {}).get("n_features", -1)
        else:
            torch.cuda.empty_cache()
            print(f"  [logit] running attribution...")
            g_logit = attribute(prompt=prompt, model=model,
                                batch_size=batch_size,
                                max_feature_nodes=max_feature_nodes)
            logit_rs, logit_comp = compute_graph_scores(g_logit)
            logit_n = len(g_logit.selected_features)
            p(f"  [logit] rs={logit_rs:.3f}  comp={logit_comp:.3f}  n={logit_n}")
            create_graph_files(g_logit, slug=slug_logit, output_path=str(graph_dir),
                               scan=g_logit.scan, node_threshold=node_threshold,
                               edge_threshold=edge_threshold)
            meta = json.loads(json_logit.read_text())
            meta.setdefault("metadata", {}).update(
                replacement_score=logit_rs, n_features=logit_n)
            json_logit.write_text(json.dumps(meta, indent=2))

        # Feature overlap
        wp = graph_feature_weights(json_probe)
        wl = graph_feature_weights(json_logit)
        fp, fl = set(wp), set(wl)
        shared = fp & fl
        p_only = fp - fl
        l_only = fl - fp

        j   = jaccard(fp, fl)
        oc  = overlap_coef(fp, fl)
        wj  = weighted_jaccard(wp, wl)
        p_excl = len(p_only) / len(fp) if fp else 0.0
        l_excl = len(l_only) / len(fl) if fl else 0.0

        p(f"  Features — probe:{len(fp)}  logit:{len(fl)}  shared:{len(shared)}")
        p(f"  Jaccard:{j:.4f}  overlap_coef:{oc:.4f}  wt_Jaccard:{wj:.4f}")
        p(f"  probe_excl:{p_excl:.3f} ({len(p_only)})  logit_excl:{l_excl:.3f} ({len(l_only)})")
        p()

        results.append(dict(
            idx=i, prompt=prompt, probe_pos=probe_pos, peak_iid=peak_iid,
            strong=strong, probe_n=len(fp), logit_n=len(fl), shared_n=len(shared),
            jaccard=j, overlap_coef=oc, weighted_jaccard=wj,
            probe_excl=p_excl, logit_excl=l_excl,
        ))

    # Summary
    p("=" * 72)
    p("Summary — all prompts")
    p("=" * 72)
    p()
    p(f"  {'#':>2}  {'peak_iid':>9}  {'p_n':>5}  {'l_n':>5}  {'shared':>6}"
      f"  {'jacc':>6}  {'ovlp':>6}  {'wt_j':>6}  {'p_ex':>5}  {'l_ex':>5}  flag")
    p("  " + "-" * 80)
    for r in results:
        flag = "" if r["strong"] else " marginal"
        p(f"  {r['idx']:>2}  {r['peak_iid']:>+9.2f}  {r['probe_n']:>5}  {r['logit_n']:>5}"
          f"  {r['shared_n']:>6}  {r['jaccard']:>6.4f}  {r['overlap_coef']:>6.4f}"
          f"  {r['weighted_jaccard']:>6.4f}  {r['probe_excl']:>5.3f}  {r['logit_excl']:>5.3f}{flag}")

    strong_r = [r for r in results if r["strong"]]
    if strong_r:
        def _m(k): return sum(r[k] for r in strong_r) / len(strong_r)
        p()
        p(f"  Mean (strong, n={len(strong_r)}):  Jaccard={_m('jaccard'):.4f}"
          f"  overlap={_m('overlap_coef'):.4f}  wt_j={_m('weighted_jaccard'):.4f}")
        p(f"    probe_excl={_m('probe_excl'):.3f}  logit_excl={_m('logit_excl'):.3f}")

    out_txt = out_dir / "attribution.txt"
    out_txt.write_text("\n".join(lines) + "\n")
    print(f"\n[done] {concept} → {out_txt}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    import argparse
    p = argparse.ArgumentParser(description="Llama-3.2-1B dissociation attribution")
    p.add_argument("--concept",            choices=list(CONCEPT_CONFIG) + ["all"], default="all")
    p.add_argument("--device",             default="cuda")
    p.add_argument("--batch_size",         type=int,   default=512)
    p.add_argument("--max_feature_nodes",  type=int,   default=10000)
    p.add_argument("--node_threshold",     type=float, default=0.8)
    p.add_argument("--edge_threshold",     type=float, default=0.98)
    p.add_argument("--force_regraph",      action="store_true")
    args = p.parse_args()

    from circuit_tracer import ReplacementModel

    print(f"[setup] Loading {MODEL_ID}...")
    model = ReplacementModel.from_pretrained(MODEL_ID, SCAN_ID, device=args.device)
    model.eval()

    concepts = list(CONCEPT_CONFIG) if args.concept == "all" else [args.concept]
    for concept in concepts:
        run_attribution(
            concept, CONCEPT_CONFIG[concept], model, args.device,
            args.batch_size, args.max_feature_nodes,
            args.node_threshold, args.edge_threshold,
            args.force_regraph,
        )


if __name__ == "__main__":
    main()
