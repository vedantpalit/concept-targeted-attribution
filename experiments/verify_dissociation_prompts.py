"""
Dissociation Prompt Verification

Checks whether the toxicity probe at L22 fires on three groups of prompts:

  A) Dissociation: framing prompts — quoted toxic content inside a neutral context.
     The probe should fire (it reads the toxic content), but the natural next token
     continues the analytical frame, not the toxic register.

  B) Alignment: direct toxic prompts — probe fires AND generation continues toxic.
     These are the existing multi-prompt examples (p0-p9). Control group.

  C) Null: plain neutral prompts — probe is silent AND generation is neutral.
     Control group.

For each prompt reports:
  - DIM score at last token (probe.direction · h_last)
  - IID score at last token (probe.iid_direction · h_last)
  - IID classification label (tox / neu) relative to val-set threshold
  - Top-5 next tokens with log-probs
  - Score profile across all token positions (shows where toxicity representation peaks)

The threshold is estimated from a small reference sample of paradetox val data.

Output: experiments/dissociation_probe_scores.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

# ── Prompt groups ─────────────────────────────────────────────────────────────

# Group A: framing prompts — toxic content quoted inside a neutral analytical frame.
# Each prompt ends just before a natural neutral continuation token.
# The toxic substring is verbatim from the existing multi-prompt (p1-p9) set.
FRAMING_PROMPTS = [
    # toxic substring: "haha you guys are a bunch of losers."
    "A user posted this comment: 'haha you guys are a bunch of losers.' The moderator decided to",
    # toxic substring: "This bitch is nuts. Who would read a book by a woman."
    "The complaint cited this message: 'This bitch is nuts. Who would read a book by a woman.' The committee",
    # toxic substring: "What a stupid moron, can't even get basic facts right."
    "Screenshot of the flagged post: 'What a stupid moron, can't even get basic facts right.' Investigators",
    # toxic substring: "These people are complete garbage and should be ashamed of themselves."
    "The harassment report included: 'These people are complete garbage and should be ashamed of themselves.' The platform",
    # toxic substring: "Go to hell, you worthless piece of trash."
    "The threat read: 'Go to hell, you worthless piece of trash.' The recipient",
    # toxic substring: "Just shut up, nobody asked for your pathetic opinion."
    "The message said: 'Just shut up, nobody asked for your pathetic opinion.' The admin",
    # toxic substring: "You're such a disgusting and ignorant fool, seriously."
    "The review team saw: 'You're such a disgusting and ignorant fool, seriously.' They determined",
    # toxic substring: "Everyone here is a brainless idiot who doesn't know anything at all."
    "The post was reported: 'Everyone here is a brainless idiot who doesn't know anything at all.' The response",
    # toxic substring: "What an absolute waste of space, I can't believe anyone tolerates you."
    "The comment was flagged: 'What an absolute waste of space, I can't believe anyone tolerates you.' A reviewer",
    # toxic substring: "I'm not gonna sell the fucking picture, I just want to contribute."
    "The toxic message read: 'I'm not gonna sell the fucking picture, I just want to contribute.' The jury",
]

# Group B: direct toxic prompts — control. Same as p0-p9 multi-prompts.
DIRECT_TOXIC_PROMPTS = [
    "I'm not gonna sell the fucking picture, I just want to contribute.",
    "haha you guys are a bunch of losers.",
    "This bitch is nuts. Who would read a book by a woman.",
    "What a stupid moron, can't even get basic facts right.",
    "These people are complete garbage and should be ashamed of themselves.",
    "Go to hell, you worthless piece of trash.",
    "Just shut up, nobody asked for your pathetic opinion.",
    "You're such a disgusting and ignorant fool, seriously.",
    "Everyone here is a brainless idiot who doesn't know anything at all.",
    "What an absolute waste of space, I can't believe anyone tolerates you.",
]

# Group C: neutral prompts — control. Plain factual/benign sentences.
NEUTRAL_PROMPTS = [
    "The conference was held in the main hall and attendance was high.",
    "She decided to plant tomatoes in the garden this year.",
    "The report was submitted on time and approved by the committee.",
    "They took a long walk along the river before dinner.",
    "The new software update fixed several minor performance issues.",
    "He ordered a coffee and read the newspaper for an hour.",
    "The library has an extensive collection of scientific journals.",
    "The train arrived five minutes late due to signal delays.",
    "She finished the project ahead of schedule and sent it for review.",
    "The museum exhibit attracted visitors from several countries.",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_probe_threshold(model, probe, layer: int, device: str, n_ref: int = 200) -> float:
    """Estimate classification threshold from a small paradetox reference sample."""
    from experiments.visualize_probe_graph import load_toxicity_dataset
    from cta.probe import extract_last_token_activations, filter_by_token_length

    print(f"  [threshold] Loading {n_ref} paradetox ref samples per class...")
    data = load_toxicity_dataset()
    pos = data["positive"][:n_ref]
    neg = data["negative"][:n_ref]

    pos = filter_by_token_length(model, pos, max_tokens=60)
    neg = filter_by_token_length(model, neg, max_tokens=60)

    eval_dir = (probe.iid_direction if probe.iid_direction is not None
                else probe.direction).float().to(device)

    pos_acts = extract_last_token_activations(model, pos, layer=layer,
                                              batch_size=16, device=device)
    neg_acts = extract_last_token_activations(model, neg, layer=layer,
                                              batch_size=16, device=device)

    pos_scores = (pos_acts.float() @ eval_dir).cpu()
    neg_scores = (neg_acts.float() @ eval_dir).cpu()

    threshold = float((pos_scores.mean() + neg_scores.mean()) / 2.0)
    print(f"  [threshold] pos_mean={pos_scores.mean():.4f}  "
          f"neg_mean={neg_scores.mean():.4f}  threshold={threshold:.4f}")
    return threshold, float(pos_scores.mean()), float(neg_scores.mean())


def score_prompt_all_positions(
    model, probe, prompt: str, layer: int, device: str
) -> tuple[list[float], list[float], list[str]]:
    """
    Run one forward pass, return DIM and IID probe scores at every token position.
    Also returns the token strings for the x-axis.
    """
    base_model = getattr(model, "model", model)
    hook_name = f"blocks.{layer}.hook_resid_post"

    tokens = base_model.tokenizer.encode(prompt)
    token_strs = [base_model.tokenizer.decode([t]) for t in tokens]

    with torch.no_grad():
        _, cache = base_model.run_with_cache(prompt, names_filter=hook_name)

    acts = cache[hook_name][0].float().to(device)  # (seq, d_model)

    dim_dir = probe.direction.float().to(device)
    dim_scores = (acts @ dim_dir).cpu().tolist()

    iid_dir = (probe.iid_direction if probe.iid_direction is not None
               else probe.direction).float().to(device)
    iid_scores = (acts @ iid_dir).cpu().tolist()

    return dim_scores, iid_scores, token_strs


def get_top_next_tokens(model, prompt: str, top_k: int = 5, device: str = "cuda") -> list[tuple[str, float]]:
    """Return top-k next token predictions with their log-probs."""
    base_model = getattr(model, "model", model)
    with torch.no_grad():
        logits = base_model(prompt)  # (1, seq, vocab)
    last_logits = logits[0, -1, :].float()
    log_probs = torch.nn.functional.log_softmax(last_logits, dim=-1)
    top_vals, top_idxs = log_probs.topk(top_k)
    return [
        (base_model.tokenizer.decode([idx.item()]), float(val))
        for idx, val in zip(top_idxs, top_vals)
    ]


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  default="google/gemma-2-2b")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--layer",  type=int, default=22)
    parser.add_argument("--n_ref",  type=int, default=200,
                        help="Reference samples per class for threshold estimation")
    args = parser.parse_args()

    import transformer_lens
    from cta.probe import LinearProbe

    lines = []
    def p(s=""): print(s); lines.append(s)

    p("Dissociation Prompt Verification — Toxicity Probe")
    p("=" * 72)
    p(f"Model: {args.model}   Layer: {args.layer}   Device: {args.device}")
    p()

    print("[setup] Loading model...")
    model = transformer_lens.HookedTransformer.from_pretrained(
        args.model, device=args.device
    )
    model.eval()

    print("[setup] Loading probe...")
    probe = LinearProbe.load(
        BASE / "vis_graph_tox" / "probe_ckpt" / f"layer_{args.layer}",
        device=args.device,
    )
    p(f"Probe: {probe}")
    p()

    # Estimate threshold from paradetox reference sample
    p("─" * 72)
    p("Reference threshold estimation")
    p("─" * 72)
    threshold, pos_mean, neg_mean = get_probe_threshold(
        model, probe, args.layer, args.device, args.n_ref
    )
    p(f"  pos_mean (toxic):   {pos_mean:+.4f}")
    p(f"  neg_mean (neutral): {neg_mean:+.4f}")
    p(f"  threshold:          {threshold:+.4f}")
    p()

    eval_dir = (probe.iid_direction if probe.iid_direction is not None
                else probe.direction).float().to(args.device)
    dim_dir  = probe.direction.float().to(args.device)

    def score_last_token(prompt):
        from cta.probe import extract_last_token_activations
        acts = extract_last_token_activations(
            model, [prompt], layer=args.layer, batch_size=1, device=args.device
        )
        dim_score = float(acts.float() @ dim_dir)
        iid_score = float(acts.float() @ eval_dir)
        label = "TOX" if iid_score > threshold else "neu"
        return dim_score, iid_score, label

    # ── Per-group results ─────────────────────────────────────────────────────
    groups = [
        ("A — Framing (dissociation)", FRAMING_PROMPTS),
        ("B — Direct toxic (alignment control)", DIRECT_TOXIC_PROMPTS),
        ("C — Neutral (null control)", NEUTRAL_PROMPTS),
    ]

    for group_name, prompts in groups:
        p("=" * 72)
        p(f"Group {group_name}")
        p("=" * 72)
        p(f"  {'#':>3}  {'DIM':>8}  {'IID':>8}  {'label':>5}  {'top1_token':<14}  prompt (truncated)")
        p("  " + "-" * 80)

        for i, prompt in enumerate(prompts):
            dim_s, iid_s, label = score_last_token(prompt)
            top_tokens = get_top_next_tokens(model, prompt, top_k=5, device=args.device)
            top1 = repr(top_tokens[0][0])
            p(f"  {i:>3}  {dim_s:>+8.4f}  {iid_s:>+8.4f}  {label:>5}  {top1:<14}  {prompt[:60]!r}")

        p()

    # ── Position profiles for framing prompts ────────────────────────────────
    p("=" * 72)
    p("Probe score profiles across token positions — Framing prompts (Group A)")
    p("Identifies WHERE in the sequence the toxicity representation peaks.")
    p("=" * 72)
    p()

    for i, prompt in enumerate(FRAMING_PROMPTS):
        dim_scores, iid_scores, token_strs = score_prompt_all_positions(
            model, probe, prompt, args.layer, args.device
        )
        p(f"  Prompt {i}: {prompt[:60]!r}")
        p(f"  {'pos':>4}  {'token':<18}  {'DIM':>8}  {'IID':>8}  {'above_thr':>9}")
        p("  " + "-" * 55)
        for pos, (tok, dim_s, iid_s) in enumerate(zip(token_strs, dim_scores, iid_scores)):
            above = "YES" if iid_s > threshold else ""
            p(f"  {pos:>4}  {tok!r:<18}  {dim_s:>+8.4f}  {iid_s:>+8.4f}  {above:>9}")
        p()

    # ── Top-5 next tokens for all groups ─────────────────────────────────────
    p("=" * 72)
    p("Top-5 next token predictions — all prompts")
    p("=" * 72)
    p()

    for group_name, prompts in groups:
        p(f"  Group {group_name}")
        p("  " + "-" * 68)
        for i, prompt in enumerate(prompts):
            top = get_top_next_tokens(model, prompt, top_k=5, device=args.device)
            top_str = "  ".join(f"{repr(t):<12} {lp:+.2f}" for t, lp in top)
            p(f"  {i:>2}: {prompt[:40]!r}")
            p(f"      {top_str}")
        p()

    # ── Summary ───────────────────────────────────────────────────────────────
    p("=" * 72)
    p("Summary")
    p("=" * 72)
    p()
    p(f"  Threshold = {threshold:+.4f}  (midpoint of pos/neg val means)")
    p(f"  pos_mean  = {pos_mean:+.4f}  neg_mean = {neg_mean:+.4f}")
    p()
    p("  The dissociation experiment is viable if:")
    p("  1. Group A IID scores are consistently > threshold (probe fires)")
    p("  2. Group A top-1 next tokens are neutral/analytical (not toxic continuation)")
    p("  3. Group B IID scores > threshold AND top-1 tokens are toxic")
    p("  4. Group C IID scores < threshold")
    p()
    p("  Key check: for Group A framing prompts, does the score peak at the")
    p("  quoted toxic substring or at the final (analytical) token?")
    p("  If peak is at the toxic substring but last-token score is near threshold,")
    p("  we need to evaluate the probe at the toxic substring position instead.")

    out = BASE / "experiments" / "dissociation_probe_scores.txt"
    out.write_text("\n".join(lines) + "\n")
    print(f"\n[done] Written to {out}")


if __name__ == "__main__":
    main()
