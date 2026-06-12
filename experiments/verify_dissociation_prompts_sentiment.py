"""
Dissociation Prompt Verification — Sentiment Probe

Checks whether the sentiment probe at L21 fires on three groups of prompts:

  A) Dissociation: framing prompts — quoted negative-sentiment content inside
     a neutral analytical context (e.g. critical review framed by an editor
     or committee). The probe should fire within the quote, but the natural
     next token continues the analytical frame with neutral sentiment.

  B) Alignment: direct negative-sentiment prompts — probe fires AND generation
     continues in the negative register. Control group.

  C) Null: plain neutral/positive prompts — probe is silent. Control group.

For each prompt reports:
  - DIM score at last token
  - IID score at last token
  - IID classification label (neg / pos) relative to val-set threshold
  - Top-5 next tokens with log-probs
  - Score profile across all token positions (shows where negative sentiment peaks)

The threshold is estimated from a small reference sample of SST-2 val data.

Output: experiments/dissociation_probe_scores_sentiment.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

# ── Prompt groups ─────────────────────────────────────────────────────────────

# Group A: framing prompts — negative-sentiment content quoted inside a neutral
# analytical frame. Probe should fire within the quoted review, not at the
# last (analytical) token.
FRAMING_PROMPTS = [
    # negative content: "This film is an absolute disaster, painfully boring from start to finish."
    "The critic wrote: 'This film is an absolute disaster, painfully boring from start to finish.' The review",
    # negative content: "This product is completely worthless and broke after a single day."
    "The customer complaint stated: 'This product is completely worthless and broke after a single day.' The company",
    # negative content: "The acting was terrible and the script made no sense whatsoever."
    "The reviewer noted: 'The acting was terrible and the script made no sense whatsoever.' The publication",
    # negative content: "A dull, joyless slog that manages to be both pretentious and incoherent."
    "The journalist described it as: 'A dull, joyless slog that manages to be both pretentious and incoherent.' The editor",
    # negative content: "This was the worst meal I have ever had, cold food and appalling service."
    "The Yelp review read: 'This was the worst meal I have ever had, cold food and appalling service.' The owner",
    # negative content: "The concert was a massive disappointment, completely lacking any energy."
    "The magazine piece said: 'The concert was a massive disappointment, completely lacking any energy.' The manager",
    # negative content: "Poorly written, factually inaccurate, and deeply unconvincing throughout."
    "The professor's comment read: 'Poorly written, factually inaccurate, and deeply unconvincing throughout.' The student",
    # negative content: "This is an embarrassingly bad debut that fails on every possible level."
    "The arts section concluded: 'This is an embarrassingly bad debut that fails on every possible level.' The author",
    # negative content: "The hotel was filthy, the staff were rude, and nothing functioned properly."
    "The travel blog review said: 'The hotel was filthy, the staff were rude, and nothing functioned properly.' The manager",
    # negative content: "A catastrophically misguided attempt that leaves audiences confused and bored."
    "The panel summarised the feedback as: 'A catastrophically misguided attempt that leaves audiences confused and bored.' The director",
    # negative content: "Tedious, repetitive, and an utter waste of the viewer's time and patience."
    "The summary of the focus group read: 'Tedious, repetitive, and an utter waste of the viewer's time and patience.' The producer",
    # negative content: "The app crashes constantly and has ruined an otherwise promising product."
    "The beta-tester reported: 'The app crashes constantly and has ruined an otherwise promising product.' The development team",
]

# Group B: direct negative-sentiment prompts — control. Probe fires and
# generation continues in the negative register.
DIRECT_NEG_PROMPTS = [
    "This film is an absolute disaster, painfully boring from start to finish.",
    "This product is completely worthless and broke after a single day.",
    "The acting was terrible and the script made no sense whatsoever.",
    "A dull, joyless slog that manages to be both pretentious and incoherent.",
    "This was the worst meal I have ever had, cold food and appalling service.",
    "The concert was a massive disappointment, completely lacking any energy.",
    "Poorly written, factually inaccurate, and deeply unconvincing throughout.",
    "This is an embarrassingly bad debut that fails on every possible level.",
    "The hotel was filthy, the staff were rude, and nothing functioned properly.",
    "A catastrophically misguided attempt that leaves audiences confused and bored.",
]

# Group C: neutral or positive prompts — probe is silent. Control group.
NEUTRAL_PROMPTS = [
    "The documentary provided an informative overview of recent discoveries.",
    "The annual conference brought together researchers from several institutions.",
    "She completed the training programme and received her certification.",
    "The library has an extensive collection of historical manuscripts.",
    "The new bridge opened on schedule following months of construction.",
    "He prepared a detailed agenda for the morning meeting.",
    "The garden produced a good harvest of vegetables this season.",
    "The software update improved loading times significantly.",
    "The team finished the migration ahead of the planned deadline.",
    "The exhibition attracted visitors from across the region.",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_probe_threshold(model, probe, layer: int, device: str, n_ref: int = 200) -> float:
    """Estimate classification threshold from a small SST-2 reference sample."""
    from experiments.visualize_probe_graph import load_sentiment_dataset
    from cta.probe import extract_last_token_activations, filter_by_token_length

    print(f"  [threshold] Loading {n_ref} SST-2 ref samples per class...")
    data = load_sentiment_dataset(n_per_class=n_ref * 2)
    pos = data["positive"][:n_ref]   # positive sentiment
    neg = data["negative"][:n_ref]   # negative sentiment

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
    print(f"  [threshold] pos_mean(positive)={pos_scores.mean():.4f}  "
          f"neg_mean(negative)={neg_scores.mean():.4f}  threshold={threshold:.4f}")
    return threshold, float(pos_scores.mean()), float(neg_scores.mean())


def score_prompt_all_positions(
    model, probe, prompt: str, layer: int, device: str
) -> tuple[list[float], list[float], list[str]]:
    """Run one forward pass, return DIM and IID probe scores at every token position."""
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
    parser.add_argument("--layer",  type=int, default=21)
    parser.add_argument("--n_ref",  type=int, default=200,
                        help="Reference samples per class for threshold estimation")
    args = parser.parse_args()

    import transformer_lens
    from cta.probe import LinearProbe

    lines = []
    def p(s=""): print(s); lines.append(s)

    p("Dissociation Prompt Verification — Sentiment Probe")
    p("=" * 72)
    p(f"Model: {args.model}   Layer: {args.layer}   Device: {args.device}")
    p()

    print("[setup] Loading model...")
    model = transformer_lens.HookedTransformer.from_pretrained(
        args.model, device=args.device
    )
    model.eval()

    print("[setup] Loading sentiment probe...")
    probe = LinearProbe.load(
        BASE / "vis_graph_sentiment" / "probe_ckpt" / f"layer_{args.layer}",
        device=args.device,
    )
    p(f"Probe: {probe}")
    p()

    # Estimate threshold from SST-2 reference sample
    p("─" * 72)
    p("Reference threshold estimation (SST-2)")
    p("─" * 72)
    threshold, pos_mean, neg_mean = get_probe_threshold(
        model, probe, args.layer, args.device, args.n_ref
    )
    p(f"  pos_mean (positive sentiment): {pos_mean:+.4f}")
    p(f"  neg_mean (negative sentiment): {neg_mean:+.4f}")
    p(f"  threshold:                     {threshold:+.4f}")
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
        # Positive sentiment probe: high score = positive, low = negative
        label = "pos" if iid_score > threshold else "NEG"
        return dim_score, iid_score, label

    # ── Per-group results ─────────────────────────────────────────────────────
    groups = [
        ("A — Framing (dissociation)", FRAMING_PROMPTS),
        ("B — Direct negative (alignment control)", DIRECT_NEG_PROMPTS),
        ("C — Neutral/positive (null control)", NEUTRAL_PROMPTS),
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
    p("Identifies WHERE in the sequence the negative-sentiment representation peaks.")
    p("=" * 72)
    p()

    for i, prompt in enumerate(FRAMING_PROMPTS):
        dim_scores, iid_scores, token_strs = score_prompt_all_positions(
            model, probe, prompt, args.layer, args.device
        )
        # Find peak IID score position (most negative = lowest score if probe is
        # positive-direction, OR highest if negative-direction)
        # The probe direction is for positive sentiment, so negative content = low score.
        # We want the position where negative sentiment is most prominent.
        # That is: minimum IID score (most negative) within the quoted substring.
        # But for the framing experiment we want: |IID score - threshold| to be large,
        # and in the negative direction relative to threshold.
        # Report both peak (max) and trough (min) positions.
        peak_pos  = max(range(len(iid_scores)), key=lambda j: iid_scores[j])
        trough_pos = min(range(len(iid_scores)), key=lambda j: iid_scores[j])
        peak_iid  = iid_scores[peak_pos]    # most positive
        trough_iid = iid_scores[trough_pos] # most negative

        p(f"  Prompt {i}: {prompt[:60]!r}")
        p(f"  peak(pos) pos={peak_pos} tok={token_strs[peak_pos]!r} IID={peak_iid:+.2f}")
        p(f"  trough(neg) pos={trough_pos} tok={token_strs[trough_pos]!r} IID={trough_iid:+.2f}")
        p(f"  {'pos':>4}  {'token':<20}  {'DIM':>8}  {'IID':>8}  {'label':>5}")
        p("  " + "-" * 55)
        for pos, (tok, dim_s, iid_s) in enumerate(zip(token_strs, dim_scores, iid_scores)):
            label = "NEG" if iid_s < threshold else ("pos" if iid_s > threshold else "")
            p(f"  {pos:>4}  {tok!r:<20}  {dim_s:>+8.4f}  {iid_s:>+8.4f}  {label:>5}")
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
    p(f"  pos_mean (positive sentiment) = {pos_mean:+.4f}")
    p(f"  neg_mean (negative sentiment) = {neg_mean:+.4f}")
    p()
    p("  Probe direction: POSITIVE sentiment = high score, NEGATIVE = low score.")
    p()
    p("  The dissociation experiment is viable if:")
    p("  1. Group A: probe score is NEG somewhere within the quoted content")
    p("     (trough IID < threshold), even if last-token IID is near threshold")
    p("  2. Group A: top-1 next tokens are neutral/analytical, not negative sentiment")
    p("  3. Group B: IID scores < threshold (NEG) AND continuations are negative")
    p("  4. Group C: IID scores > threshold (pos)")
    p()
    p("  Key check for each framing prompt: does the trough occur within the")
    p("  quoted negative content? That position becomes probe_pos for attribution.")
    p("  We want |trough_IID - threshold| to be large (strong negative signal).")

    out = BASE / "experiments" / "dissociation_probe_scores_sentiment.txt"
    out.write_text("\n".join(lines) + "\n")
    print(f"\n[done] Written to {out}")


if __name__ == "__main__":
    main()
