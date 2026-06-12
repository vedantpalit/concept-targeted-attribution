"""
Layer-wise probe score trajectory (answers RQ2).

For a given input prompt and a trained linear probe, this module computes
how the probe score P_c(h^(L)) = W_c · h^(L) evolves across every residual-
stream layer of the model.  The output reveals *at which layer* the model
transitions from having no concept representation to a stable one, and *which
tokens* drive that transition.

Algorithm
---------
For each layer L = 0 … n_layers - 1:
  1. Extract the last-token residual stream h^(L) from ``hook_resid_post``.
  2. Compute probe score  s_L = W_c · h^(L).
  3. (Optional) Compute per-token gradient attributions at that layer:
       ∂s_L / ∂X_i  for each input embedding X_i.

The result is a ``LayerTraceResult`` dataclass containing the score trajectory
and, when ``compute_attributions=True``, a (n_layers, n_tokens) gradient matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from cta.probe import LinearProbe


@dataclass
class LayerTraceResult:
    """Output of :func:`layer_wise_trace`.

    Attributes:
        probe_scores: Shape (n_layers,) – P_c(h^(L)) at every layer.
        token_attributions: Shape (n_layers, n_tokens) – ∂P_c/∂‖X_i‖ at each layer,
            or ``None`` if ``compute_attributions=False``.
        input_tokens: Decoded token strings for the prompt.
        transition_layer: Layer index where the absolute probe score crosses its
            maximum magnitude for the first time (heuristic for RQ2).
        concept: Probe concept name.
    """

    probe_scores: torch.Tensor  # (n_layers,)
    input_tokens: list[str]
    concept: str
    token_attributions: torch.Tensor | None = None  # (n_layers, n_tokens)
    transition_layer: int | None = None

    def summary(self) -> str:
        """Return a human-readable summary of the trace."""
        lines = [f"Layer-wise trace for concept: {self.concept!r}"]
        lines.append(f"Tokens: {self.input_tokens}")
        lines.append("")
        lines.append(f"{'Layer':>6}  {'Score':>10}  {'Tokens (top attribution)' if self.token_attributions is not None else ''}")
        for l_idx, score in enumerate(self.probe_scores.tolist()):
            marker = " <-- TRANSITION" if l_idx == self.transition_layer else ""
            if self.token_attributions is not None:
                top_tok_idx = int(self.token_attributions[l_idx].abs().argmax())
                top_tok = self.input_tokens[top_tok_idx]
                top_val = float(self.token_attributions[l_idx, top_tok_idx])
                tok_str = f"  top={top_tok!r} ({top_val:+.3f})"
            else:
                tok_str = ""
            lines.append(f"  L{l_idx:02d}    {score:+.4f}{tok_str}{marker}")
        return "\n".join(lines)


def layer_wise_trace(
    prompt: str,
    model,
    probe: LinearProbe,
    *,
    position: int = -1,
    compute_attributions: bool = True,
    device: str | None = None,
) -> LayerTraceResult:
    """Trace the probe score across all layers of the model.

    Uses ``run_with_cache`` to collect residual-stream activations at every
    ``hook_resid_post`` hook and computes the probe score at each layer.

    When ``compute_attributions=True``, the function also computes per-token
    gradient attributions at every layer via a single batched autograd backward
    pass through the cached activations.  This is computationally lightweight
    because the probe is a linear function of the cached tensors.

    Args:
        prompt: Input string.
        model: TransformerLens HookedTransformer or wrapper with
            ``run_with_cache`` and a tokenizer.
        probe: Trained :class:`~cta.probe.LinearProbe`.
        position: Token position to evaluate the probe at.  -1 = last token.
        compute_attributions: Whether to compute per-token gradient attributions.
        device: Override device; defaults to the model's device.

    Returns:
        :class:`LayerTraceResult` with scores and optional attributions.
    """
    base_model = getattr(model, "model", model)
    tokenizer = getattr(model, "tokenizer", None) or getattr(base_model, "tokenizer", None)
    if device is None:
        device = str(next(base_model.parameters()).device)

    direction = probe.direction.float().to(device)
    n_layers = base_model.cfg.n_layers

    # Collect all hook names for residual stream post-layer activations
    hook_names = [f"blocks.{l}.hook_resid_post" for l in range(n_layers)]

    # -----------------------------------------------------------------------
    # Forward pass with caching
    # -----------------------------------------------------------------------
    input_ids = base_model.to_tokens(prompt)  # (1, seq)

    if compute_attributions:
        # Need gradients w.r.t. the embedding to get per-token attributions
        embed = base_model.embed(input_ids)  # (1, seq, d_model)
        embed = embed.detach().requires_grad_(True)

        _, cache = base_model.run_with_cache(
            input_ids,
            names_filter=lambda name: name in set(hook_names),
        )
    else:
        with torch.no_grad():
            _, cache = base_model.run_with_cache(
                input_ids,
                names_filter=lambda name: name in set(hook_names),
            )

    # Decode tokens for labels
    token_ids = input_ids[0].tolist()
    if tokenizer is not None:
        input_tokens = [tokenizer.decode([t]) for t in token_ids]
    else:
        input_tokens = [str(t) for t in token_ids]

    # -----------------------------------------------------------------------
    # Compute probe score at every layer
    # -----------------------------------------------------------------------
    probe_scores = []
    token_attributions = [] if compute_attributions else None

    for hook_name in hook_names:
        h = cache[hook_name]  # (1, seq, d_model)
        h_pos = h[0, position, :].float()  # (d_model,)

        score = (direction @ h_pos)  # scalar
        probe_scores.append(score.detach().cpu().float())

        if compute_attributions:
            # Gradient of the probe score w.r.t. the input embeddings
            # grad shape: (1, seq, d_model)
            if score.requires_grad:
                grads = torch.autograd.grad(score, embed, retain_graph=True)[0]
                # Per-token attribution: ||X_i · ∂s/∂X_i||, signed by dot product
                per_token = (embed[0] * grads[0]).sum(dim=-1)  # (seq,)
            else:
                # Probe score doesn't flow through embed (happens if cache is detached)
                per_token = torch.zeros(embed.shape[1], device=device)
            token_attributions.append(per_token.detach().cpu())

    probe_scores_tensor = torch.stack(probe_scores)  # (n_layers,)

    if compute_attributions:
        token_attr_tensor = torch.stack(token_attributions)  # (n_layers, seq)
    else:
        token_attr_tensor = None

    # -----------------------------------------------------------------------
    # Identify transition layer (heuristic: first layer where score sign flips
    # relative to the previous layer, or first peak in absolute score)
    # -----------------------------------------------------------------------
    transition_layer = _find_transition_layer(probe_scores_tensor)

    return LayerTraceResult(
        probe_scores=probe_scores_tensor,
        input_tokens=input_tokens,
        concept=probe.concept,
        token_attributions=token_attr_tensor,
        transition_layer=transition_layer,
    )


def _find_transition_layer(scores: torch.Tensor) -> int | None:
    """Heuristic: first layer where probe score crosses zero (sign change).

    Falls back to the layer of maximum absolute score if no zero-crossing exists.
    """
    if len(scores) < 2:
        return None
    signs = scores.sign()
    # Find first sign change (ignoring zero values)
    for i in range(1, len(signs)):
        s0 = signs[i - 1]
        s1 = signs[i]
        if s0 != 0 and s1 != 0 and s0 != s1:
            return i
    # No zero crossing: return peak layer
    return int(scores.abs().argmax().item())


def plot_layer_trace(result: LayerTraceResult, save_path: str | None = None):
    """Plot the probe score trajectory across layers.

    Requires matplotlib. Shows the probe score per layer with the transition
    layer annotated, and (if available) a heatmap of per-token attributions.

    Args:
        result: Output of :func:`layer_wise_trace`.
        save_path: If provided, saves the figure to this path; otherwise shows it.
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        raise ImportError("matplotlib is required for plotting. Install with: pip install matplotlib")

    has_attr = result.token_attributions is not None
    fig = plt.figure(figsize=(12, 7 if has_attr else 4))

    if has_attr:
        gs = gridspec.GridSpec(2, 1, height_ratios=[1, 1], hspace=0.4)
        ax_score = fig.add_subplot(gs[0])
        ax_attr = fig.add_subplot(gs[1])
    else:
        ax_score = fig.add_subplot(111)

    # --- Probe score trajectory ---
    layers = list(range(len(result.probe_scores)))
    scores = result.probe_scores.tolist()
    ax_score.plot(layers, scores, marker="o", linewidth=2, color="#1f77b4", markersize=4)
    ax_score.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    if result.transition_layer is not None:
        ax_score.axvline(result.transition_layer, color="red", linestyle="--",
                         linewidth=1.2, label=f"Transition L{result.transition_layer}")
        ax_score.legend(fontsize=9)
    ax_score.set_xlabel("Layer")
    ax_score.set_ylabel("Probe score P_c(h^L)")
    ax_score.set_title(f"Layer-wise concept trajectory: {result.concept!r}")
    ax_score.grid(True, alpha=0.3)

    # --- Per-token attribution heatmap ---
    if has_attr:
        attr = result.token_attributions.numpy()  # (n_layers, n_tokens)
        vmax = max(abs(attr.min()), abs(attr.max()), 1e-6)
        im = ax_attr.imshow(attr.T, aspect="auto", cmap="RdBu_r",
                            vmin=-vmax, vmax=vmax, origin="upper")
        ax_attr.set_yticks(range(len(result.input_tokens)))
        ax_attr.set_yticklabels(
            [t.replace(" ", "·") for t in result.input_tokens], fontsize=8
        )
        ax_attr.set_xlabel("Layer")
        ax_attr.set_ylabel("Token")
        ax_attr.set_title("Per-token attribution heat (∂P_c/∂X_i)")
        plt.colorbar(im, ax=ax_attr, fraction=0.02, pad=0.04)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    else:
        plt.show()
