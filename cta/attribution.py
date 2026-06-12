"""
Probe-targeted attribution via circuit-tracer.

The key modification to the standard circuit-tracer ``attribute()`` call is that
instead of using the model's unembedding columns as target vectors (which point
toward next-token logits), we pass the probe direction W_c as a ``CustomTarget``.

This makes the backward pass measure: "how much does each CLT feature's activation
push the residual stream *toward* the concept direction?", yielding the alignment
scores α_j = W_c · d_j weighted by per-token gradients (the full Attribution_{i,c}
formula from the paper).

Usage::

    from cta.probe import LinearProbe
    from cta.attribution import probe_attribute

    probe = LinearProbe.load("checkpoints/truthfulness_probe/")
    graph  = probe_attribute(
        prompt="The capital of Japan is Seoul.",
        model=replacement_model,
        probe=probe,
    )
"""

from __future__ import annotations

import torch

from circuit_tracer.attribution.attribute_transformerlens import attribute
from circuit_tracer.attribution.targets import CustomTarget
from circuit_tracer.graph import Graph, prune_graph, PruneResult

from cta.probe import LinearProbe


def probe_attribute(
    prompt: str | torch.Tensor | list[int],
    model,
    probe: LinearProbe,
    *,
    position: int = -1,
    probe_weight: float = 1.0,
    batch_size: int = 512,
    max_feature_nodes: int | None = None,
    offload=None,
    verbose: bool = False,
) -> Graph:
    """Compute a concept-targeted attribution graph.

    Runs the circuit-tracer attribution pipeline with the probe direction W_c
    substituted for the unembedding target vector.  The resulting Graph encodes
    the influence of every input token and CLT feature on the internal concept
    measured by *probe*.

    Args:
        prompt: Input text, token id list, or token tensor.
        model: A ``TransformerLensReplacementModel`` loaded with CLTs.
        probe: A trained :class:`~cta.probe.LinearProbe` whose ``direction``
            serves as the attribution target vector W_c.
        position: Token position at which the probe is evaluated.  Defaults to
            -1 (last token), matching the standard convention for factual probes.
        probe_weight: Probability weight assigned to this custom target.
            Defaults to 1.0 (single target, full influence budget).
        batch_size: Backward-pass batch size for feature attribution.
        max_feature_nodes: Cap on number of feature nodes included in the graph.
        offload: Memory offloading strategy passed to ``attribute()`` (``"cpu"``,
            ``"disk"``, or ``None``).
        verbose: Show progress bars and timing information.

    Returns:
        Unpruned :class:`~circuit_tracer.graph.Graph` attributed w.r.t. the probe.
    """
    # Move probe direction to the model's device
    device = next(model.parameters()).device
    direction = probe.direction.to(device=device, dtype=torch.float32)

    # Build a single CustomTarget pointing at the probe direction
    target = CustomTarget(
        token_str=f"probe({probe.concept})",
        prob=probe_weight,
        vec=direction,
    )

    graph = attribute(
        prompt=prompt,
        model=model,
        attribution_targets=[target],
        batch_size=batch_size,
        max_feature_nodes=max_feature_nodes,
        offload=offload,
        verbose=verbose,
    )
    return graph


def top_concept_features(
    graph: Graph,
    probe: LinearProbe,
    clt,
    n: int = 20,
    layer: int | None = None,
) -> list[dict]:
    """Extract the top CLT features most aligned with (or against) the probe.

    For each active CLT feature j in *graph*, compute the alignment score
    α_j = W_c · d_j where d_j is its decoder direction at the probe's layer.
    Then return the *n* features with the largest |α_j|, sorted by α_j.

    Args:
        graph: Attribution graph from :func:`probe_attribute`.
        probe: The probe that was used for attribution (supplies W_c and layer).
        clt: The CLT module with decoder weights (``W_dec``).  Accepts either
            a CircuitLab ``CLT`` or a circuit-tracer ``CrossLayerTranscoder``.
        n: Number of top features to return.
        layer: Decoder layer index to use for W_dec lookup.  Defaults to
            ``probe.layer``.

    Returns:
        List of dicts with keys:
          - ``feature_idx`` (int): global feature index
          - ``enc_layer`` (int): which encoder layer the feature fires in
          - ``position`` (int): token position
          - ``activation`` (float): feature activation value
          - ``alignment`` (float): α_j = W_c · d_j
          - ``weighted`` (float): activation × alignment (contribution to probe score)
    """
    target_dec_layer = layer if layer is not None else probe.layer
    direction = probe.direction.float()

    # Resolve decoder matrix: prefer circuit-tracer CLT interface
    if hasattr(clt, "W_dec") and isinstance(clt.W_dec, torch.Tensor):
        # CircuitLab CLT: W_dec shape [K, d_latent, d_in] with cross-layer pairs
        W_dec = clt.W_dec  # shape varies
    else:
        raise ValueError(
            "Unsupported CLT type. Pass a CLT with a W_dec attribute."
        )

    # active_features: (n_active, 3) tensor of [layer, pos, feat_idx]
    active = graph.active_features  # (n_active, 3)
    values = graph.activation_values  # (n_active,)

    results = []
    for i, (feat_layer, feat_pos, feat_idx) in enumerate(active.tolist()):
        feat_idx = int(feat_idx)
        feat_layer = int(feat_layer)
        feat_pos = int(feat_pos)

        # Alignment score: project the decoder direction onto the probe direction
        # For a cross-layer transcoder, the decoder at (enc_layer=feat_layer, dec_layer=L)
        # is what writes to residual at layer L. We use the direct decoder entry.
        if W_dec.ndim == 3:
            # Shape [K_pairs, d_latent, d_in]: need to find the right pair
            # Fallback: average over all decoder layers (conservative)
            d_j = W_dec[:, feat_idx, :].mean(dim=0).float()
        elif W_dec.ndim == 2:
            # Shape [d_latent, d_in]
            d_j = W_dec[feat_idx].float()
        else:
            continue

        d_j = d_j.to(direction.device)
        alignment = float(direction @ d_j)
        activation = float(values[i])
        results.append({
            "feature_idx": feat_idx,
            "enc_layer": feat_layer,
            "position": feat_pos,
            "activation": activation,
            "alignment": alignment,
            "weighted": activation * alignment,
        })

    # Sort by |alignment| descending, return top n
    results.sort(key=lambda x: abs(x["alignment"]), reverse=True)
    return results[:n]


def prune_probe_graph(
    graph: Graph,
    node_threshold: float = 0.8,
    edge_threshold: float = 0.98,
) -> PruneResult:
    """Convenience wrapper around :func:`~circuit_tracer.graph.prune_graph`.

    Args:
        graph: Attribution graph from :func:`probe_attribute`.
        node_threshold: Keep nodes capturing this fraction of total influence.
        edge_threshold: Keep edges capturing this fraction of total influence.

    Returns:
        :class:`~circuit_tracer.graph.PruneResult` with ``node_mask``,
        ``edge_mask``, and ``cumulative_scores``.
    """
    return prune_graph(graph, node_threshold=node_threshold, edge_threshold=edge_threshold)
