"""
Probe-targeted attribution graph.

The only difference from standard circuit-tracer logit attribution is in Phase 3:

  Standard logit attribution
  --------------------------
  ctx.compute_batch(
      layers    = [n_layers, n_layers, ...],   # final layer (after ln_final)
      positions = [n_pos-1,  n_pos-1,  ...],   # last token
      inject    = W_U[:, token_id],             # unembedding column per target token
  )
  → backward starts from resid_activations[n_layers]
  → all features across all layers contribute

  Probe attribution  (this file)
  --------------------------------
  ctx.compute_batch(
      layers    = [probe_layer],               # layer where probe reads
      positions = [probe_position],            # token position (usually last)
      inject    = probe.direction,             # W_c
  )
  → backward starts from resid_activations[probe_layer]
  → only features at layers ≤ probe_layer contribute  ← semantically correct

"""

from __future__ import annotations

import time
import logging

import torch
from tqdm import tqdm

from circuit_tracer.graph import Graph, compute_partial_influences
from circuit_tracer.attribution.targets import LogitTarget


def attribute_with_probe(
    prompt: str | torch.Tensor | list[int],
    model,
    probe_direction: torch.Tensor,
    probe_layer: int,
    *,
    probe_position: int = -1,
    batch_size: int = 512,
    max_feature_nodes: int | None = None,
    offload=None,
    verbose: bool = False,
) -> Graph:
    """Compute an attribution graph targeted at a linear probe.

    Identical to circuit-tracer's ``attribute()`` except Phase 3 injects the
    probe direction W_c at ``probe_layer`` instead of unembedding columns at
    the final layer.  Because ``compute_batch`` starts its backward pass from
    ``_resid_activations[probe_layer]``, only CLT features at layers
    ≤ ``probe_layer`` appear in the graph — which is exactly the set of
    features that could have influenced the probe.

    Args:
        prompt: Text, token ids, or tensor.
        model: ``TransformerLensReplacementModel`` (loaded with pretrained CLTs).
        probe_direction: Probe weight vector W_c, shape ``[d_model]``.
        probe_layer: Layer index at which the probe reads the residual stream.
        probe_position: Token position the probe reads.  -1 = last token.
        batch_size: Backward-pass batch size for feature attribution.
        max_feature_nodes: Cap on feature nodes in the graph.
        offload: Memory offload strategy (``"cpu"``, ``"disk"``, or ``None``).
        verbose: Show progress bars and timing.

    Returns:
        Unpruned :class:`~circuit_tracer.graph.Graph`.
    """
    logger = logging.getLogger("cta_attribution")
    if verbose:
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            h = logging.StreamHandler()
            h.setFormatter(logging.Formatter("%(message)s"))
            logger.addHandler(h)

    start = time.time()

    # ------------------------------------------------------------------
    # Phase 0: tokenize + setup attribution context
    # ------------------------------------------------------------------
    logger.info("Phase 0: setup")
    input_ids = model.ensure_tokenized(prompt)
    ctx = model.setup_attribution(input_ids)
    activation_matrix = ctx.activation_matrix

    feat_layers, feat_pos, _ = activation_matrix.indices()
    n_layers, n_pos, _ = activation_matrix.shape
    total_active_feats = activation_matrix._nnz()

    # Resolve probe position
    pos = probe_position if probe_position >= 0 else n_pos + probe_position
    assert 0 <= pos < n_pos, f"probe_position {probe_position} out of range for n_pos={n_pos}"

    # Clamp probe_layer: valid range is [0, n_layers-1]
    # (n_layers would be after ln_final; probe lives inside the model)
    assert 0 <= probe_layer < n_layers, (
        f"probe_layer {probe_layer} out of range [0, {n_layers-1}]"
    )

    logger.info(f"  tokens={n_pos}, layers={n_layers}, active_features={total_active_feats}")

    # ------------------------------------------------------------------
    # Phase 1: forward pass — populate _resid_activations at all layers
    # ------------------------------------------------------------------
    logger.info("Phase 1: forward pass")
    t = time.time()
    with ctx.install_hooks(model):
        residual = model.forward(input_ids.expand(batch_size, -1), stop_at_layer=n_layers)
        ctx._resid_activations[-1] = model.ln_final(residual)
    logger.info(f"  done in {time.time()-t:.2f}s")

    # ------------------------------------------------------------------
    # Phase 2: build graph dimensions
    # ------------------------------------------------------------------
    #   columns: [active_features | error_nodes (n_layers*n_pos) | embed_nodes (n_pos) | probe_target (1)]
    logit_offset = total_active_feats + (n_layers + 1) * n_pos
    n_targets = 1
    total_nodes = logit_offset + n_targets

    max_feature_nodes = min(max_feature_nodes or total_active_feats, total_active_feats)

    edge_matrix = torch.zeros(max_feature_nodes + n_targets, total_nodes)
    row_to_node_index = torch.zeros(max_feature_nodes + n_targets, dtype=torch.int32)

    # Probe direction: shape [1, d_model] on model device
    device = next(model.parameters()).device
    w_c = probe_direction.to(device=device, dtype=torch.float32).unsqueeze(0)

    # ------------------------------------------------------------------
    # Phase 3: probe-targeted attribution  ← THE KEY CHANGE
    #
    #   Standard: inject W_U[:,token] at layer=n_layers (post-ln_final)
    #   Probe:    inject W_c           at layer=probe_layer
    #
    #   compute_batch registers a backward hook on _resid_activations[probe_layer]
    #   and starts the backward pass from there.  The gradient therefore only
    #   flows through layers ≤ probe_layer.
    # ------------------------------------------------------------------
    logger.info(f"Phase 3: probe attribution at layer={probe_layer}, pos={pos}")
    t = time.time()

    rows = ctx.compute_batch(
        layers=torch.full((1,), probe_layer, dtype=torch.long, device=device),
        positions=torch.full((1,), pos, dtype=torch.long, device=device),
        inject_values=w_c,
    )
    edge_matrix[0:1, :logit_offset] = rows.cpu()
    row_to_node_index[0:1] = torch.tensor([logit_offset])  # probe target node index

    probe_probabilities = torch.tensor([1.0])  # single target, full weight
    logger.info(f"  done in {time.time()-t:.2f}s")

    # ------------------------------------------------------------------
    # Phase 4: feature attribution  (identical to standard circuit-tracer)
    #
    #   For each active CLT feature j, inject its encoder direction at its
    #   (layer, position) and measure how much it influenced the probe target
    #   via the backward hooks.
    # ------------------------------------------------------------------
    logger.info("Phase 4: feature attribution")
    t = time.time()
    st = n_targets
    visited = torch.zeros(total_active_feats, dtype=torch.bool)
    n_visited = 0
    update_interval = 4

    pbar = tqdm(total=max_feature_nodes, desc="Feature attribution", disable=not verbose)

    while n_visited < max_feature_nodes:
        if max_feature_nodes == total_active_feats:
            pending = torch.arange(total_active_feats)
        else:
            influences = compute_partial_influences(
                edge_matrix[:st], probe_probabilities, row_to_node_index[:st]
            )
            feature_rank = torch.argsort(influences[:total_active_feats], descending=True).cpu()
            queue_size = min(update_interval * batch_size, max_feature_nodes - n_visited)
            pending = feature_rank[~visited[feature_rank]][:queue_size]

        for i in range(0, len(pending), batch_size):
            idx_batch = pending[i : i + batch_size]
            n_visited += len(idx_batch)

            rows = ctx.compute_batch(
                layers=feat_layers[idx_batch],
                positions=feat_pos[idx_batch],
                inject_values=ctx.encoder_vecs[idx_batch],
                retain_graph=n_visited < max_feature_nodes,
            )
            end = st + rows.shape[0]
            edge_matrix[st:end, :logit_offset] = rows.cpu()
            row_to_node_index[st:end] = idx_batch
            visited[idx_batch] = True
            st = end
            pbar.update(len(idx_batch))

    pbar.close()
    logger.info(f"  done in {time.time()-t:.2f}s")

    # ------------------------------------------------------------------
    # Phase 5: assemble Graph  (identical to standard circuit-tracer)
    # ------------------------------------------------------------------
    selected_features = torch.where(visited)[0]

    if max_feature_nodes < total_active_feats:
        non_feature_nodes = torch.arange(total_active_feats, total_nodes)
        col_read = torch.cat([selected_features, non_feature_nodes])
        edge_matrix = edge_matrix[:, col_read]

    edge_matrix = edge_matrix[row_to_node_index.argsort()]
    final_node_count = edge_matrix.shape[1]
    full_edge_matrix = torch.zeros(final_node_count, final_node_count)
    full_edge_matrix[:max_feature_nodes] = edge_matrix[:max_feature_nodes]
    full_edge_matrix[-n_targets:] = edge_matrix[max_feature_nodes:]

    # Use a virtual vocab_idx (> vocab_size) so the frontend knows it's not a real token
    logit_targets = [LogitTarget(
        token_str=f"probe@L{probe_layer}",
        vocab_idx=model.cfg.d_vocab,  # virtual index
    )]

    logger.info(f"Total attribution time: {time.time()-start:.2f}s")

    return Graph(
        input_string=model.tokenizer.decode(input_ids),
        input_tokens=input_ids,
        logit_targets=logit_targets,
        logit_probabilities=probe_probabilities,
        vocab_size=model.cfg.d_vocab,
        active_features=activation_matrix.indices().T,
        activation_values=activation_matrix.values(),
        selected_features=selected_features,
        adjacency_matrix=full_edge_matrix,
        cfg=model.cfg,
        scan=model.scan,
    )
