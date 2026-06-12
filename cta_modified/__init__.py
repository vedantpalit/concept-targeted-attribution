"""
cta_modified — Concept-Targeted Attribution with pretrained CLTs.

Key difference from ``cta/``:
    attribution.py injects the probe direction at ``probe_layer`` instead
    of at the final layer.  This means only features at layers ≤ probe_layer
    appear in the graph, which is semantically correct.

Quick start
-----------
    from circuit_tracer import ReplacementModel
    from cta_modified.attribution import attribute_with_probe
    from cta.probe import LinearProbe, extract_last_token_activations

    model = ReplacementModel.from_pretrained("google/gemma-2-2b", scan="gemma-2-2b")

    acts_pos = extract_last_token_activations(model, positive_sentences, layer=18)
    acts_neg = extract_last_token_activations(model, negative_sentences, layer=18)
    probe = LinearProbe.from_difference_in_means(acts_pos, acts_neg, layer=18, concept="sentiment")

    graph = attribute_with_probe(
        prompt="This movie was absolutely wonderful.",
        model=model,
        probe_direction=probe.direction,
        probe_layer=18,
    )
"""

from cta_modified.attribution import attribute_with_probe

__all__ = ["attribute_with_probe"]
