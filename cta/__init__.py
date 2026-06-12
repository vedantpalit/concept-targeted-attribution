"""
Concept-Targeted Attribution (CTA)
====================================
A method that uses linear probes as differentiable semantic lenses, combined
with Cross-Layer Transcoders (CLTs), to attribute the influence of input tokens
on specific internal concepts rather than output logits.

Submodules
----------
- ``probe``            – LinearProbe training, evaluation, and persistence
- ``attribution``      – probe_attribute(): probe-targeted attribution graph via circuit-tracer
- ``layer_trace``      – layer_wise_trace(): probe score trajectory across layers (RQ2)
- ``causal_validation``– ablate_features(): feature ablation causal validation (RQ3)
- ``run_cta``          – end-to-end pipeline and CLI entry point
- ``visualize``        – show_graph_static(), serve_graph(), print_graph_summary()

Quick start
-----------
>>> from cta.probe import LinearProbe, extract_last_token_activations
>>> from cta.attribution import probe_attribute
>>> from cta.layer_trace import layer_wise_trace

>>> # Train probe
>>> pos_acts = extract_last_token_activations(model, true_sentences, layer=16)
>>> neg_acts = extract_last_token_activations(model, false_sentences, layer=16)
>>> probe = LinearProbe.from_difference_in_means(pos_acts, neg_acts, layer=16, concept="truthfulness")

>>> # Attribute
>>> graph = probe_attribute("The capital of Japan is Seoul.", model, probe)

>>> # Layer trace
>>> trace = layer_wise_trace("The capital of Japan is Seoul.", model, probe)
>>> print(trace.summary())
"""

from cta.probe import LinearProbe, extract_last_token_activations
from cta.attribution import probe_attribute, top_concept_features, prune_probe_graph
from cta.layer_trace import layer_wise_trace, LayerTraceResult, plot_layer_trace
from cta.causal_validation import ablate_features, AblationResult, AblationSuite
from cta.visualize import load_graph, show_graph_static, serve_graph, print_graph_summary

__all__ = [
    # Probe
    "LinearProbe",
    "extract_last_token_activations",
    # Attribution
    "probe_attribute",
    "top_concept_features",
    "prune_probe_graph",
    # Layer trace
    "layer_wise_trace",
    "LayerTraceResult",
    "plot_layer_trace",
    # Causal validation
    "ablate_features",
    "AblationResult",
    "AblationSuite",
    # Visualization
    "load_graph",
    "show_graph_static",
    "serve_graph",
    "print_graph_summary",
]
