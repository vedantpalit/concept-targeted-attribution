<div align="center">
  <h1>Concept-Targeted Attribution (CTA)</h1>
  <p><b>How Do Linear Probes Emerge? A Circuit-Tracing Framework with Concept-Targeted Attribution</b></p>
  <p><i>Vedant Palit, Florent Draye, Terry JC Zhang, Bernhard Schölkopf, Zhijing Jin</i></p>
  
  <a href="URL_TO_PAPER"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B.svg" alt="Paper"></a>
  <a href="https://2026.emnlp.org/"><img src="https://img.shields.io/badge/Conference-EMNLP_2026-4b44ce.svg" alt="EMNLP 2026"></a>
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</div>

<p align="center">
  <img src="anchor.png" alt="CTA pipeline" width="100%">
  <br>
  <em><strong>Concept-Targeted Attribution (CTA) pipeline:</strong> Instead of targeting a next-token logit, CTA roots the attribution graph in a linear probe direction to explain why an internal concept representation arises, independent of behavioral expression.</em>
</p>

## Overview

This is the official repository for our **EMNLP 2026 (Main Conference)** paper. 

Traditional transcoder attribution graphs are built with respect to a next-token logit. **Concept-Targeted Attribution (CTA)** introduces a novel framework that roots the attribution graph in a **linear probe direction**. This produces probe-specific circuits that isolate exactly *why* a model represents a concept internally, even if that concept is never expressed in the final generated output.

Using Cross-Layer Transcoders (CLTs) on `Gemma-2-2B` and `Llama-3.2-1B`, this codebase demonstrates:
* **Graph Structural Predictability:** Structural features of the CTA graph strongly predict probe validation accuracy (ρ = 0.91, R² = 0.84).
* **Causal Dissociation:** We successfully decouple internal representation from external behavior. Ablating probe-exclusive features collapses the probe score with near-zero behavioral flip, while ablating logit-exclusive features flips generation in 92–100% of cases without affecting the internal probe score.
* **Concept Circuits:** We build and analyze CTA graphs for four core concepts: *toxicity*, *sentiment*, *reasoning*, and *truthfulness*.

## Repository Structure

```
circuit-tracer/    Circuit-tracer library (CLTs, attribution graphs, replacement models)
cta/               Core CTA pipeline: probe training, probe-targeted attribution, layer trace, causal ablation
cta_modified/      CTA variant using circuit-tracer's pretrained CLTs (e.g. Gemma-2-2B) directly
experiments/       Scripts for all paper experiments (dissociation, predictability, stability, etc.)
final_plots/       Plotting scripts for main-paper figures
final_plots_emnlp/ Plotting scripts for the EMNLP submission figures
paradetox/         ParaDetox dataset preprocessing utilities
```

## Setup

```bash
git clone <this-repo>
cd Concept-Targeted-Attributions

# Install the vendored circuit-tracer library
pip install -e circuit-tracer

# Core dependencies
pip install torch transformer_lens nnsight scikit-learn scipy pandas matplotlib
```

A CUDA GPU is recommended (the paper's experiments were run on a single A100, 80GB).

## Running CTA

### 1. End-to-end demo (`cta`)

Trains a probe, runs probe-targeted attribution, and optionally traces probe score across layers / runs causal ablation:

```bash
python -m cta.run_cta \
    --model meta-llama/Llama-3-8B \
    --clt_checkpoint path/to/clt_checkpoint \
    --concept truthfulness \
    --probe_layer 16 \
    --prompt "The capital of Japan is Seoul." \
    --save_dir outputs/cta_truthfulness \
    --layer_trace --ablate_top_k 5
```

Built-in concepts: `truthfulness`, `toxicity`, `sentiment`, `reasoning` (or pass `--pos_file` / `--neg_file` with your own examples).

### 2. Using pretrained CLTs (`cta_modified`)

Skips custom CLT training and uses circuit-tracer's pretrained CLTs directly:

```bash
python -m cta_modified.run_cta \
    --model google/gemma-2-2b \
    --scan gemma-2-2b \
    --concept sentiment \
    --probe_layer 18 \
    --prompt "This movie was absolutely wonderful." \
    --save_dir outputs/cta_gemma
```

Supported `--scan` values are pretrained CLTs from the [circuit-tracer](https://github.com/safety-research/circuit-tracer) library (e.g. `gemma-2-2b`, `gemma-2-9b`, `gemma-2-27b`).

## Reproducing Paper Experiments

Each script in `experiments/` corresponds to one analysis from the paper and is run from the repo root with a GPU, e.g.:

```bash
# Causal dissociation: probe-exclusive vs. logit-exclusive feature ablation
python experiments/dissociation_attribution.py --model google/gemma-2-2b --scan mntss/clt-gemma-2-2b-426k --device cuda

# Graph-structural predictability of probe accuracy (Table 2)
python experiments/probe_predictability.py
```

Results and figures are written to `final_plots/` and `final_plots_emnlp/` via the corresponding `plot_*.py` scripts.

## Note on Toxicity Data

Toxicity probes are trained on the [ParaDetox](https://github.com/s-nlp/paradetox) dataset and CTA attribution is run on **uncensored** toxic text by design, to study the model's harmful-intent representation. See the paper's Appendix A.1 for details.
