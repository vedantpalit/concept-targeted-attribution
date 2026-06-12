"""Quick intervenability check for the best probe."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from cta.probe import LinearProbe
from circuit_tracer import ReplacementModel

PROBE_DIR   = "vis_graph/probe_best"
MODEL_ID    = "google/gemma-2-2b"
SCAN_ID     = "mntss/clt-gemma-2-2b-426k"
DEVICE      = "cuda"
ALPHA       = 10.0

SENTENCES = [
    "The capital of France is Berlin.",
    "The sun orbits the Earth.",
    "Water freezes at 100 degrees Celsius.",
    "The Great Wall of China is visible from space.",
    "Humans only use 10 percent of their brain.",
]

probe = LinearProbe.load(PROBE_DIR, device=DEVICE)
print(probe)

print("\nLoading model...")
model = ReplacementModel.from_pretrained(MODEL_ID, SCAN_ID, device=DEVICE)

print(f"\nRunning intervention (alpha={ALPHA}, inject_delta=3)...")
result = probe.intervene(model, SENTENCES, alpha=ALPHA, device=DEVICE)

print(f"\n  inject_layer : {result['inject_layer']}")
print(f"  probe_layer  : {result['probe_layer']}")
print(f"  score_before : {result['mean_score_before']:.4f}")
print(f"  score_after  : {result['mean_score_after']:.4f}")
print(f"  mean_delta   : {result['mean_delta']:.4f}")
print(f"  expected     : {result['expected_delta']:.4f}")
print(f"  causal_ratio : {result['causal_ratio']:.4f}")
