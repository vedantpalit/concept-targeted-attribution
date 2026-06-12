"""
Circuit Dissociation Visualization

Two side-by-side panels showing G_probe and G_logit circuits for the
sentiment dissociation experiment (prompt p4, probe layer L21).
Nodes are coloured by subspace membership:
  blue   = probe-exclusive  (G_probe \ G_logit)
  red    = logit-exclusive  (G_logit \ G_probe)
  grey   = shared           (G_probe ∩ G_logit)

Top-20 nodes per subspace are shown (60 total), laid out by layer on x-axis.
Shared nodes occupy the same (x, y) position in both panels.
"""

from __future__ import annotations
import json, math, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict
from pathlib import Path

plt.rcParams.update({
    "text.usetex":         True,
    "text.latex.preamble": r"\usepackage{stix2}",
    "font.family":         "serif",
    "font.size":           11,
    "axes.titlesize":      12,
    "axes.labelsize":      10,
})

BASE      = Path(__file__).resolve().parent.parent
OUT       = Path(__file__).parent
GRAPH_DIR = BASE / "vis_graph_dissociation_sentiment" / "graph_files"
PROBE_LAYER = 21
PROMPT_IDX  = 4        # Yelp review: best balance (probe_only≈377, logit_only≈352)
TOPK_EACH   = 25       # top nodes per subspace → ~75 total
TOPK_LAYER  = 4        # also cap per-layer to avoid early-layer dominance


# ── Helpers ───────────────────────────────────────────────────────────────────

def invert_cantor(z: int) -> tuple[int, int]:
    w = int((math.sqrt(8 * z + 1) - 1) / 2)
    t = (w * w + w) // 2
    y = z - t
    return w - y, y


def load_graph(path: Path):
    data = json.loads(path.read_text())
    clt_nodes: dict = {}
    nid_to_key: dict = {}
    for n in data["nodes"]:
        if n.get("feature_type") != "cross layer transcoder":
            continue
        fid = int(n["feature"])
        if fid < 0:
            continue
        _, local = invert_cantor(fid)
        key = (str(n["layer"]), int(n["ctx_idx"]), local)
        clt_nodes[key] = {
            "influence": abs(float(n.get("influence") or 0)),
            "layer":     int(n["layer"]),
            "ctx_idx":   int(n["ctx_idx"]),
            "node_id":   n["node_id"],
        }
        nid_to_key[n["node_id"]] = key
    edges = []
    for e in data.get("links", []):
        s = nid_to_key.get(e["source"])
        t = nid_to_key.get(e["target"])
        if s and t:
            edges.append((s, t, abs(float(e.get("weight", 0)))))
    return clt_nodes, edges


# ── Load data ─────────────────────────────────────────────────────────────────

p_nodes, p_edges = load_graph(
    GRAPH_DIR / f"dissociation_sentiment_probe_L{PROBE_LAYER}_p{PROMPT_IDX}.json"
)
l_nodes, l_edges = load_graph(
    GRAPH_DIR / f"dissociation_sentiment_logit_L{PROBE_LAYER}_p{PROMPT_IDX}.json"
)

pk, lk        = set(p_nodes), set(l_nodes)
shared_k      = pk & lk
probe_only_k  = pk - lk
logit_only_k  = lk - pk

MAX_LAYER = max(
    (v["layer"] for v in p_nodes.values()), default=PROBE_LAYER
) if p_nodes else PROBE_LAYER
MAX_LAYER = max(MAX_LAYER, max(
    (v["layer"] for v in l_nodes.values()), default=PROBE_LAYER
) if l_nodes else PROBE_LAYER)

print(f"probe_only={len(probe_only_k)}  logit_only={len(logit_only_k)}  "
      f"shared={len(shared_k)}  Jaccard={len(shared_k)/len(pk|lk):.3f}  max_layer={MAX_LAYER}")


# ── Select top-TOPK_EACH nodes per subspace ───────────────────────────────────

def topk(node_dicts: list[dict], keys: set, k: int) -> set:
    """Top-k keys by max influence, with per-layer cap to spread across layers."""
    merged = {}
    for nd in node_dicts:
        for key, v in nd.items():
            if key in keys:
                merged[key] = max(merged.get(key, 0), v["influence"])

    # Group by layer, take at most TOPK_LAYER from each layer first
    by_layer: dict = defaultdict(list)
    for key in keys:
        layer = merged[key]  # placeholder — need actual layer
    # get layer from node dicts
    layer_of: dict = {}
    for nd in node_dicts:
        for key, v in nd.items():
            if key in keys:
                layer_of[key] = v["layer"]

    by_layer = defaultdict(list)
    for key in keys:
        by_layer[layer_of.get(key, 0)].append(key)

    # pick top TOPK_LAYER per layer by influence
    capped: set = set()
    for layer_keys in by_layer.values():
        top_in_layer = sorted(layer_keys, key=lambda k_: merged.get(k_, 0), reverse=True)[:TOPK_LAYER]
        capped.update(top_in_layer)

    # then take global top-k from the capped set
    return set(sorted(capped, key=lambda k_: merged.get(k_, 0), reverse=True)[:k])


show_probe_only = topk([p_nodes], probe_only_k, TOPK_EACH)
show_logit_only = topk([l_nodes], logit_only_k, TOPK_EACH)
show_shared     = topk([p_nodes, l_nodes], shared_k, TOPK_EACH)

show_all  = show_probe_only | show_logit_only | show_shared   # ~60 nodes
show_probe_panel = show_probe_only | show_shared               # nodes in left panel
show_logit_panel = show_logit_only | show_shared               # nodes in right panel

print(f"Showing: probe_only={len(show_probe_only)}  logit_only={len(show_logit_only)}"
      f"  shared={len(show_shared)}")


# ── Compute layout (shared positions across both panels) ──────────────────────

def compute_positions(node_keys: set, node_dicts: list[dict]) -> dict:
    """Layer on x-axis; spread nodes within each layer evenly on y-axis.
    Small x-jitter avoids perfect vertical stacking."""
    merged = {}
    for nd in node_dicts:
        for key, v in nd.items():
            if key in node_keys:
                merged[key] = v

    by_layer: dict[int, list] = defaultdict(list)
    for key in node_keys:
        layer = merged[key]["layer"]
        by_layer[layer].append(key)

    rng = np.random.default_rng(42)
    pos = {}
    max_n = max(len(v) for v in by_layer.values()) if by_layer else 1
    y_scale = 1.0  # unit spacing between nodes

    for layer, keys in by_layer.items():
        n = len(keys)
        keys_sorted = sorted(keys, key=lambda k_: merged[k_]["ctx_idx"])
        ys = np.linspace(-(n - 1) * y_scale / 2,
                          (n - 1) * y_scale / 2, n) if n > 1 else np.array([0.0])
        x_jitter = rng.uniform(-0.25, 0.25, size=n)
        for key, y, xj in zip(keys_sorted, ys, x_jitter):
            pos[key] = (float(layer) + xj, float(y))
    return pos


pos = compute_positions(show_all, [p_nodes, l_nodes])


# ── Colours ───────────────────────────────────────────────────────────────────

C_PROBE_ONLY = "#4C72B0"   # blue
C_LOGIT_ONLY = "#C44E52"   # red
C_SHARED     = "#8C8C8C"   # grey

def node_colour(key: tuple) -> str:
    if key in probe_only_k:  return C_PROBE_ONLY
    if key in logit_only_k:  return C_LOGIT_ONLY
    return C_SHARED


# ── Draw ──────────────────────────────────────────────────────────────────────

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8),
                                gridspec_kw={"wspace": 0.35})

def draw_panel(ax, show_keys: set, node_dicts: list[dict],
               edges: list, title: str) -> None:
    merged = {}
    for nd in node_dicts:
        merged.update(nd)

    show_set = set(show_keys)

    # edges first (background) — top-300 by weight to avoid hairball
    edges_shown = sorted(
        [(s, t, w) for s, t, w in edges if s in show_set and t in show_set],
        key=lambda e: e[2], reverse=True
    )[:300]
    for src, tgt, w in edges_shown:
        x0, y0 = pos[src]
        x1, y1 = pos[tgt]
        ax.plot([x0, x1], [y0, y1],
                color="0.78", lw=0.3, alpha=0.45, zorder=1)

    # nodes
    infs = [merged[k]["influence"] for k in show_keys]
    inf_max = max(infs) if infs else 1.0
    for key in show_keys:
        x, y = pos[key]
        inf  = merged[key]["influence"]
        size = 30 + (inf / inf_max) * 140   # normalised size 30–170
        col  = node_colour(key)
        ax.scatter(x, y, s=size, c=col, alpha=0.85,
                   edgecolors="white", linewidths=0.5, zorder=2)

    ax.set_title(title, fontweight="bold", pad=6)
    ax.set_xlabel("Layer", labelpad=4)
    ax.set_xlim(-0.8, MAX_LAYER + 0.8)
    ax.set_xticks(range(0, MAX_LAYER + 1, 3))
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", ls="--", lw=0.3, alpha=0.4)
    ax.set_axisbelow(True)


draw_panel(
    ax1, show_probe_panel, [p_nodes, l_nodes], p_edges,
    r"$G_{\mathrm{probe}}$ — Probe Attribution Circuit",
)
draw_panel(
    ax2, show_logit_panel, [p_nodes, l_nodes], l_edges,
    r"$G_{\mathrm{logit}}$ — Logit Attribution Circuit",
)

# ── Legend ────────────────────────────────────────────────────────────────────

legend_handles = [
    mpatches.Patch(facecolor=C_PROBE_ONLY,
                   label=rf"Probe-exclusive ($G_p \setminus G_l$, n\,=\,{len(probe_only_k)})"),
    mpatches.Patch(facecolor=C_LOGIT_ONLY,
                   label=rf"Logit-exclusive ($G_l \setminus G_p$, n\,=\,{len(logit_only_k)})"),
    mpatches.Patch(facecolor=C_SHARED,
                   label=rf"Shared ($G_p \cap G_l$, n\,=\,{len(shared_k)})"),
]
fig.legend(handles=legend_handles, loc="lower center", ncol=3,
           fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, -0.04))

fig.suptitle(
    r"Sentiment Circuit Dissociation (probe layer $L_{21}$, top 25 nodes per subspace shown)",
    fontsize=11, y=1.01,
)

fig.savefig(OUT / "circuit_dissociation_viz.pdf", dpi=200, bbox_inches="tight")
fig.savefig(OUT / "circuit_dissociation_viz.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved circuit_dissociation_viz.pdf + .png")
