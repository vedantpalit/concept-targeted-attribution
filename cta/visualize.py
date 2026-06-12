"""
Attribution graph visualization for CTA.

Two modes:
  - Static (matplotlib/networkx): portable, works anywhere including Colab notebooks.
  - Interactive (circuit-tracer web frontend): full interactive UI, local server or Colab tunnel.

Quick start in Colab
--------------------
    from cta.visualize import load_graph, show_graph_static, serve_graph

    graph = load_graph("/content/drive/MyDrive/.../attribution_graph.pt")

    # Option A: static figure (always works)
    fig = show_graph_static(graph)

    # Option B: interactive web frontend (start server + open in iframe)
    serve_graph(graph, output_dir="/tmp/graph_data", port=8032)
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from circuit_tracer.graph import Graph


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_graph(path: str) -> "Graph":
    """Load a Graph saved with ``graph.to_pt(path)``."""
    from circuit_tracer.graph import Graph
    return Graph.from_pt(path, map_location="cpu")


# ---------------------------------------------------------------------------
# Static matplotlib visualization
# ---------------------------------------------------------------------------

def show_graph_static(
    graph: "Graph",
    *,
    node_threshold: float = 0.8,
    edge_threshold: float = 0.98,
    max_nodes: int = 80,
    figsize: tuple[int, int] = (18, 10),
    save_path: str | None = None,
    title: str | None = None,
):
    """Render the pruned attribution graph as a static matplotlib figure.

    Nodes are laid out in a grid:
      - Bottom row: embedding / input token nodes
      - Middle rows: CLT feature nodes, grouped by layer
      - Top row: logit / probe target node

    Edge weights are shown as line thickness and transparency.

    Args:
        graph: Loaded attribution Graph.
        node_threshold: Fraction of influence to retain (passed to prune_graph).
        edge_threshold: Fraction of influence for edges (passed to prune_graph).
        max_nodes: Cap display to this many nodes (most-influential first).
        figsize: Matplotlib figure size.
        save_path: If given, save figure to this path.
        title: Figure title. Defaults to the input prompt.

    Returns:
        matplotlib Figure.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import networkx as nx
    except ImportError as e:
        raise ImportError("matplotlib and networkx are required: pip install matplotlib networkx") from e

    from circuit_tracer.graph import prune_graph

    # --- Prune ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    graph.to(device)
    node_mask, edge_mask, cumulative_scores = (
        el.cpu() for el in prune_graph(graph, node_threshold, edge_threshold)
    )
    graph.to("cpu")

    n_features = len(graph.selected_features)
    n_layers = graph.cfg.n_layers
    n_pos = graph.n_pos
    error_end = n_features + n_layers * n_pos
    token_end = error_end + n_pos

    # --- Build node metadata ---
    selected_idx = node_mask.nonzero().squeeze(-1).tolist()
    if isinstance(selected_idx, int):
        selected_idx = [selected_idx]

    # Sort by influence score (descending) and cap
    selected_idx.sort(key=lambda i: -cumulative_scores[i].item())
    selected_idx = selected_idx[:max_nodes]

    node_meta = {}  # idx -> dict(label, layer_f, pos, kind)
    for idx in selected_idx:
        score = float(cumulative_scores[idx])
        if idx < n_features:
            layer, pos, feat = graph.active_features[graph.selected_features[idx]].tolist()
            label = f"F{int(feat)}\nL{int(layer)}:T{int(pos)}"
            node_meta[idx] = dict(label=label, layer_f=int(layer), pos=int(pos),
                                  kind="feature", score=score)
        elif idx < error_end:
            rel = idx - n_features
            layer, pos = divmod(rel, n_pos)
            label = f"err\nL{layer}:T{pos}"
            node_meta[idx] = dict(label=label, layer_f=layer, pos=pos,
                                  kind="error", score=score)
        elif idx < token_end:
            pos = idx - error_end
            try:
                tok = graph.input_string.split()[pos] if pos < len(graph.input_string.split()) else f"T{pos}"
            except Exception:
                tok = f"T{pos}"
            label = f'"{tok}"\n[{pos}]'
            node_meta[idx] = dict(label=label, layer_f=-1, pos=pos,
                                  kind="token", score=score)
        else:
            logit_pos = idx - token_end
            if logit_pos < len(graph.logit_targets):
                tok = graph.logit_targets[logit_pos].token_str
            else:
                tok = f"logit{logit_pos}"
            label = f'[{tok}]'
            node_meta[idx] = dict(label=label, layer_f=n_layers, pos=0,
                                  kind="logit", score=score)

    # --- Build NetworkX graph ---
    G = nx.DiGraph()
    idx_set = set(selected_idx)
    for idx in selected_idx:
        G.add_node(idx)

    edge_rows, edge_cols = edge_mask.nonzero(as_tuple=True)
    edge_weights = {}
    adj = graph.adjacency_matrix
    for dst, src in zip(edge_rows.tolist(), edge_cols.tolist()):
        if dst in idx_set and src in idx_set:
            w = float(adj[dst, src])
            G.add_edge(src, dst, weight=w)
            edge_weights[(src, dst)] = w

    # --- Layout: layer-based y, position-based x ---
    pos_layout = {}
    layer_buckets: dict[int, list[int]] = {}
    for idx, m in node_meta.items():
        lf = m["layer_f"]
        layer_buckets.setdefault(lf, []).append(idx)

    for lf, nodes_in_layer in layer_buckets.items():
        nodes_in_layer.sort(key=lambda i: node_meta[i]["pos"])
        n = len(nodes_in_layer)
        for j, idx in enumerate(nodes_in_layer):
            x = (j - (n - 1) / 2) * 1.5
            y = lf * 2.0
            pos_layout[idx] = (x, y)

    # --- Colors ---
    color_map = {
        "token": "#4C72B0",
        "error": "#DD8452",
        "feature": "#55A868",
        "logit": "#C44E52",
    }
    node_colors = [color_map.get(node_meta[i]["kind"], "#999999") for i in G.nodes()]
    node_sizes = [max(300, 600 * node_meta[i]["score"]) for i in G.nodes()]

    # Edge widths proportional to |weight|
    if edge_weights:
        max_w = max(abs(w) for w in edge_weights.values()) or 1.0
    else:
        max_w = 1.0
    edge_list = list(G.edges())
    edge_widths = [max(0.3, 3.0 * abs(edge_weights.get(e, 0.0)) / max_w) for e in edge_list]
    edge_colors = [
        "#CC0000" if edge_weights.get(e, 0.0) < 0 else "#006600"
        for e in edge_list
    ]

    # --- Plot ---
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor("#f8f8f8")
    fig.patch.set_facecolor("#f8f8f8")

    nx.draw_networkx_edges(
        G, pos_layout, ax=ax,
        edgelist=edge_list,
        width=edge_widths,
        edge_color=edge_colors,
        arrows=True,
        arrowsize=10,
        alpha=0.6,
        connectionstyle="arc3,rad=0.05",
    )
    nx.draw_networkx_nodes(
        G, pos_layout, ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        alpha=0.9,
    )
    nx.draw_networkx_labels(
        G, pos_layout, ax=ax,
        labels={i: node_meta[i]["label"] for i in G.nodes()},
        font_size=6,
        font_color="white",
    )

    # --- Legend and labels ---
    legend_patches = [
        mpatches.Patch(color=v, label=k.title()) for k, v in color_map.items()
    ]
    ax.legend(handles=legend_patches, loc="upper left", fontsize=9)

    # Layer axis labels on right side
    for lf in sorted(layer_buckets.keys()):
        if lf == -1:
            lbl = "Input"
        elif lf == n_layers:
            lbl = "Target"
        else:
            lbl = f"Layer {lf}"
        xs = [pos_layout[i][0] for i in layer_buckets[lf]]
        y = lf * 2.0
        ax.text(max(xs) + 1.2, y, lbl, va="center", fontsize=8, color="#444")

    ax.set_title(title or f'Probe Attribution Graph: "{graph.input_string}"', fontsize=11)
    ax.axis("off")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    return fig


# ---------------------------------------------------------------------------
# Interactive circuit-tracer web frontend
# ---------------------------------------------------------------------------

def serve_graph(
    graph: "Graph",
    output_dir: str | None = None,
    *,
    slug: str = "cta_graph",
    port: int = 8032,
    scan: str | None = None,
    node_threshold: float = 0.8,
    edge_threshold: float = 0.98,
    colab: bool | None = None,
):
    """Serve the attribution graph via the circuit-tracer interactive frontend.

    Creates the JSON graph files, starts a local HTTP server, and opens
    the visualization in a browser (or Colab iframe).

    Args:
        graph: Loaded attribution Graph.
        output_dir: Directory where JSON graph files will be written.
                    Defaults to a temp directory.
        slug: Identifier for the graph file (appears in the URL).
        port: Port for the local HTTP server.
        scan: Transcoder scan identifier. Defaults to ``graph.scan`` if set,
              otherwise uses ``"local-clt"``.
        node_threshold: Fraction of influence to retain.
        edge_threshold: Fraction of influence for edges.
        colab: Whether to use Colab iframe display. Auto-detected if None.

    Returns:
        Server object (call ``.stop()`` to shut it down).
    """
    from circuit_tracer.utils.create_graph_files import create_graph_files
    from circuit_tracer.frontend.local_server import serve

    # Resolve output dir
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="cta_graph_")
    output_dir = str(Path(output_dir).resolve())
    os.makedirs(output_dir, exist_ok=True)

    # Resolve scan
    effective_scan = scan or (graph.scan if graph.scan is not None else "local-clt")

    print(f"Creating graph files in {output_dir}...")
    create_graph_files(
        graph,
        slug=slug,
        output_path=output_dir,
        scan=effective_scan,
        node_threshold=node_threshold,
        edge_threshold=edge_threshold,
    )
    print(f"  Graph JSON written: {output_dir}/{slug}.json")

    # Start server
    server = serve(data_dir=output_dir, port=port)
    url = f"http://localhost:{port}/?slug={slug}"
    print(f"Server started at {url}")

    # Detect Colab
    if colab is None:
        try:
            import google.colab  # noqa: F401
            colab = True
        except ImportError:
            colab = False

    if colab:
        _display_colab(port, slug)
    else:
        try:
            import webbrowser
            webbrowser.open(url)
        except Exception:
            pass
        print(f"Open your browser at: {url}")

    return server


def _display_colab(port: int, slug: str):
    """Display the circuit-tracer UI in a Colab output cell via port tunnel."""
    try:
        from google.colab.output import serve_kernel_port_as_iframe
        serve_kernel_port_as_iframe(port, path=f"/?slug={slug}", height=700, cache_in_notebook=True)
    except Exception as e:
        print(f"Could not embed iframe: {e}")
        print(f"Run this in your browser: http://localhost:{port}/?slug={slug}")


# ---------------------------------------------------------------------------
# Summary text table
# ---------------------------------------------------------------------------

def print_graph_summary(graph: "Graph", top_n: int = 20):
    """Print a text table of the top contributing nodes in the graph.

    Args:
        graph: Loaded attribution Graph.
        top_n: Number of top nodes to show.
    """
    from circuit_tracer.graph import prune_graph

    device = "cuda" if torch.cuda.is_available() else "cpu"
    graph.to(device)
    node_mask, _, cumulative_scores = (
        el.cpu() for el in prune_graph(graph, node_threshold=0.9, edge_threshold=0.99)
    )
    graph.to("cpu")

    n_features = len(graph.selected_features)
    n_layers = graph.cfg.n_layers
    n_pos = graph.n_pos
    error_end = n_features + n_layers * n_pos
    token_end = error_end + n_pos

    selected = node_mask.nonzero().squeeze(-1).tolist()
    if isinstance(selected, int):
        selected = [selected]
    selected.sort(key=lambda i: -float(cumulative_scores[i]))
    selected = selected[:top_n]

    print(f"\nTop {len(selected)} nodes (prompt: {graph.input_string!r})")
    print(f"{'#':>3}  {'Kind':>8}  {'Layer':>6}  {'Pos':>4}  {'FeatIdx':>8}  {'Score':>8}")
    print("-" * 50)
    for rank, idx in enumerate(selected, 1):
        score = float(cumulative_scores[idx])
        if idx < n_features:
            layer, pos, feat = graph.active_features[graph.selected_features[idx]].tolist()
            kind = "feature"
            print(f"{rank:>3}  {kind:>8}  {int(layer):>6}  {int(pos):>4}  {int(feat):>8}  {score:>8.4f}")
        elif idx < error_end:
            rel = idx - n_features
            layer, pos = divmod(rel, n_pos)
            print(f"{rank:>3}  {'error':>8}  {layer:>6}  {pos:>4}  {'':>8}  {score:>8.4f}")
        elif idx < token_end:
            pos = idx - error_end
            print(f"{rank:>3}  {'embed':>8}  {'input':>6}  {pos:>4}  {'':>8}  {score:>8.4f}")
        else:
            logit_pos = idx - token_end
            tok = graph.logit_targets[logit_pos].token_str if logit_pos < len(graph.logit_targets) else "?"
            print(f"{rank:>3}  {'logit':>8}  {'out':>6}  {'':>4}  {tok:>8}  {score:>8.4f}")
