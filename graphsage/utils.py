"""Shared file-provenance, plotting and graph-statistics utilities.

Directed graphs use a simple undirected projection for clustering, Louvain
modularity and shortest paths. Path length is estimated using sampled BFS
sources within the largest weak component, not over the disconnected graph.
This module does not read held-out labels.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np


def sha256(path: str | Path) -> str:
    """Return the SHA-256 digest of a file without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str | Path, document: dict) -> None:
    """Write a JSON document with explicit UTF-8 encoding."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(document, f, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(path: str | Path, rows: list[dict], columns: list[str]) -> None:
    """Write the selected columns using UTF-8 with a byte-order mark."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def directed_network_properties(n: int, edges: Iterable[tuple[int, int]], *,
                                path_sources: int = 32, seed: int = 42) -> dict:
    """Directed graph topology with explicit, scalable conventions.

    Compute Louvain and average clustering on the undirected projection,
    including isolates. Estimate shortest paths using uniformly sampled BFS
    sources in the largest connected component, averaging distances to all
    other nodes in that component, not across the disconnected graph.
    """
    try:
        import networkx as nx
    except ImportError as exc:
        raise RuntimeError('Per topologia: pip install networkx>=3.2') from exc
    if n < 1 or path_sources < 1:
        raise ValueError('Nodi e numero BFS devono essere positivi')
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    g.add_edges_from((int(a), int(b)) for a, b in edges)
    if nx.number_of_selfloops(g):
        raise ValueError('Self-loop non ammessi')
    u = g.to_undirected(as_view=False)
    components = nx.connected_components(u)
    largest = max(components, key=len)
    largest_sorted = np.array(sorted(largest), dtype=np.int64)
    rng = np.random.default_rng(seed)
    samples = np.sort(rng.choice(largest_sorted,
                                 size=min(path_sources, len(largest_sorted)),
                                 replace=False))
    lcc_view = u.subgraph(largest)
    source_means = []
    for src in samples:
        d = nx.single_source_shortest_path_length(lcc_view, int(src))
        if len(d) != len(largest):
            raise AssertionError('La componente non risulta connessa')
        source_means.append(sum(d.values()) / (len(largest) - 1) if len(largest) > 1 else 0.0)

    communities = nx.community.louvain_communities(u, seed=seed, resolution=1.0)
    modularity = nx.community.modularity(u, communities) if u.number_of_edges() else 0.0
    e = g.number_of_edges()
    result = {
        'nodes': n, 'directed_edges': e, 'undirected_edges': u.number_of_edges(),
        'mean_in_degree': e/n, 'mean_out_degree': e/n,
        'mean_total_degree': 2*e/n,
        'isolated_nodes_undirected': nx.number_of_isolates(u),
        'largest_weak_component_nodes': len(largest),
        'avg_shortest_path_estimate_on_undirected_lcc': float(np.mean(source_means)),
        'shortest_path_sampled_sources': len(source_means),
        'shortest_path_source_mean_std': float(np.std(source_means, ddof=1)) if len(source_means)>1 else 0.0,
        'shortest_path_is_exact': len(source_means) == len(largest),
        'modularity_louvain_undirected': float(modularity),
        'louvain_communities': len(communities),
        'avg_clustering_undirected': float(nx.average_clustering(u)),
        'seed': seed,
        'graph_projection': 'simple undirected, reciprocal arcs collapsed',
        'shortest_path_method': 'BFS sources uniform sampled from largest weak component; not full directed APSP',
    }
    return result


def prediction_figure(rows: list[dict], path: str | Path, *, title: str,
                      seed: int = 42, limit: int = 16) -> None:
    """Grafo DEMO di link predetti, non simulazione integrale della rete.

    False = NON OSSERVATO nel periodo di validation, non errore certo eterno.
    Etichette anonime derivate dagli indici del bundle, non ID originali.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import networkx as nx
        from matplotlib.lines import Line2D
    except ImportError as exc:
        raise RuntimeError('Per grafici: pip install matplotlib networkx>=3.2') from exc
    rows = rows[:limit]
    if not rows:
        return
    g = nx.DiGraph()
    node_is_new = {}
    for r in rows:
        u, v = int(r['source_index']), int(r['target_index'])
        g.add_edge(u, v, positive=bool(r['observed_in_validation']), score=float(r['score']))
        node_is_new[u] = bool(r['source_new'])
        node_is_new[v] = bool(r['target_new'])
    nodes = list(g.nodes())
    aliases = {node: f'U{i+1:02d}' for i, node in enumerate(nodes)}
    pos = nx.spring_layout(g, seed=seed, k=1.0 / max(1, np.sqrt(len(nodes))), iterations=100)
    fig, ax = plt.subplots(figsize=(11, 7))
    nx.draw_networkx_nodes(g, pos, ax=ax, nodelist=nodes, node_size=600,
                           node_color=['#ea9e45' if node_is_new[v] else '#477cba' for v in nodes],
                           edgecolors='#ffffff', linewidths=1.3)
    nx.draw_networkx_labels(g, pos, labels=aliases, ax=ax, font_size=8, font_color='white')
    correct = [(u, v) for u, v, d in g.edges(data=True) if d['positive']]
    unknown = [(u, v) for u, v, d in g.edges(data=True) if not d['positive']]
    for edgelist, color in [(correct,'#287d52'), (unknown, '#c46552')]:
        if edgelist:
            nx.draw_networkx_edges(g, pos, ax=ax, edgelist=edgelist,
                                   edge_color=color, arrows=True, arrowsize=18,
                                   node_size=600, width=1.8, alpha=.85,
                                   connectionstyle='arc3,rad=0.07')
    ax.set_title(title + '\nEsempio top-score: frecce = direzione prevista, non intera rete', fontsize=12)
    ax.legend(handles=[
        Line2D([0],[0], marker='o', color='w', markerfacecolor='#ea9e45', markersize=11, label='Nuovo utente'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor='#477cba', markersize=11, label='Utente storico'),
        Line2D([0],[0], color='#287d52', linewidth=2, label='Arco osservato nel periodo'),
        Line2D([0],[0], color='#c46552', linewidth=2, label='Arco non osservato nel periodo'),
    ], loc='lower center', bbox_to_anchor=(0.5,-0.05), ncol=2, frameon=False, fontsize=9)
    ax.axis('off')
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def top_scores_figure(rows: list[dict], path: str | Path, *, title: str, limit: int = 20) -> None:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError as exc:
        raise RuntimeError('Per grafici: pip install matplotlib') from exc
    data = list(rows[:limit])[::-1]
    if not data:
        return
    fig, ax = plt.subplots(figsize=(10, max(4.5, len(data)*.28+.9)))
    y = np.arange(len(data))
    ax.barh(y, [r['score'] for r in data],
            color=['#287d52' if r['observed_in_validation'] else '#c46552' for r in data])
    ax.set_yticks(y, [f"#{r['rank_global']} {r['category']}" for r in data], fontsize=8)
    ax.set_xlabel('Score sigmoid (NON calibrato come probabilita reale)')
    ax.set_xlim(0, 1)
    ax.set_title(title)
    ax.legend(handles=[Patch(color='#287d52', label='Osservato'),
                       Patch(color='#c46552', label='Non osservato')], loc='lower right')
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def _self_test() -> None:
    g = [(0,1),(1,2),(2,0),(2,3)]
    r = directed_network_properties(5,g,path_sources=5,seed=8)
    assert r['nodes'] == 5 and r['directed_edges'] == 4
    assert r['isolated_nodes_undirected'] == 1
    assert abs(r['mean_total_degree'] - 1.6) < 1e-10
    assert abs(r['avg_shortest_path_estimate_on_undirected_lcc'] - 4/3) < 1e-9
    assert r['shortest_path_is_exact']
    print('[OK] Topologia: gradi, cammini su LCC, modularita, clustering')


if __name__ == '__main__':
    _self_test()
