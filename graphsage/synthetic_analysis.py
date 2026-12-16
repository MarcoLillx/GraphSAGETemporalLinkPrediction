"""Read-only structural analysis of the dual-scenario synthetic experiment.
Run from the project root: python -m graphsage.synthetic_analysis --analyze.
Requires NumPy, SciPy, NetworkX and Matplotlib. No training or documentation inputs.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import platform
import tempfile
from pathlib import Path

import networkx as nx
import numpy as np
from scipy import sparse
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .synthetic_extract import audit, load_real, check, digest, read_json, ROOT, plan_dimensions, CATS

SEED = 42
PATH_SOURCES = 32
NAMES = ('A_synthetic', 'B_synthetic', 'B_mixed')
COLORS = {'A_synthetic':'#315e7c', 'B_synthetic':'#b47c43', 'B_mixed':'#27816e', 'Real_T6':'#737373'}
LABELS = {'A_synthetic':'A — Synthetic-only', 'B_synthetic':'B — Synthetic-only', 'B_mixed':'B — Mixed', 'Real_T6':'Real T6'}


def keys(p, n):
    p = np.asarray(p, dtype=np.int64).reshape(-1, 2)
    return p[:, 0] * n + p[:, 1]


def cumulative(parts):
    return np.concatenate([a['pairs'] for a in parts], axis=0)


def synthetic_pairs(parts):
    """Return cumulative synthetic-only arcs in local synthetic index space."""
    real_count, _, _ = plan_dimensions(parts[-1]["manifest"]["provenance"])
    p = cumulative(parts)
    return p[np.all(p >= real_count, axis=1)] - real_count


def verify_exports(network_dir, generation_dir, real_dir):
    """Audit the six generation stages, then check every exported row against them."""
    m = read_json(network_dir/'manifest.json')
    r, provenance = audit(generation_dir)
    check(m['protocol'] == 'synthetic_network_extraction_v1', 'Extraction protocol mismatch')
    check(m['provenance'] == provenance, 'Extraction provenance mismatch')
    check(m['source_manifests'] == {s:[a['manifest_sha256'] for a in r[s]] for s in r}, 'Source manifest mismatch')
    check(set(m['networks']) == set(NAMES), 'Network names mismatch')
    real_count, group, real_edges = plan_dimensions(provenance)
    real = load_real(real_dir, r['B'][-1]['ids'], provenance)
    for name in NAMES:
        sc = name[0]
        mixed = name == 'B_mixed'
        parts = r[sc]
        ids = parts[-1]['ids']
        lo = 0 if mixed else real_count
        folder = network_dir/name
        info = m['networks'][name]
        expected_edges = real_edges+len(cumulative(parts)) if mixed else len(synthetic_pairs(parts))
        check(info['nodes'] == len(ids)-lo and info['edges'] == expected_edges, f'{name}: incorrect manifest counts')
        for f in ('nodes.csv', 'edges.csv'):
            check(digest(folder/f) == info['files'][f], f'{name}: hash mismatch for {f}')
        with (folder/'nodes.csv').open(newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            check(next(reader) == ['Id', 'user_type', 'introduced_snapshot'], 'Node header mismatch')
            for i in range(lo, len(ids)):
                expected = [
                    str(ids[i]),
                    'real' if i < real_count else 'synthetic',
                    str(0 if i < real_count else (i-real_count)//group+1)
                ]
                check(next(reader, None) == expected, f'{name}: node row mismatch at {i}')
            check(next(reader, None) is None, 'Extra node rows')
        with (folder/'edges.csv').open(newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            check(next(reader) == [
                'Source',
                'Target',
                'Type',
                'origin',
                'introduced_snapshot',
                'category',
                'logit'
            ], 'Edge header mismatch')
            if mixed:
                for u, v in real:
                    check(next(reader, None) == [str(ids[u]), str(ids[v]), 'Directed', 'observed', '0', 'real_to_real', ''], 'Observed edge row mismatch')
            for stage, a in enumerate(parts, 1):
                for (u, v), z, c in zip(a['pairs'], a['logits'], a['cats']):
                    if mixed or (u >= real_count and v >= real_count):
                        expected = [
                            str(ids[u]),
                            str(ids[v]),
                            'Directed',
                            'generated',
                            str(stage),
                            CATS[int(c)],
                            str(float(z))
                        ]
                        check(next(reader, None) == expected, f'{name}: generated edge row mismatch')
            check(next(reader, None) is None, 'Extra edge rows')
        print(f'[EXPORT VERIFIED] {name}: {info["nodes"]:,} nodes; {expected_edges:,} edges', flush=True)
    return r, real, m


def degree_gini(deg):
    """Measure inequality of directed total degree, including isolated nodes."""
    d = np.sort(np.asarray(deg, dtype=np.float64))
    n = len(d)
    total = d.sum()
    return float((2*np.dot(np.arange(1, n+1, dtype=float), d)/(n*total))-(n+1)/n) if total else 0.0


def path_estimate(g, component):
    """Mean of source-wise mean BFS distances on the undirected LCC; excludes self."""
    ordered = np.array(sorted(component), dtype=np.int64)
    k = min(PATH_SOURCES, len(ordered))
    if len(ordered) <= 1:
        return 0.0, 0.0, k
    sources = np.random.default_rng(SEED).choice(ordered, size=k, replace=False)
    vals = []
    for u in sources:
        distances = nx.single_source_shortest_path_length(g, int(u))
        check(len(distances) == len(component), 'BFS component mismatch')
        vals.append(sum(distances.values())/(len(component)-1))
    return float(np.mean(vals)), float(np.std(vals)), k


def exact_clustering(g, block=128):
    """Exact mean local clustering using degree-oriented sparse triangle counts.
    Count each triangle at its lowest, middle and highest ranked vertex.
    Blocked sparse products avoid allocating a dense all-pairs matrix.
    """
    n = len(g)
    degrees = np.array([g.degree(i) for i in range(n)], dtype=np.int64)
    order = np.lexsort((np.arange(n), degrees))
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    p = np.asarray(list(g.edges()), dtype=np.int64).reshape(-1, 2)
    if not len(p):
        return 0.0
    q = rank[p]
    lo = q.min(axis=1)
    hi = q.max(axis=1)
    u = sparse.csr_matrix((np.ones(len(p), dtype=np.int64), (lo, hi)), shape=(n, n))
    ut = u.T.tocsr()
    triangles = np.zeros(n, dtype=np.int64)
    for i in range(0, n, block):
        j = min(n, i+block)
        a = u[i:j]
        low_high = a.multiply(a@u)
        triangles[i:j]+=np.asarray(low_high.sum(axis=1)).ravel()
        triangles+=np.asarray(low_high.sum(axis=0)).ravel()
        middle = a.multiply(ut[i:j]@u)
        triangles[i:j]+=np.asarray(middle.sum(axis=1)).ravel()
    d = degrees[order]
    valid = d >= 2
    c = np.zeros(n, dtype=float)
    c[valid] = 2.0*triangles[valid]/(d[valid]*(d[valid]-1))
    check(np.all((c >= 0)&(c <= 1+1e-12)), 'Invalid clustering')
    return float(c.mean())


def describe(n, p, network, snapshot):
    """Compute directed degree statistics and undirected projection metrics."""
    p = np.asarray(p, dtype=np.int64).reshape(-1, 2)
    check(n > 0 and np.all((p >= 0)&(p < n)) and np.all(p[:, 0] != p[:, 1]), 'Invalid graph endpoints')
    k = keys(p, n)
    check(len(np.unique(k)) == len(p), 'Duplicate directed arcs')
    e = len(p)
    indeg = np.bincount(p[:, 1], minlength=n)
    outdeg = np.bincount(p[:, 0], minlength=n)
    deg = indeg+outdeg
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(p.tolist())
    components = list(nx.connected_components(g))
    lcc = max(components, key=lambda x:(len(x), -min(x)))
    print(f'[TOPOLOGY] {network} {snapshot}: {n:,} nodes; {e:,} edges; clustering/Louvain/BFS', flush=True)
    # The unweighted simple undirected projection is used consistently for these properties.
    clustering = exact_clustering(g) if e else 0.0
    print(f'[CLUSTERING OK] {network} {snapshot}: {clustering:.6f}', flush=True)
    if e:
        communities = nx.community.louvain_communities(g, seed=SEED, resolution=1)
        modularity = nx.community.modularity(g, communities, resolution=1)
        community_count = len(communities)
    else:
        modularity = None
        community_count = n
    print(f'[LOUVAIN OK] {network} {snapshot}', flush=True)
    path, sd, path_n = path_estimate(g, lcc)
    reciprocal = int(np.count_nonzero(np.isin(k, keys(p[:, ::-1], n))))
    nonisolated = int(np.count_nonzero(deg))
    topn = max(1, math.ceil(.01*n))
    row = dict(network=network, snapshot=snapshot, nodes=n, directed_edges=e, undirected_edges=g.number_of_edges(),
        density=e/(n*(n-1)) if n > 1 else 0., mean_in_degree=e/n, mean_out_degree=e/n, mean_total_degree=2*e/n,
        median_total_degree=float(np.median(deg)), max_in_degree=int(indeg.max()), max_out_degree=int(outdeg.max()),
        max_total_degree=int(deg.max()), mean_total_degree_nonisolated=2*e/nonisolated if nonisolated else 0.,
        nonisolated_nodes=nonisolated, isolated_nodes=n-nonisolated, user_coverage=nonisolated/n,
        weak_components=len(components), largest_weak_component_nodes=len(lcc), largest_weak_component_fraction=len(lcc)/n,
        reciprocal_directed_edges=reciprocal, edge_reciprocity=reciprocal/e if e else 0.,
        top_one_percent_users=topn, top_one_percent_degree_share=float(np.sort(deg)[-topn:].sum()/(2*e)) if e else 0.,
        total_degree_gini=degree_gini(deg), average_clustering_undirected=float(clustering),
        modularity_louvain_undirected=float(modularity) if modularity is not None else None, louvain_communities=community_count,
        avg_shortest_path_estimate_on_undirected_lcc=path, shortest_path_source_mean_std=sd, shortest_path_sampled_sources=path_n)
    return row, (indeg, outdeg, deg)


def overlap(a, b, n, stage, category='all_synthetic_cumulative'):
    """Compare two edge sets using their intersection and union."""
    x = keys(a, n)
    y = keys(b, n)
    common = len(np.intersect1d(x, y, assume_unique=True))
    union = len(x)+len(y)-common
    return dict(snapshot=f'S{stage}', category=category, edges_A=len(x), edges_B=len(y), common_edges=common,
        exclusive_A=len(x)-common, exclusive_B=len(y)-common, jaccard=common/union if union else None,
        fraction_A_shared=common/len(x) if len(x) else None, fraction_B_shared=common/len(y) if len(y) else None)


def score_summary(parts, scenario):
    out = []
    for stage, a in enumerate(parts, 1):
        for i, cat in enumerate(CATS):
            z = a['logits'][a['cats'] == i].astype(np.float64)
            n = len(z)
            out.append(dict(scenario=scenario, snapshot=f'S{stage}', category=cat, selected=n,
                positive_logits=int(np.count_nonzero(z > 0)), nonnegative_logits=int(np.count_nonzero(z >= 0)),
                min_logit=float(z.min()) if n else None, median_logit=float(np.median(z)) if n else None,
                mean_logit=float(z.mean()) if n else None, max_logit=float(z.max()) if n else None))
    return out


def mixed_coverage(parts):
    """Measure synthetic user participation in internal and mixed edges."""
    real_count, group, _ = plan_dimensions(parts[-1]["manifest"]["provenance"])
    out = []
    for s in (1, 2, 3):
        n = real_count+group*s
        p = cumulative(parts[:s])
        syn = np.all(p >= real_count, axis=1)
        mixed = ~syn
        syn_set = set(p[syn].ravel().tolist())
        mix_set = {int(x) for x in p[mixed].ravel() if x >= real_count}
        both = len(syn_set&mix_set)
        either = len(syn_set|mix_set)
        out.append(dict(snapshot=f'S{s}', synthetic_users=n-real_count, synthetic_link_users=len(syn_set), mixed_link_users=len(mix_set),
            both=both, synthetic_only=len(syn_set)-both, mixed_only=len(mix_set)-both, neither=n-real_count-either,
            any_link_users=either, any_link_fraction=either/(n-real_count), real_to_synthetic=int(np.count_nonzero(p[:, 0] < real_count)),
            synthetic_to_real=int(np.count_nonzero(p[:, 1] < real_count))))
    return out


def write_csv(path, rows):
    check(len(rows) > 0, 'Empty CSV')
    fields = list(rows[0]);
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def figures(out, rows, degree_arrays, overlaps, coverage, graphs):
    # CCDF denominator includes isolated users; log axes start at degree 1.
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
    for i, ax in enumerate(axs):
        for name, d in degree_arrays.items():
            hist = np.bincount(d[i])
            x = np.arange(1, len(hist))
            ccdf = np.cumsum(hist[::-1])[::-1][1:]/len(d[i]);
            if len(x):
                ax.step(x, ccdf, where='post', label=LABELS[name], color=COLORS[name], linewidth=1.5)
        ax.set(
            xscale='log',
            yscale='log',
            xlabel=['In-degree', 'Out-degree', 'Total degree'][i],
            ylabel='Fraction with degree ≥ k' if i == 0 else ''
        )
        ax.grid(alpha=.2, which='both')
    axs[0].legend(fontsize=7)
    savefig(fig, out/'degree_ccdf.png')
    fig, ax = plt.subplots(figsize=(6.3, 4))
    x = np.arange(1, 4)
    for name in NAMES[:2]:
        a = [r for r in rows if r['network'] == name]
        ax.plot(x, [100*r['user_coverage'] for r in a], 'o-', label=LABELS[name], color=COLORS[name])
    ax.plot(
        x,
        [100*r['any_link_fraction'] for r in coverage],
        's--',
        color=COLORS['B_mixed'],
        label='B — Synthetic users with any link'
    )
    ax.set(xticks=x, xticklabels=['S1', 'S2', 'S3'], ylim=(0, 100), ylabel='Non-isolated synthetic users (%)')
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    savefig(fig, out/'user_coverage.png')
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    o = [r for r in overlaps if r['category'] == 'all_synthetic_cumulative']
    ax.plot(x, [100*r['jaccard'] if r['jaccard'] is not None else np.nan for r in o], 'o-', color='#315e7c')
    ax.set(xticks=x, xticklabels=['S1', 'S2', 'S3'], ylim=(0, 105), ylabel='Edge-set Jaccard similarity (%)')
    ax.grid(alpha=.2)
    savefig(fig, out/'edge_overlap.png')
    # Actual induced subgraphs on the same deterministic, deliberately degree-biased node sample.
    a, b = graphs
    n = len(degree_arrays['A_synthetic'][2])
    d = degree_arrays['A_synthetic'][2]+degree_arrays['B_synthetic'][2];
    hubs = np.lexsort((np.arange(n), -d))[:min(20, n)]
    pool = np.setdiff1d(np.arange(n), hubs)
    extra = np.random.default_rng(SEED).choice(pool, size=min(100, len(pool)), replace=False)
    sample = np.sort(np.concatenate((hubs, extra)))
    ga = nx.Graph()
    gb = nx.Graph();
    for g, p in [(ga, a), (gb, b)]:
        g.add_nodes_from(map(int, sample))
        mask = np.isin(p[:, 0], sample)&np.isin(p[:, 1], sample)
        g.add_edges_from(p[mask].tolist())
    union = nx.compose(ga, gb)
    pos = nx.spring_layout(union, seed=SEED, iterations=100)
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.2))
    for ax, g, name in zip(axs, [ga, gb], NAMES[:2]):
        nx.draw_networkx_edges(g, pos, ax=ax, alpha=.27, width=.7, edge_color=COLORS[name])
        nx.draw_networkx_nodes(g, pos, ax=ax, node_size=14, node_color=COLORS[name])
        ax.set_title(f'{LABELS[name]}\n{g.number_of_edges()} undirected edges in sample', fontsize=10)
        ax.set_axis_off()
    fig.suptitle(f'Actual induced subgraphs — shared {len(sample)}-node sample\nTop combined-degree users + seeded random users; not representative', fontsize=11)
    savefig(fig, out/'sampled_networks.png')
    return sample.tolist()


def run_analysis(r, real, out):
    real_count, group, _ = plan_dimensions(r["A"][-1]["manifest"]["provenance"])
    rows = []
    overlap_rows = []
    degree_arrays = {}
    all_scores = []
    for s in 'AB':
        for stage in (1, 2, 3):
            p = synthetic_pairs(r[s][:stage])
            name = f'{s}_synthetic'
            row, deg = describe(group*stage, p, name, f'S{stage}')
            rows.append(row)
            if stage == 3:
                degree_arrays[name] = deg
        all_scores+=score_summary(r[s], s)
    for stage in (1, 2, 3):
        n = group*stage
        a = synthetic_pairs(r['A'][:stage])
        b = synthetic_pairs(r['B'][:stage])
        overlap_rows.append(overlap(a, b, n, stage))
        for i, cat in enumerate(CATS[:3]):
            x = r['A'][stage-1]
            y = r['B'][stage-1]
            aa = x['pairs'][x['cats'] == i]-real_count
            bb = y['pairs'][y['cats'] == i]-real_count
            o = overlap(aa, bb, n, stage, cat)
            overlap_rows.append(o)
            if i == 2:
                check(o['common_edges'] == o['edges_A'] == o['edges_B'], f'S{stage}: new-to-new control failed')
    for name, n, p in [('Real_T6', real_count, real), ('B_mixed', real_count+3*group, np.concatenate((real, cumulative(r['B']))))]:
        row, deg = describe(n, p, name, 'T6' if name == 'Real_T6' else 'S3')
        rows.append(row)
        degree_arrays[name] = deg
    coverage = mixed_coverage(r['B'])
    write_csv(out/'network_metrics.csv', rows)
    write_csv(out/'edge_overlap.csv', overlap_rows)
    write_csv(out/'mixed_user_coverage.csv', coverage)
    write_csv(out/'score_summary.csv', all_scores)
    degree_rows = []
    for name, ds in degree_arrays.items():
        for label, d in zip(('in', 'out', 'total'), ds):
            hist = np.bincount(d)
            for k, count in enumerate(hist):
                if count:
                    degree_rows.append(dict(
                        network=name,
                        degree_type=label,
                        degree=k,
                        count=int(count),
                        fraction=int(count)/len(d)
                    ))
    write_csv(out/'degree_distribution.csv', degree_rows)
    sample = figures(out, rows, degree_arrays, overlap_rows, coverage, [synthetic_pairs(r[s]) for s in 'AB'])
    return sample


def self_test():
    p = np.array([[0, 1], [1, 0], [1, 2]], dtype=np.int64)
    row, _ = describe(4, p, 'test', 'test')
    check(row['nodes'] == 4 and row['isolated_nodes'] == 1 and row['weak_components'] == 2 and row['largest_weak_component_nodes'] == 3, 'Component test failed')
    check(abs(row['edge_reciprocity']-2/3) < 1e-12 and abs(row['mean_total_degree']-1.5) < 1e-12, 'Degree/reciprocity test failed')
    check(abs(row['avg_shortest_path_estimate_on_undirected_lcc']-4/3) < 1e-12, 'Path test failed')
    check(row['average_clustering_undirected'] == 0., 'Clustering test failed')
    o = overlap(p, np.array([[0, 1], [2, 1]]), 4, 1)
    check(o['common_edges'] == 1 and o['jaccard'] == .25, 'Overlap test failed')
    check(abs(degree_gini([0, 0, 2, 2])-.5) < 1e-12, 'Gini test failed')
    for seed in range(5):
        g = nx.gnp_random_graph(45, .2, seed=seed)
        check(abs(exact_clustering(g, block=7)-nx.average_clustering(g)) < 1e-12, 'Sparse clustering equivalence failed')
    q, _ = describe(3, np.empty((0, 2), dtype=np.int64), 'empty', 'test')
    check(q['isolated_nodes'] == 3 and q['modularity_louvain_undirected'] is None, 'Empty graph test failed')
    print('[SELF-TEST OK] Degree, reciprocity, components, BFS, clustering, Jaccard, Gini and empty graph. No project data read.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--verify-only', action='store_true')
    mode.add_argument('--analyze', action='store_true')
    p.add_argument('--network-dir', type=Path, default=ROOT/'reports/synthetic_networks')
    p.add_argument('--generation-dir', type=Path, default=ROOT/'reports/synthetic_generation')
    p.add_argument('--real-dir', type=Path, default=ROOT/'processed/graphsage_temporal/snapshots/Jul_25')
    p.add_argument('--output-dir', type=Path, default=ROOT/'reports/synthetic_analysis')
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if a.analyze and a.output_dir.exists():
        raise FileExistsError(a.output_dir)
    r, real, m = verify_exports(a.network_dir, a.generation_dir, a.real_dir)
    if a.verify_only:
        print('[VERIFICATION COMPLETE] No outputs written.')
        return
    a.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.analysis_', dir=a.output_dir.parent) as tmp:
        out = Path(tmp)/'analysis'
        out.mkdir()
        sample = run_analysis(r, real, out)
        manifest = dict(
            protocol='synthetic_network_analysis_v1',
            extraction_manifest_sha256=digest(a.network_dir/'manifest.json'),
            source_manifests=m['source_manifests'],
            provenance=m['provenance'],
            analysis_code_sha256=digest(Path(__file__)),
            environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, networkx=nx.__version__, matplotlib=matplotlib.__version__),
            seed=SEED,
            path_sources=PATH_SOURCES,
            path_method='mean of source-wise BFS mean distances on largest undirected component; self excluded',
            projection='simple undirected, reciprocal arcs collapsed; clustering includes isolates; Louvain resolution 1',
            reciprocity_definition='fraction of directed arcs with reverse arc present',
            degree_distribution='all nodes, including isolates',
            sampled_network_node_indices=sample,
            sample_definition='top 20 combined total degree plus up to 100 seeded random remaining users; induced undirected subgraphs, shared layout; not representative',
            ground_truth_available=False,
            files={x.name:digest(x) for x in sorted(out.iterdir())}
        )
        (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
        check(not a.output_dir.exists(), 'Output already exists')
        out.rename(a.output_dir)
    print('[ANALYSIS COMPLETE]', a.output_dir)

if __name__ == '__main__':
    main()
