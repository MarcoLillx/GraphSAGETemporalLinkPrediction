"""Audit completed dual-scenario generation and export final networks as CSV.
No model loading, training, scoring, or documentation-directory dependency.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, tempfile
from pathlib import Path
import numpy as np

from .utils import sha256

REAL, GROUP, REAL_EDGES = 27002, 3300, 820909
CATS = ('previous_synthetic_to_new_synthetic', 'new_synthetic_to_previous_synthetic',
        'new_synthetic_to_new_synthetic', 'real_to_new_synthetic', 'new_synthetic_to_real')
PLAN_SHA = '2ee77c2be11738e76ba7613859692bf4cb96cef08fc0e25df66c8642985ec695'
ROOT = Path(__file__).resolve().parents[1]

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def digest(p):
    """Fingerprint an archive or manifest using the shared file hash helper."""
    return sha256(p)

def read_json(p):
    return json.loads(p.read_text(encoding='utf-8'))

def keys(p, n):
    return p[:, 0]*n+p[:, 1]

def plan_dimensions(provenance):
    """Validate the recorded plan; accept the historical archive schema separately."""
    plan = provenance.get('selection_plan')
    if plan is None:
        check(provenance['plan_sha256'] == PLAN_SHA, 'Unknown legacy selection plan')
        return REAL, GROUP, REAL_EDGES
    payload = (json.dumps(plan, indent=2, allow_nan=False) + '\n').encode('utf-8')
    check(hashlib.sha256(payload).hexdigest() == provenance['plan_sha256'], 'Selection plan hash mismatch')
    check(plan['shared_artifacts'] == provenance['shared_artifacts'], 'Plan input provenance mismatch')
    ref, config = plan['real_reference'], plan['configuration']
    real, group, edges = ref['nodes'], config['new_users_per_snapshot'], ref['directed_edges']
    check(all(type(v) is int for v in (real, group, edges)) and real >= 2 and group > 0
          and 0 <= edges <= real * (real - 1), 'Invalid selection plan dimensions')
    den = real * (real - 1)
    check(ref['possible_ordered_pairs'] == ref['density_denominator'] == den
          and ref['density_numerator'] == edges and ref['density'] == edges / den,
          'Invalid density reference')
    check(plan['protocol'] == 'synthetic_dual_scenario_density_budget_v1'
          and config['number_of_snapshots'] == len(plan['snapshots']) == 3,
          'Invalid admission protocol')
    for stage, item in enumerate(plan['snapshots'], 1):
        counts = [(stage-1)*group*group]*2 + [group*(group-1), real*group, real*group]
        budgets = [(2*edges*c+den)//(2*den) for c in counts]
        check(item['snapshot'] == stage and item['new_synthetic_users'] == group
              and item['total_synthetic_users'] == group*stage
              and item['candidate_counts'] == dict(zip(CATS, counts))
              and item['category_budgets'] == dict(zip(CATS, budgets)), 'Invalid recorded category budget')
    return real, group, edges


def audit(root):
    """Check both scenario chains, their budgets, node order and selected arcs."""
    results = {}
    common = None
    reference = None
    environment = None
    for scenario in 'AB':
        prev = None
        parts = []
        old_ids = None
        for stage in (1, 2, 3):
            folder = root/f'scenario_{scenario}'/f'S{stage}'
            mp = folder/'manifest.json'
            m = read_json(mp)
            path = folder/'selected_edges.npz'
            real_count, group, real_edges = plan_dimensions(m['provenance'])
            n = real_count+group*stage
            start = n-group
            check(m['protocol'] == 'synthetic_dual_scenario_generation_v1' and m['scenario'] == scenario and m['stage'] == stage, 'Stage metadata mismatch')
            check(m['previous_manifest_sha256'] == prev and digest(path) == m['selected_edges_sha256'], 'Manifest chain or archive hash mismatch')
            check(m['weights_frozen'] is True and m['ground_truth_available'] is False, 'Invalid protocol flags')
            if common is None:
                common = m['provenance']
                environment = (m['device'], m['environment'], m['score_chunk'], m['score_window'])
            check(m['provenance'] == common and (m['device'], m['environment'], m['score_chunk'], m['score_window']) == environment, 'Provenance or runtime mismatch')
            with np.load(path, allow_pickle=False) as d:
                check(set(d.files) == {'node_ids', 'pairs', 'logits', 'category_index'}, 'Invalid archive fields')
                ids, p, s, c = (d[k] for k in ('node_ids', 'pairs', 'logits', 'category_index'))
            check(ids.ndim == 1 and ids.dtype.kind == 'U' and len(ids) == n and len(set(ids)) == n, 'Invalid node IDs')
            if old_ids is not None:
                check(np.array_equal(ids[:len(old_ids)], old_ids), 'Node prefix mismatch')
            if scenario == 'B':
                check(np.array_equal(ids, results['A'][stage-1]['ids']), 'A/B node order mismatch')
            check(p.dtype == np.int64 and p.ndim == 2 and p.shape[1] == 2 and s.dtype == np.float32 and c.dtype == np.int8 and s.shape == c.shape == (len(p),), 'Invalid array shape/type')
            check(np.isfinite(s).all() and np.all((p >= 0)&(p < n)) and np.all(p[:, 0] != p[:, 1]), 'Invalid endpoint or score')
            check(len(np.unique(keys(p, n))) == len(p) and np.all((c >= 0)&(c < 5)) and np.all(c[:-1] <= c[1:]), 'Duplicate pairs or invalid category')
            spans = [
                (real_count, start, start, n),
                (start, n, real_count, start),
                (start, n, start, n),
                (0, real_count, start, n),
                (start, n, 0, real_count)
            ]
            with (folder/'category_summary.csv').open(newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            check(len(rows) == len(m['categories']) == 5, 'Category summary length mismatch')
            for i, (a, b, x, y) in enumerate(spans):
                count = (b-a)*(y-x)-(b-a if (a, b) == (x, y) else 0)
                if scenario == 'A' and i >= 3:
                    count = 0
                den = real_count*(real_count-1)
                budget = (2*real_edges*count+den)//(2*den)
                q = p[c == i]
                z = s[c == i]
                k = keys(q, n)
                check(len(q) == budget and np.all((q[:, 0] >= a)&(q[:, 0] < b)&(q[:, 1] >= x)&(q[:, 1] < y)), 'Category budget or endpoint mismatch')
                check(np.all(z[:-1] >= z[1:]) and np.all((z[:-1] != z[1:])|(k[:-1] < k[1:])), 'Category ranking order mismatch')
                expected = dict(
                    category=CATS[i],
                    candidates=count,
                    selected=budget,
                    min_logit=float(z[-1]) if len(z) else None,
                    max_logit=float(z[0]) if len(z) else None,
                    distinct_sources=len(np.unique(q[:, 0])),
                    distinct_targets=len(np.unique(q[:, 1]))
                )
                check(m['categories'][i] == expected, 'Manifest category mismatch')
                check(all(rows[i][k] == ('' if v is None else str(v)) for k, v in expected.items()), 'CSV category mismatch')
            prev = digest(mp)
            old_ids = ids
            prior_count = sum(len(a['pairs']) for a in parts)
            item = dict(ids=ids, pairs=p, logits=s, cats=c, manifest=m, manifest_sha256=prev)
            parts.append(item)
            cum = np.concatenate([a['pairs'] for a in parts])
            syn = cum[np.all(cum >= real_count, axis=1)]
            mixed = cum[np.any(cum < real_count, axis=1)]
            check(len(np.unique(keys(cum, n))) == len(cum), 'Cross-stage duplicate')
            for k, v in dict(
                real_users=real_count,
                real_edges=real_edges,
                synthetic_users=n-real_count,
                context_edges=real_edges+prior_count,
                new_edges=len(p),
                cumulative_synthetic_edges=len(syn),
                cumulative_mixed_edges=len(mixed),
                total_edges=real_edges+len(cum),
                synthetic_users_with_synthetic_links=len(np.unique(syn))
            ).items():
                check(m[k] == v, 'Manifest count mismatch: '+k)
            if stage == 1 and scenario == 'B':
                check(m['s1_synthetic_edge_sets_match'] is True and np.array_equal(np.sort(keys(syn, n)), np.sort(keys(results['A'][0]['pairs'], n))), 'S1 control failed')
            print(f'[AUDIT OK] {scenario} S{stage}: {len(syn):,} cumulative synthetic; {len(mixed):,} cumulative mixed edges')
        results[scenario] = parts
    return results, common

def load_real(folder, ids, provenance):
    """Verify and load the observed graph in the common index space."""
    real_count, _, real_edges = plan_dimensions(provenance)
    for name in ('graph-G.json', 'graph-id_map.json'):
        check(digest(folder/name) == provenance['real_input_sha256'][name], 'Real graph hash mismatch: '+name)
    mapping = read_json(folder/'graph-id_map.json')
    g = read_json(folder/'graph-G.json')
    check(mapping == {str(v):i for i, v in enumerate(ids[:real_count])}, 'Real ID mapping mismatch')
    check(g['directed'] is True and g['multigraph'] is False and len(g['nodes']) == real_count and {a['id'] for a in g['nodes']} == set(mapping), 'Invalid real graph nodes')
    p = np.asarray([(mapping[e['source']], mapping[e['target']]) for e in g['links']], dtype=np.int64).reshape(-1, 2)
    check(p.shape == (real_edges, 2) and np.all(p[:, 0] != p[:, 1]) and len(np.unique(keys(p, real_count))) == len(p), 'Invalid real graph edges')
    return p

def export_graph(folder, parts, real=None):
    """Write the selected cumulative network and its file fingerprints."""
    real_count, group, real_edges = plan_dimensions(parts[-1]['manifest']['provenance'])
    folder.mkdir()
    ids = parts[-1]['ids']
    mixed = real is not None
    lo = 0 if mixed else real_count
    with (folder/'nodes.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['Id', 'user_type', 'introduced_snapshot'])
        w.writerows((
            v,
            'real' if i < real_count else 'synthetic',
            0 if i < real_count else (i-real_count)//group+1
        ) for i, v in enumerate(ids) if i >= lo)
    count = 0
    with (folder/'edges.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['Source', 'Target', 'Type', 'origin', 'introduced_snapshot', 'category', 'logit'])
        if mixed:
            w.writerows((ids[u], ids[v], 'Directed', 'observed', 0, 'real_to_real', '') for u, v in real)
            count+=len(real)
        for stage, a in enumerate(parts, 1):
            for (u, v), s, c in zip(a['pairs'], a['logits'], a['cats']):
                if mixed or (u >= real_count and v >= real_count):
                    w.writerow((ids[u], ids[v], 'Directed', 'generated', stage, CATS[int(c)], float(s)))
                    count+=1
    final = parts[-1]['manifest']
    expected = final['total_edges'] if mixed else final['cumulative_synthetic_edges']
    check(count == expected, 'Export count mismatch')
    print(f'[EXPORTED] {folder.name}: {len(ids)-lo:,} nodes; {count:,} edges')
    return dict(nodes=len(ids)-lo, edges=count, files={n:digest(folder/n) for n in ('nodes.csv', 'edges.csv')})

def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify-only', action='store_true')
    mode.add_argument('--extract', action='store_true')
    p.add_argument('--generation-dir', type=Path, default=ROOT/'reports/synthetic_generation')
    p.add_argument('--real-dir', type=Path, default=ROOT/'processed/graphsage_temporal/snapshots/Jul_25')
    p.add_argument('--output-dir', type=Path, default=ROOT/'reports/synthetic_networks')
    a = p.parse_args()
    r, prov = audit(a.generation_dir)
    if a.verify_only:
        print('[AUDIT COMPLETE] No outputs written.')
        return
    if a.output_dir.exists():
        raise FileExistsError(a.output_dir)
    real = load_real(a.real_dir, r['B'][-1]['ids'], prov)
    a.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.extract_', dir=a.output_dir.parent) as tmp:
        out = Path(tmp)/'networks'
        out.mkdir()
        g = {
            name: export_graph(out / name, r[sc], real if mix else None)
            for name, sc, mix in [
                ('A_synthetic', 'A', False),
                ('B_synthetic', 'B', False),
                ('B_mixed', 'B', True),
            ]
        }
        m = dict(
            protocol='synthetic_network_extraction_v1',
            source_manifests={s:[x['manifest_sha256'] for x in r[s]] for s in r},
            provenance=prov,
            networks=g
        )
        (out/'manifest.json').write_text(json.dumps(m, indent=2)+'\n', encoding='utf-8')
        if a.output_dir.exists():
            raise FileExistsError(a.output_dir)
        out.rename(a.output_dir)
    print('[EXTRACTION COMPLETE]', a.output_dir)

if __name__ == '__main__':
    main()
