"""Read-only analysis of frozen GraphSAGE feature dependence; no new graph or training.
Selected and non-selected candidates are not truth labels. Permutation rankings
are conditional on a fixed sampled panel, never full-candidate rankings.
"""
from __future__ import annotations
import argparse, csv, json, tempfile
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from . import synthetic_generation as gen, synthetic_transfer as st, synthetic_extract as ext
from .models import PROJECT_ROOT
from .synthetic_analysis import verify_exports
from .supervised_train import resolve_device, _model_fingerprint
from .utils import sha256

SEEDS = (42, 43, 44)
PANEL = 2048
REPRO_TOL = 1e-3
OUT = PROJECT_ROOT/'reports/synthetic_feature_analysis'

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def key(p, n):
    return p[:, 0]*n+p[:, 1]

def sample_nonselected(span, excluded, count, n, rng):
    """Uniform distinct eligible pairs, without replacement, excluding selections."""
    total = gen.candidate_count(span)
    check(count <= total-len(excluded), 'Insufficient controls')
    seen = set(map(int, excluded))
    rows = []
    while len(rows) < count:
        p = gen.decode_ordinals(span, rng.integers(total, size=max(64, 2*(count-len(rows)))))
        for pair, k in zip(p, key(p, n)):
            if int(k) not in seen:
                seen.add(int(k))
                rows.append(pair)
                if len(rows) == count:
                    break
    return np.asarray(rows, dtype=np.int64).reshape(-1, 2)

def matched_controls(p, span, excluded, n, rng):
    """One uniformly drawn eligible non-selected target per selected source; replacement."""
    (a, b), (c, d) = span
    forbidden = set(map(int, excluded))
    by_source = {}
    for k in forbidden:
        by_source[k//n] = by_source.get(k//n, 0)+1
    check(all(d-c-int(c <= int(u) < d) > by_source.get(int(u), 0) for u in np.unique(p[:, 0])), 'No available source-matched control')
    out = p.copy()
    for i, u in enumerate(p[:, 0]):
        while True:
            v = int(rng.integers(c, d))
            if u != v and int(u)*n+v not in forbidden:
                out[i, 1] = v
                break
    return out

def cosine(x, p):
    """Cosine on input features, not a learned semantic ground truth."""
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1)
    check(np.all(norms > 0), 'Zero feature norm; cosine undefined')
    x = x/norms[:, None]
    out = []
    for i in range(0, len(p), 4096):
        q = p[i:i+4096]
        out.append(np.einsum('ij,ij->i', x[q[:, 0]], x[q[:, 1]]))
    return np.clip(np.concatenate(out), -1, 1)

@torch.inference_mode()
def score(model, z, p):
    out = np.concatenate([model.score_logits(z, torch.from_numpy(np.ascontiguousarray(p[i:i+gen.CHUNK])).to(z.device)).cpu().numpy() for i in range(0, len(p), gen.CHUNK)])
    check(np.isfinite(out).all(), 'Nonfinite scores')
    return out

def stats(x):
    return dict(
        n=len(x),
        mean=float(np.mean(x)),
        std=float(np.std(x)),
        median=float(np.median(x)),
        q05=float(np.quantile(x, .05)),
        q95=float(np.quantile(x, .95))
    )

def rank_stats(p, base, changed, n, k):
    """Compare original and perturbed scores within the same candidate panel."""
    d = changed.astype(np.float64)-base.astype(np.float64)
    corr = float(spearmanr(base, changed).statistic) if np.ptp(base) > 0 and np.ptp(changed) > 0 else None
    keys = key(p, n)
    a = np.lexsort((keys, -base))[:k]
    b = np.lexsort((keys, -changed))[:k]
    common = len(np.intersect1d(a, b))
    return dict(
        n=len(p),
        mean_abs_logit_change=float(np.abs(d).mean()),
        mean_signed_logit_change=float(d.mean()),
        spearman=corr,
        panel_top_k=k,
        common_top_k=common,
        panel_top_k_jaccard=common/(2*k-common)
    )

def write_csv(path, rows):
    check(bool(rows), 'Empty output '+path.name)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def verify_inputs(a):
    plan, real, model, scaler, prov = gen.load_inputs(a)
    results, observed, extraction = verify_exports(a.extraction_dir, a.generation_dir,
                                                  a.data_root/'snapshots'/st.SNAPSHOT)
    archived = extraction['provenance']
    # Source fingerprints describe the historical producer, not the current reader.
    # Legacy archives contain only the plan digest, already validated by audit.
    ignored = {'code_sha256'}
    if 'selection_plan' not in archived:
        ignored.add('selection_plan')
    check({k:v for k, v in prov.items() if k not in ignored} ==
          {k:v for k, v in archived.items() if k not in ignored},
          'Generation provenance differs from model or inputs')
    check(np.array_equal(observed, real.edge_index.T.numpy()), 'Real adjacency differs')
    for stage in (1, 2, 3):
        ids, _ = gen.load_syn(a, stage)
        check(np.array_equal(np.asarray(real.node_ids+ids), results['A'][stage-1]['ids']), 'Feature/generation IDs differ')
    return real, model, scaler, results, archived

def semantic(model, z, x, scaler, entry, real, n, group, out):
    """Compare selected S1 links with uniform and source-matched controls."""
    p = entry['pairs'][entry['cats'] == 2]
    logged = entry['logits'][entry['cats'] == 2]
    span = gen.spans(real, group, 1)[2]
    excluded = key(p, n)
    check(len(p) > 0, "S1 has no selected synthetic edges; semantic analysis is undefined")
    rng = np.random.default_rng(42)
    groups = {
        'selected':p,
        'uniform_nonselected':sample_nonselected(span, excluded, len(p), n, rng),
        'source_matched_nonselected':matched_controls(p, span, excluded, n, rng)
    }
    rows = []
    summary = []
    data = {}
    error = 0.
    raw = x.numpy()
    norm = scaler.transform(x).numpy()
    for label, q in groups.items():
        rawcos = cosine(raw, q-real)
        normcos = cosine(norm, q-real)
        logits = score(model, z, q)
        if label == 'selected':
            error = float(np.max(np.abs(logits-logged)))
            check(error <= REPRO_TOL, f'S1 archived logits mismatch: {error}')
        data[label] = (q, rawcos, normcos, logits)
        for metric, values in [('raw_cosine', rawcos), ('T6_standardized_cosine', normcos), ('logit', logits)]:
            summary.append(dict(group=label, metric=metric, **stats(values)))
        for (u, v), rc, nc, l in zip(q, rawcos, normcos, logits):
            rows.append(dict(
                group=label,
                source=entry['ids'][u],
                target=entry['ids'][v],
                raw_cosine=rc,
                standardized_cosine=nc,
                logit=float(l),
                sigmoid=float(1/(1+np.exp(-float(l))))
            ))
    write_csv(out/'semantic_pairs.csv', rows)
    write_csv(out/'semantic_summary.csv', summary)
    return data, error

def permutation(model, scaler, real_x, syn_x, real_edges, parts, stage, device, real, group, permutations=SEEDS):
    """Re-score fixed panels after permuting features within admission groups."""
    entry = parts[stage-1]
    n = real+len(syn_x)
    context = np.concatenate([real_edges, *[v['pairs'] for v in parts[:stage-1]]])
    check(np.all(context < real+group*(stage-1)), 'Arrival nodes not isolated')
    z = gen.encode(model, scaler, real_x, syn_x, context, device)
    panels = {}
    baseline_errors = []
    for c, span in enumerate(gen.spans(real, group, stage)[:3]):
        mask = entry['cats'] == c
        p = entry['pairs'][mask]
        logged = entry['logits'][mask]
        if not len(p):
            continue
        rng = np.random.default_rng(1000+stage*10+c)
        size = min(PANEL, len(p), gen.candidate_count(span)-len(p))
        if size == 0:
            continue
        ix = rng.choice(len(p), size, replace=False)
        selected = p[ix]
        controls = sample_nonselected(span, key(p, n), size, n, rng)
        q = np.concatenate([selected, controls])
        base = score(model, z, q)
        err = float(np.max(np.abs(base[:size]-logged[ix])))
        baseline_errors.append(err)
        check(err <= REPRO_TOL, f'Archived baseline mismatch S{stage} category {c}: {err}')
        panels[c] = (q, base, size)
    del z
    rows = []
    details = []
    for seed in permutations:
        # Within-admission-group shuffle preserves the stage-specific feature distribution
        # of every introduction group, but breaks its association with node identity.
        rng = np.random.default_rng(seed)
        perm = np.concatenate([rng.permutation(group)+i for i in range(0, len(syn_x), group)])
        z = gen.encode(model, scaler, real_x, syn_x[perm], context, device)
        for c, (q, base, size) in panels.items():
            new = score(model, z, q)
            rows.append(dict(
                stage=stage,
                category=gen.CATS[c],
                seed=seed,
                selected_panel=size,
                nonselected_panel=size,
                **rank_stats(q, base, new, n, size)
            ))
            for i, ((u, v), b, l) in enumerate(zip(q, base, new)):
                details.append(dict(
                    stage=stage,
                    category=gen.CATS[c],
                    seed=seed,
                    source=entry['ids'][u],
                    target=entry['ids'][v],
                    originally_selected=i < size,
                    baseline_logit=float(b),
                    permuted_logit=float(l)
                ))
        del z
    return rows, details, max(baseline_errors, default=None)

def requested_pair_key(ids, pair):
    """Resolve an optional illustrative pair in the current stable ID space."""
    index = {uid: i for i, uid in enumerate(ids)}
    check(all(uid in index for uid in pair), 'Requested example ID is unavailable')
    return index[pair[0]] * len(ids) + index[pair[1]]


def examples(data, entry, raw_dir, feature_dir, real, out, results, x3, scaler,
             *, reciprocal_example=None, context_example=None):
    selected, sc, nc, sl = data['selected']
    control, cc, cn, cl = data['uniform_nonselected']
    # Deterministic extrema/quantiles within the explicitly sampled control set.
    cases = []
    for label, p, rc, zc, l, ix in [
        ('high_cosine_selected', selected, sc, nc, sl, int(np.argmax(sc))),
        ('low_cosine_selected', selected, sc, nc, sl, int(np.argmin(sc))),
        ('high_cosine_sampled_nonselected', control, cc, cn, cl, int(np.argmax(cc)))
    ]:
        cases.append((label, p[ix], rc[ix], zc[ix], l[ix], label.endswith('_selected') and 'nonselected' not in label))
    ids = list(entry['ids'])
    # Choose the lexicographically first reciprocal pair, if one exists.
    # Both orientations are illustrated, rather than requiring particular IDs.
    selected_keys = key(selected, len(ids))
    reverse_keys = key(selected[:, ::-1], len(ids))
    reciprocal = np.flatnonzero(np.isin(reverse_keys, selected_keys))
    if reciprocal_example is not None:
        requested = requested_pair_key(ids, reciprocal_example)
        reciprocal = reciprocal[selected_keys[reciprocal] == requested]
        check(len(reciprocal) == 1, 'Requested S1 example is not a selected reciprocal pair')
    if len(reciprocal):
        i = int(reciprocal[np.argmin(selected_keys[reciprocal])])
        j = int(np.flatnonzero(selected_keys == reverse_keys[i])[0])
        for ix in (i, j):
            cases.append(('reciprocal_example', selected[ix], sc[ix], nc[ix], sl[ix], True))
    assignment = {}
    with (feature_dir/'user_assignment.csv').open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            assignment[r['synthetic_id']] = r['original_account_id']
    rows = []
    for label, p, rc, zc, l, sel in cases:
        u, v = (ids[int(j)] for j in p)
        rows.append(dict(
            case=label,
            stage=1,
            scenario='A_and_B',
            source=u,
            target=v,
            selected=sel,
            raw_cosine=rc,
            standardized_cosine=zc,
            logit=float(l),
            sigmoid=float(1/(1+np.exp(-float(l))))
        ))
    # Illustrate a common S3 selection with the greatest absolute score change.
    # Both predictions use the same features and frozen model, but different context.
    a, b = results['A'][2], results['B'][2]
    final_ids = a['ids']
    n = len(final_ids)
    pa = np.flatnonzero(np.all(a['pairs'] >= real, axis=1))
    pb = np.flatnonzero(np.all(b['pairs'] >= real, axis=1))
    common, ia, ib = np.intersect1d(key(a['pairs'][pa], n), key(b['pairs'][pb], n),
                                    assume_unique=True, return_indices=True)
    if context_example is not None:
        requested = requested_pair_key(final_ids, context_example)
        keep = common == requested
        check(int(keep.sum()) == 1, 'Requested S3 example is not selected in both scenarios')
        common, ia, ib = common[keep], ia[keep], ib[keep]
    if len(common):
        ia, ib = pa[ia], pb[ib]
        # intersect1d sorts by pair key, so argmax breaks ties deterministically.
        i = int(np.argmax(np.abs(a['logits'][ia].astype(float) - b['logits'][ib])))
        pair = a['pairs'][ia[i]:ia[i]+1]
        u, v = (final_ids[int(j)] for j in pair[0])
        rc = float(cosine(x3.numpy(), pair-real)[0])
        zc = float(cosine(scaler.transform(x3).numpy(), pair-real)[0])
        for scenario, logit in [('A', a['logits'][ia[i]]), ('B', b['logits'][ib[i]])]:
            l = float(logit)
            rows.append(dict(
                case='same_link_different_context',
                stage=3,
                scenario=scenario,
                source=u,
                target=v,
                selected=True,
                raw_cosine=rc,
                standardized_cosine=zc,
                logit=l,
                sigmoid=float(1/(1+np.exp(-l)))
            ))
    # Include only posts available at the time of each illustrated prediction.
    max_stage = {}
    for row in rows:
        for uid in (row['source'], row['target']):
            max_stage[uid] = max(max_stage.get(uid, 0), row['stage'])
    inverse = {assignment[u]:u for u in max_stage}
    posts = []
    for stage in (1, 2, 3):
        with (raw_dir/f'batch_{stage-1}_synthetic.tsv').open(newline='', encoding='utf-8-sig') as f:
            for r in csv.DictReader(f, delimiter='\t'):
                uid = inverse.get(r['account_id'])
                if uid and stage <= max_stage[uid]:
                    posts.append(dict(user_id=uid, post_batch=stage, post_id=r['id'], text=r['content']))
    check(set(max_stage) == {r['user_id'] for r in posts}, 'Missing qualitative post data')
    write_csv(out/'qualitative_pairs.csv', rows)
    write_csv(out/'qualitative_posts.csv', sorted(posts, key=lambda r:(r['user_id'], r['post_batch'], r['post_id'])))

def figures(out, data, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for label, (_, rc, _, _) in data.items():
        x = np.sort(rc)
        ax.plot(x, np.arange(1, len(x)+1)/len(x), label=label.replace('_', ' '))
    ax.set(
        xlabel='Raw DistilBERT cosine similarity',
        ylabel='Empirical cumulative fraction',
        title='S1 — Selected and non-selected candidate pairs'
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'semantic_similarity.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, metric, title in zip(
        axes,
        ['spearman', 'panel_top_k_jaccard'],
        ['Spearman rank correlation', 'Sample-panel top-K Jaccard']
    ):
        for sc in 'AB':
            v = [[r[metric] for r in rows if r['scenario'] == sc and r['stage'] == s and r[metric] is not None] for s in (2, 3)]
            ax.plot([2, 3], [np.mean(x) if x else np.nan for x in v], marker='o', label='Scenario '+sc)
        ax.set(xticks=[2, 3], xlabel='Snapshot', ylabel=title)
        ax.legend()
    fig.suptitle('Within-admission-group feature permutation (mean over categories and seeds)')
    fig.tight_layout()
    fig.savefig(out/'permutation_sensitivity.png', dpi=180)
    plt.close(fig)

def analyze(a):
    if a.output_dir.exists():
        raise FileExistsError(a.output_dir)
    real, model, scaler, results, prov = verify_inputs(a)
    device = resolve_device(a.device)
    model = model.to(device).eval()
    real_count, group, _ = ext.plan_dimensions(prov)
    reciprocal_example = getattr(a, 'reciprocal_example', None)
    context_example = getattr(a, 'context_example', None)
    edges = real.edge_index.T.contiguous().numpy()
    errors = {}
    rows = []
    details = []
    a.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.features_', dir=a.output_dir.parent) as tmp:
        out = Path(tmp)/'analysis'
        out.mkdir()
        _, x = gen.load_syn(a, 1)
        z = gen.encode(model, scaler, real.x, x, edges, device)
        data, errors['S1'] = semantic(model, z, x, scaler, results['A'][0], real_count, real_count+len(x), group, out)
        del z
        _, x3 = gen.load_syn(a, 3)
        examples(data, results['A'][0], a.synthetic_data_dir, a.feature_dir, real_count, out, results, x3, scaler,
                 reciprocal_example=reciprocal_example, context_example=context_example)
        del x3
        print('[SEMANTIC OK] S1 selected, uniform and source-matched controls; textual examples saved', flush=True)
        for stage in (2, 3):
            _, x = gen.load_syn(a, stage)
            for sc in 'AB':
                r, d, e = permutation(model, scaler, real.x, x, edges, results[sc], stage, device, real_count, group)
                rows.extend(dict(scenario=sc, **v) for v in r)
                details.extend(dict(scenario=sc, **v) for v in d)
                errors[f'{sc}_S{stage}'] = e
                error_label = f'{e:.6g}' if e is not None else 'not applicable'
                print(f'[PERMUTATION OK] {sc} S{stage}: {len(r)} category/seed comparisons; max baseline error={error_label}', flush=True)
        check(bool(rows), 'No eligible selected/non-selected permutation panels')
        write_csv(out/'permutation_summary.csv', rows)
        write_csv(out/'permutation_pairs.csv', details)
        figures(out, data, rows)
        check(_model_fingerprint(model) == prov['weights_sha256'], 'Model weights changed')
        m = dict(
            protocol='synthetic_feature_contribution_v1',
            provenance=prov,
            source_manifests={s:[v['manifest_sha256'] for v in results[s]] for s in 'AB'},
            code_sha256=sha256(Path(__file__)),
            device=str(device),
            environment=gen.runtime_environment(),
            seeds=list(SEEDS),
            panel_per_group=PANEL,
            permutation='within_admission_group_synthetic_features_only',
            qualitative_selection='cosine extrema; optional requested pairs, otherwise first reciprocal pair and shared S3 pair with largest absolute logit change, if available',
            requested_reciprocal_example=reciprocal_example,
            requested_context_example=context_example,
            baseline_max_abs_errors=errors,
            baseline_tolerance=REPRO_TOL,
            training=False,
            graph_modified=False,
            ground_truth_available=False,
            files={p.name:sha256(p) for p in sorted(out.iterdir())}
        )
        (out/'manifest.json').write_text(json.dumps(m, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        if a.output_dir.exists():
            raise FileExistsError(a.output_dir)
        out.rename(a.output_dir)
    print('[FEATURE ANALYSIS COMPLETE]', a.output_dir)

def self_test():
    span = ((0, 4), (0, 4))
    p = np.array([[0, 1], [1, 0], [2, 3]], np.int64)
    rng = np.random.default_rng(42)
    q = sample_nonselected(span, key(p, 4), 9, 4, rng)
    check(len(np.unique(key(q, 4))) == 9 and not np.intersect1d(key(q, 4), key(p, 4)).size, 'Uniform control failure')
    q = matched_controls(p, span, key(p, 4), 4, rng)
    check(np.array_equal(q[:, 0], p[:, 0]) and np.all(q[:, 0] != q[:, 1]) and not np.intersect1d(key(q, 4), key(p, 4)).size, 'Matched control failure')
    x = np.array([[1., 0.], [0., 1.], [-1., 0.]])
    check(np.allclose(cosine(x, np.array([[0, 1], [0, 2], [0, 0]])), [0, -1, 1]), 'Cosine failure')
    s = np.array([3., 2., 1.])
    r = rank_stats(p, s, s, 4, 2)
    check(np.isclose(r['spearman'], 1) and r['panel_top_k_jaccard'] == 1 and r['mean_abs_logit_change'] == 0, 'Rank identity failure')
    r = rank_stats(p, s, -s, 4, 1)
    check(np.isclose(r['spearman'], -1) and r['panel_top_k_jaccard'] == 0, 'Rank reversal failure')
    check(requested_pair_key(['a', 'b', 'c'], ('b', 'c')) == 5, 'Example key mismatch')
    try:
        requested_pair_key(['a', 'b'], ('a', 'missing'))
    except ValueError:
        pass
    else:
        raise AssertionError('Unknown example ID accepted')
    print('[SELF-TEST OK] Sampling, source matching, cosine, rank sensitivity and optional example IDs. No project data read.')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_mutually_exclusive_group(required=True)
    for name in ('self-test', 'verify-only', 'analyze'):
        m.add_argument('--'+name, action='store_true')
    p.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='auto')
    p.add_argument('--data-root', type=Path, default=st.DEFAULT_DATA)
    p.add_argument('--training-dir', type=Path, default=st.DEFAULT_OUTPUT)
    p.add_argument('--feature-dir', type=Path, default=st.DEFAULT_FEATURES)
    p.add_argument('--synthetic-data-dir', type=Path, default=st.DEFAULT_SYNTHETIC_DATA)
    p.add_argument('--generation-dir', type=Path, default=gen.OUTPUT)
    p.add_argument('--extraction-dir', type=Path, default=PROJECT_ROOT/'reports/synthetic_networks')
    p.add_argument('--output-dir', type=Path, default=OUT)
    p.add_argument(
        '--reciprocal-example',
        nargs=2,
        metavar=('SOURCE', 'TARGET'),
        help='Optional selected reciprocal S1 pair for qualitative illustration'
    )
    p.add_argument(
        '--context-example',
        nargs=2,
        metavar=('SOURCE', 'TARGET'),
        help='Optional shared synthetic S3 pair for qualitative illustration'
    )
    a = p.parse_args()
    if (a.reciprocal_example or a.context_example) and not a.analyze:
        p.error('Example selection options require --analyze')
    if a.self_test:
        self_test()
    elif a.verify_only:
        verify_inputs(a)
        print('[FEATURE INPUTS OK] No outputs written.')
    else:
        analyze(a)
if __name__ == '__main__':
    main()
