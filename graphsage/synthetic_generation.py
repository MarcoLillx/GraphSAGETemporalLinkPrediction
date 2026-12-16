"""Frozen GraphSAGE generation with a density-matched dual-scenario plan.

The selection plan is derived from verified inputs before scoring.

One independently saved stage per invocation. No training or ground-truth metrics.
The real graph is retained unchanged in both scenarios; only B adds mixed links.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import snapshot_batch as sb, synthetic_transfer as st
from .aggregators import build_mean_neighborhoods
from .models import DirectedGraphSAGELinkPredictor, PROJECT_ROOT, load_bundle
from .supervised_train import FeatureScaler, resolve_device, _model_fingerprint
from .utils import sha256

# Build the selection plan from verified inputs, not documentation files.
OUTPUT = PROJECT_ROOT / 'reports' / 'synthetic_generation'
CATS = ('previous_synthetic_to_new_synthetic', 'new_synthetic_to_previous_synthetic',
        'new_synthetic_to_new_synthetic', 'real_to_new_synthetic', 'new_synthetic_to_real')
CHUNK = 16384
WINDOW = 524288
PROTOCOL = 'synthetic_dual_scenario_generation_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def spans(real, group, stage):
    """Return the endpoint ranges for the five directed candidate categories."""
    prev, new = (real, real + (stage-1)*group), (real + (stage-1)*group, real + stage*group)
    r = (0, real)
    return ((prev, new), (new, prev), (new, new), (r, new), (new, r))


def candidate_count(span):
    """Count ordered eligible pairs, excluding the diagonal within one group."""
    (a, b), (c, d) = span
    return (b-a)*(d-c) - ((b-a) if (a, b) == (c, d) else 0)


def decode_ordinals(span, ordinals):
    """Row-major eligible ordered pairs, without diagonal in same-group category."""
    (a, b), (c, d) = span
    same = (a, b) == (c, d)
    width = d-c-int(same)
    if len(ordinals) == 0:
        return np.empty((0, 2), dtype=np.int64)
    require(width > 0, 'Nonempty ordinals for empty category')
    src = ordinals//width + a
    dst = ordinals%width + c
    if same:
        dst += dst >= src
    return np.column_stack((src, dst))


def best(scores, keys, k):
    """Exact top-k, descending float32 logit and ascending integer key on ties."""
    if k == 0 or len(scores) == 0:
        return scores[:0], keys[:0]
    if len(scores) > k:
        cut = np.partition(scores, len(scores)-k)[len(scores)-k]
        hi = np.flatnonzero(scores > cut)
        tied = np.flatnonzero(scores == cut)
        need = k-len(hi)
        # A partial selection is safe here because keys are unique.
        if len(tied) > need:
            tied = tied[np.argpartition(keys[tied], need-1)[:need]] if need else tied[:0]
        selected = np.concatenate((hi, tied))
    else:
        selected = np.arange(len(scores))
    order = selected[np.lexsort((keys[selected], -scores[selected]))]
    return scores[order], keys[order]


@torch.inference_mode()
def select_category(model, z, span, k, *, chunk=CHUNK, window=WINDOW, progress=False):
    """Stream all candidates and retain exact Top-K logits with deterministic ties."""
    count = candidate_count(span)
    require(0 <= k <= count, 'Invalid category budget')
    if k == 0:
        return np.empty((0, 2), np.int64), np.empty(0, np.float32)
    held_scores, held_keys = np.empty(0, np.float32), np.empty(0, np.int64)
    for start in range(0, count, window):
        end = min(start+window, count)
        scores = np.empty(end-start, np.float32)
        for lo in range(start, end, chunk):
            hi = min(lo+chunk, end)
            pairs = decode_ordinals(span, np.arange(lo, hi, dtype=np.int64))
            scores[lo-start:hi-start] = model.score_logits(z, torch.from_numpy(pairs).to(z.device)).cpu().numpy()
        require(np.isfinite(scores).all(), 'Nonfinite candidate logit')
        keys = np.arange(start, end, dtype=np.int64)
        # Once the retained buffer is full, below-cutoff entries cannot win.
        if len(held_scores) == k:
            mask = scores >= held_scores[-1]
            scores, keys = scores[mask], keys[mask]
        scores, keys = best(scores, keys, k)
        held_scores, held_keys = best(np.concatenate((held_scores, scores)), np.concatenate((held_keys, keys)), k)
        if progress and (end == count or end//5_000_000 > start//5_000_000):
            print(f'  [SCORE] {end:,}/{count:,}', flush=True)
    require(len(held_keys) == k, 'Incomplete top-k')
    return decode_ordinals(span, held_keys), held_scores


@torch.inference_mode()
def encode(model, scaler, real_x, syn_x, context, device):
    """Encode the combined real and synthetic context using the frozen normalizer."""
    x = scaler.transform(torch.cat((real_x, syn_x), dim=0)).to(device)
    require(torch.isfinite(x).all().item(), 'Nonfinite normalized features')
    neighborhoods = build_mean_neighborhoods(
        torch.from_numpy(np.ascontiguousarray(context.T)),
        len(x),
        direction=model.encoder.direction,
        device=device
    )
    z = model.encode(x, neighborhoods)
    require(z.shape == (len(x), model.encoder.output_dim) and torch.isfinite(z).all().item(), 'Invalid encoded nodes')
    return z


def edge_keys(pairs, n):
    """Map ordered pairs to unique integer keys in the shared node index space."""
    return pairs[:, 0]*n+pairs[:, 1]


def validate_selection(pairs, logits, category, scenario, stage, real, group, budgets):
    n = real+group*stage
    require(pairs.dtype == np.int64 and pairs.ndim == 2 and pairs.shape[1] == 2, 'Invalid pair array')
    require(logits.dtype == np.float32 and logits.shape == (len(pairs),) and np.isfinite(logits).all(), 'Invalid logits')
    require(category.dtype == np.int8 and category.shape == (len(pairs),), 'Invalid category array')
    require(np.all((pairs >= 0)&(pairs < n)) and np.all(pairs[:, 0] != pairs[:, 1]), 'Invalid endpoint or self-loop')
    require(len(np.unique(edge_keys(pairs, n))) == len(pairs), 'Duplicate generated pair')
    require(np.all((category >= 0)&(category < len(CATS))) and np.all(category[:-1] <= category[1:]), 'Invalid category order')
    counts = []
    for i, span in enumerate(spans(real, group, stage)):
        expected = budgets[i] if scenario == 'B' or i < 3 else 0
        p, s = pairs[category == i], logits[category == i]
        require(len(p) == expected, 'Category budget mismatch: '+CATS[i])
        (a, b), (c, d) = span
        require(np.all((p[:, 0] >= a)&(p[:, 0] < b)&(p[:, 1] >= c)&(p[:, 1] < d)), 'Category endpoint mismatch')
        require(np.all(s[:-1] >= s[1:]), 'Non-descending category scores')
        keys = edge_keys(p, n)
        require(np.all((s[:-1] != s[1:])|(keys[:-1] < keys[1:])), 'Tie order mismatch')
        counts.append(len(p))
    return counts


def plan_budgets(plan, stage):
    """Read the category budgets for one stage of the verified plan."""
    return [plan['snapshots'][stage-1]['category_budgets'][c] for c in CATS]


def build_plan(real, edges, group, stages, shared_artifacts):
    """Compute category budgets from a verified directed graph and admission plan."""
    require(all(isinstance(v, int) for v in (real, edges, group, stages)),
            'Missing or invalid plan dimensions')
    require(real >= 2 and group > 0 and stages == 3, 'Invalid graph or admission dimensions')
    den = real * (real - 1)
    require(0 <= edges <= den, 'Invalid directed graph density')
    require(isinstance(shared_artifacts, dict), 'Missing input fingerprints')
    configuration = {'new_users_per_snapshot': group,
     'number_of_snapshots': stages,
     'weights': 'frozen',
     'feature_normalizer': 'frozen_real_T6',
     'real_features': 'fixed_T6',
     'synthetic_features': 'cumulative_current_snapshot',
     'reference_density': 'observed complete real T6 directed simple graph density',
     'rounding': 'nearest integer, half up, per category per snapshot',
     'selection': 'exact top raw logits within each eligible category; ties ascending source ID then destination '
                  'ID in common stable index order',
     'context': 'all real users and observed T6 edges retained in both scenarios; previous generated edges '
                'retained only within their own scenario; new synthetic users isolated during scoring; all '
                'selections merged synchronously after scoring',
     'scenario_A': 'exclude all real-synthetic candidates',
     'scenario_B': 'allow real-synthetic candidates with separate matched density budgets',
     'self_loops': False,
     'duplicates': False,
     'generate_real_real_edges': False,
     'ground_truth_available': False,
     'per_node_quota': None,
     'score_threshold': None,
     'retune_after_generation': False}
    snapshots = []
    cumulative_synthetic = cumulative_mixed = 0
    for stage in range(1, stages + 1):
        counts = [candidate_count(span) for span in spans(real, group, stage)]
        budgets = [(2 * edges * count + den) // (2 * den) for count in counts]
        syn, mixed = sum(budgets[:3]), sum(budgets[3:])
        cumulative_synthetic += syn
        cumulative_mixed += mixed
        snapshots.append(dict(
            snapshot=stage, previous_synthetic_users=(stage - 1) * group,
            new_synthetic_users=group, total_synthetic_users=stage * group,
            candidate_counts=dict(zip(CATS, counts)),
            category_budgets=dict(zip(CATS, budgets)),
            scenario_A_candidates=sum(counts[:3]), scenario_B_candidates=sum(counts),
            scenario_A_new_edges=syn, scenario_B_new_edges=syn + mixed,
            scenario_B_new_mixed_edges=mixed,
            cumulative_synthetic_edges_each_scenario=cumulative_synthetic,
            cumulative_mixed_edges_B=cumulative_mixed,
        ))
    plan = dict(
        protocol='synthetic_dual_scenario_density_budget_v1',
        status='proposed_pre_generation_plan',
        real_reference=dict(nodes=real, directed_edges=edges,
                            possible_ordered_pairs=den, density_numerator=edges,
                            density_denominator=den, density=edges / den),
        shared_artifacts=shared_artifacts, configuration=configuration,
        snapshots=snapshots,
        final_expected=dict(synthetic_users=group * stages,
                            synthetic_edges_each=cumulative_synthetic,
                            mixed_edges_B=cumulative_mixed,
                            scenario_B_total_users=real + group * stages,
                            scenario_B_total_edges=edges + cumulative_synthetic + cumulative_mixed,
                            scenario_A_full_context_edges=edges + cumulative_synthetic),
        limitations=['Density is a design reference, not a learned edge probability or evidence of synthetic ground truth.',
         'Equal synthetic-only edge counts are imposed, not predictive results.',
         'No node coverage constraint; isolated nodes and degree concentration must be reported.',
         'Fixed model isolates the effect of generated adjacency; pseudo-label retraining is outside the primary '
         'experiment.',
         'Pretrained text encoder identity between the original real and synthetic encoding is not fully '
         'established.'],
    )
    return plan


def plan_fingerprint(plan):
    """Hash the serialized selection plan without changing its ordering."""
    payload = (json.dumps(plan, indent=2, allow_nan=False) + '\n').encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def shared_input_hashes(args):
    paths = {
        'checkpoint_sha256': args.training_dir / st.CHECKPOINT,
        'training_manifest_sha256': args.training_dir / 'training_manifest.json',
        'feature_manifest_sha256': args.feature_dir / 'manifest.json',
        'admission_plan_sha256': args.feature_dir / 'admission_plan.json',
        'assignment_sha256': args.feature_dir / 'user_assignment.csv',
    }
    return {name: sha256(path) for name, path in paths.items()}


def generation_code_hashes():
    return {**st.verify_code(), Path(__file__).name: sha256(Path(__file__))}


def load_inputs(args):
    """Verify the real checkpoint and synthetic features before planning generation."""
    art = shared_input_hashes(args)
    code = generation_code_hashes()
    real, real_hashes = st.load_real_snapshot(args.data_root)
    training = st.verify_saved(args.training_dir, dict(training_nodes=real.num_nodes,
        training_edges=real.num_edges, training_input_sha256=real_hashes))
    features = st.verify_features(args.feature_dir, args.synthetic_data_dir)
    group = features['snapshots'][0]['new_users']
    stages = len(features['snapshots'])
    require(all(item['new_users'] == group and item['cumulative_users'] == group * i
                for i, item in enumerate(features['snapshots'], 1)), 'Unequal admission groups')
    p = build_plan(real.num_nodes, real.num_edges, group, stages, art)
    ck = torch.load(args.training_dir / st.CHECKPOINT, map_location='cpu', weights_only=True)
    model = DirectedGraphSAGELinkPredictor(**training['model_config'])
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.requires_grad_(False).eval()
    scaler = FeatureScaler(ck['normalizer_mean'], ck['normalizer_std'], ck['normalizer_rows'])
    require(_model_fingerprint(model) == training['final_weights_sha256'], 'Checkpoint changed while loading')
    require(shared_input_hashes(args) == art and generation_code_hashes() == code and
            sb.input_hashes(args.data_root / 'snapshots' / st.SNAPSHOT, 'graph') == real_hashes,
            'Inputs or code changed while loading')
    provenance = dict(plan_sha256=plan_fingerprint(p), selection_plan=p, shared_artifacts=art,
                      real_input_sha256=real_hashes, code_sha256=code,
                      weights_sha256=_model_fingerprint(model))
    return p, real, model, scaler, provenance


def stage_dir(root, scenario, stage):
    """Resolve the scenario and stage output path."""
    return root/f'scenario_{scenario}'/f'S{stage}'


def runtime_environment():
    return dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                cuda_device=torch.cuda.get_device_name() if torch.cuda.is_available() else None)


def read_stage(root, scenario, stage, provenance, plan, ids, device, previous):
    real = plan['real_reference']['nodes']
    group = plan['configuration']['new_users_per_snapshot']
    folder = stage_dir(root, scenario, stage)
    m = st.read_json(folder/'manifest.json')
    require(m['protocol'] == PROTOCOL and m['scenario'] == scenario and m['stage'] == stage and m['provenance'] == provenance and m['device'] == device and m['previous_manifest_sha256'] == previous, 'Previous stage metadata mismatch')
    require(m['environment'] == runtime_environment() and m['score_chunk'] == CHUNK and m['score_window'] == WINDOW, 'Runtime differs from previous generation stage')
    path = folder/'selected_edges.npz'
    require(sha256(path) == m['selected_edges_sha256'], 'Previous selection hash mismatch')
    with np.load(path, allow_pickle=False) as d:
        require(set(d.files) == {'node_ids', 'pairs', 'logits', 'category_index'}, 'Invalid selection archive schema')
        require(np.array_equal(d['node_ids'], np.asarray(ids[:real+group*stage])), 'Previous stage ID mismatch')
        p, s, c = d['pairs'], d['logits'], d['category_index']
    validate_selection(p, s, c, scenario, stage, real, group, plan_budgets(plan, stage))
    return p, c, sha256(folder/'manifest.json')


def publish(out, ids, pairs, logits, categories, manifest):
    """Publish one completed stage with its archive and provenance manifest."""
    if out.exists():
        raise FileExistsError(f'Output already exists: {out}; never overwrite')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.generation_', dir=out.parent) as tmp:
        stage = Path(tmp)/'stage'
        stage.mkdir()
        archive = stage/'selected_edges.npz'
        np.savez_compressed(archive, node_ids=np.asarray(ids), pairs=pairs, logits=logits, category_index=categories)
        manifest = dict(manifest, selected_edges_sha256=sha256(archive))
        with (stage/'manifest.json').open('w', encoding='utf-8', newline='\n') as f:
            json.dump(manifest, f, indent=2, allow_nan=False)
            f.write('\n')
        # Small human-readable per-category summary, not ground-truth metrics.
        with (stage/'category_summary.csv').open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(manifest['categories'][0]))
            w.writeheader()
            w.writerows(manifest['categories'])
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)


def load_syn(args, stage):
    path = args.feature_dir / f'synthetic_features_S{stage}.npz'
    expected = st.read_json(args.feature_dir / 'manifest.json')['snapshots'][stage-1]['sha256']
    require(sha256(path) == expected, 'Feature archive hash mismatch')
    with np.load(path, allow_pickle=False) as d:
        ids, features = d['node_ids'].tolist(), torch.from_numpy(d['features'].copy())
    require(sha256(path) == expected, 'Feature archive changed while loading')
    return ids, features


@torch.inference_mode()
def run(args, smoke=False):
    if not smoke and stage_dir(args.output_dir, args.scenario, args.stage).exists():
        raise FileExistsError('Generation stage already exists; preserve it')
    plan, real, model, scaler, provenance = load_inputs(args)
    real_count = real.num_nodes
    group = plan['configuration']['new_users_per_snapshot']
    device = resolve_device(args.device)
    model = model.to(device).eval()
    dev = str(next(model.parameters()).device)
    stage = 1 if smoke else args.stage
    syn_ids, syn_x = load_syn(args, stage)
    ids = real.node_ids+syn_ids
    require(len(set(ids)) == len(ids), 'Real/synthetic ID collision')
    real_edges = real.edge_index.T.contiguous().numpy()
    previous = None
    prior = []
    a_s1 = None
    if not smoke and args.scenario == 'B' and stage == 1:
        # Fail before the expensive scoring run if the common S1 control is absent.
        a_s1, ac, _ = read_stage(args.output_dir, 'A', 1, provenance, plan, ids, dev, None)
        a_s1 = a_s1[ac < 3]
    if not smoke:
        for j in range(1, stage):
            p, _, previous = read_stage(args.output_dir, args.scenario, j, provenance, plan, ids, dev, previous)
            prior.append(p)
    context = np.concatenate([real_edges, *prior], axis=0)
    new_start = real_count+group*(stage-1)
    require(np.all(context < new_start), 'New synthetic users must be isolated during scoring')
    require(len(np.unique(edge_keys(context, len(ids)))) == len(context), 'Duplicate context edges')
    print(f'[CONTEXT] S{stage}: {len(ids):,} users; {len(context):,} retained edges; new users isolated', flush=True)
    z = encode(model, scaler, real.x, syn_x, context, device)
    if smoke:
        for i, span in enumerate(spans(real_count, group, 1)):
            count = candidate_count(span)
            if count:
                sample = decode_ordinals(span, np.arange(min(128, count), dtype=np.int64))
                scores = model.score_logits(z, torch.from_numpy(sample).to(device))
                require(torch.isfinite(scores).all().item(), 'Nonfinite smoke logits')
                print(f'[SMOKE] {CATS[i]}: {len(sample)} finite logits', flush=True)
        print('[SMOKE OK] Frozen T6 model and S1 features; no output saved.')
        return
    budgets = plan_budgets(plan, stage)
    lists = []
    values = []
    cat_ids = []
    summaries = []
    for i, span in enumerate(spans(real_count, group, stage)):
        allowed = args.scenario == 'B' or i < 3
        count = candidate_count(span) if allowed else 0
        k = budgets[i] if allowed else 0
        print(f'[CATEGORY] {CATS[i]}: {count:,} candidates; budget={k:,}', flush=True)
        p, s = select_category(model, z, span, k, progress=True) if allowed else (np.empty((0, 2), np.int64), np.empty(0, np.float32))
        lists.append(p)
        values.append(s)
        cat_ids.append(np.full(len(p), i, np.int8))
        summaries.append(dict(
            category=CATS[i],
            candidates=count,
            selected=len(p),
            min_logit=float(s[-1]) if len(s) else None,
            max_logit=float(s[0]) if len(s) else None,
            distinct_sources=len(np.unique(p[:, 0])),
            distinct_targets=len(np.unique(p[:, 1]))
        ))
    pairs = np.concatenate(lists)
    logits = np.concatenate(values)
    cats = np.concatenate(cat_ids)
    validate_selection(pairs, logits, cats, args.scenario, stage, real_count, group, budgets)
    all_edges = np.concatenate((context, pairs))
    require(len(np.unique(edge_keys(all_edges, len(ids)))) == len(all_edges), 'Generated edge duplicates context')
    # The observed real adjacency stays byte-identical in the retained prefix.
    require(np.array_equal(all_edges[:len(real_edges)], real_edges) and not np.any(np.all(pairs < real_count, axis=1)), 'Real adjacency modified')
    synth = all_edges[np.all(all_edges >= real_count, axis=1)]
    mixed = all_edges[np.logical_xor(all_edges[:, 0] < real_count, all_edges[:, 1] < real_count)]
    item = plan['snapshots'][stage-1]
    require(len(synth) == item['cumulative_synthetic_edges_each_scenario'] and len(mixed) == (item['cumulative_mixed_edges_B'] if args.scenario == 'B' else 0), 'Cumulative budget mismatch')
    s1_match = None
    if args.scenario == 'B' and stage == 1:
        b = pairs[cats < 3]
        s1_match = np.array_equal(np.sort(edge_keys(a_s1, len(ids))), np.sort(edge_keys(b, len(ids))))
        require(s1_match, 'S1 synthetic selections differ between A and B; investigate numerical differences before continuing')
        print('[CONTROL OK] S1 synthetic edge sets agree between scenarios.', flush=True)
    require(_model_fingerprint(model) == provenance['weights_sha256'], 'Frozen model changed')
    # Check shared file bytes again before publishing, including current features.
    require(plan_fingerprint(plan) == provenance['plan_sha256']
            and shared_input_hashes(args) == provenance['shared_artifacts']
            and generation_code_hashes() == provenance['code_sha256']
            and sb.input_hashes(args.data_root / 'snapshots' / st.SNAPSHOT, 'graph')
            == provenance['real_input_sha256'], 'Shared input changed during scoring')
    fm = st.read_json(args.feature_dir/'manifest.json')
    require(sha256(args.feature_dir/'manifest.json') == provenance['shared_artifacts']['feature_manifest_sha256'] and sha256(args.feature_dir/f'synthetic_features_S{stage}.npz') == fm['snapshots'][stage-1]['sha256'], 'Feature inputs changed during scoring')
    manifest = dict(
        protocol=PROTOCOL,
        scenario=args.scenario,
        stage=stage,
        provenance=provenance,
        device=dev,
        environment=runtime_environment(),
        score_chunk=CHUNK,
        score_window=WINDOW,
        previous_manifest_sha256=previous,
        ground_truth_available=False,
        weights_frozen=True,
        real_edges=len(real_edges),
        real_users=real_count,
        synthetic_users=group*stage,
        context_edges=len(context),
        new_edges=len(pairs),
        cumulative_synthetic_edges=len(synth),
        cumulative_mixed_edges=len(mixed),
        total_edges=len(all_edges),
        synthetic_users_with_synthetic_links=len(np.unique(synth)),
        s1_synthetic_edge_sets_match=s1_match,
        categories=summaries
    )
    out = stage_dir(args.output_dir, args.scenario, stage)
    publish(out, ids, pairs, logits, cats, manifest)
    read_stage(args.output_dir, args.scenario, stage, provenance, plan, ids, dev, previous)
    print(f'[GENERATED] Scenario {args.scenario} S{stage}: {len(pairs):,} new edges; {len(synth):,} cumulative synthetic edges; {len(mixed):,} cumulative mixed edges; {out}', flush=True)


def self_test():
    # Regression fixture: reproduce the original category budgets.
    plan = build_plan(27002, 820909, 3300, 3, {})
    require(plan['final_expected']['synthetic_edges_each'] == 110344 and
            plan['final_expected']['mixed_edges_B'] == 601980, 'Fixed budgets differ')
    small = build_plan(5, 1, 3, 3, {})
    require(plan_budgets(small, 1) == [0, 0, 0, 1, 1], 'Small-graph rounding mismatch')
    print('[PLAN OK] Dynamic budgets reproduce the original plan; small-graph rounding verified.')
    # Exact streaming selection against full sort, including ties crossing windows.
    rng = np.random.default_rng(42)
    class Toy:
        def score_logits(self, z, pairs):
            return ((pairs[:, 0]*3+pairs[:, 1]*7)%5).float()
    z = torch.zeros((30, 128))
    for span in (((2, 7), (2, 7)), ((0, 6), (10, 15)), ((10, 15), (0, 6))):
        p = decode_ordinals(span, np.arange(candidate_count(span), dtype=np.int64))
        require(len({tuple(x) for x in p}) == len(p) and np.all(p[:, 0] != p[:, 1]), 'Enumeration failure')
        scores = Toy().score_logits(z, torch.from_numpy(p)).numpy()
        for k in (0, 1, 7, len(p)):
            q, s = select_category(Toy(), z, span, k, chunk=3, window=8)
            order = np.lexsort((np.arange(len(p)), -scores))[:k]
            require(np.array_equal(q, p[order]) and np.array_equal(s, scores[order]), 'Top-k brute-force mismatch')
    # Actual directed model and scaler, all three stages, both scenarios, small graph.
    torch.manual_seed(42)
    model = DirectedGraphSAGELinkPredictor(**sb.CONFIG).eval().requires_grad_(False)
    scaler = FeatureScaler(torch.zeros(768), torch.ones(768), 5)
    real_x = torch.from_numpy(rng.normal(size=(5, 768)).astype(np.float32))
    synthetic = torch.from_numpy(rng.normal(size=(9, 768)).astype(np.float32))
    real_edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]], np.int64)
    s1_a = None
    with tempfile.TemporaryDirectory() as tmp:
        for scenario in ('A', 'B'):
            context = real_edges.copy()
            for stage in range(1, 4):
                emb = encode(model, scaler, real_x, synthetic[:3*stage], context, torch.device('cpu'))
                spans_ = spans(5, 3, stage)
                budgets = [min(3, candidate_count(s)) for s in spans_]
                ps = []
                ss = []
                cs = []
                for i, span in enumerate(spans_):
                    if scenario == 'A' and i >= 3:
                        continue
                    p, s = select_category(model, emb, span, budgets[i], chunk=4, window=7)
                    ps.append(p)
                    ss.append(s)
                    cs.append(np.full(len(p), i, np.int8))
                p, s, c = np.concatenate(ps), np.concatenate(ss), np.concatenate(cs)
                counts = validate_selection(p, s, c, scenario, stage, 5, 3, budgets)
                if stage == 1:
                    if scenario == 'A':
                        s1_a = p.copy()
                    else:
                        require(np.array_equal(s1_a, p[c < 3]), 'S1 mismatch')
                context = np.concatenate((context, p))
                require(len(np.unique(edge_keys(context, 5+3*stage))) == len(context), 'Duplicate stage edges')
                require(np.array_equal(context[:5], real_edges), 'Real graph changed')
                require(not (scenario == 'A' and np.any(np.logical_xor(context[:, 0] < 5, context[:, 1] < 5))), 'Mixed edges in A')
                dest = Path(tmp)/scenario/f'S{stage}'
                publish(dest, [str(i) for i in range(5+3*stage)], p, s, c, {'categories':[{'selected':n} for n in counts]})
                with np.load(dest/'selected_edges.npz', allow_pickle=False) as f:
                    require(np.array_equal(p, f['pairs']) and np.array_equal(s, f['logits']), 'Archive roundtrip failure')
                require(sha256(dest/'selected_edges.npz') == st.read_json(dest/'manifest.json')['selected_edges_sha256'], 'Archive hash mismatch')
                try:
                    publish(dest, [], p, s, c, {'categories':[{'selected':0}]})
                except FileExistsError:
                    pass
                else:
                    raise AssertionError('Overwrite protection failed')
    print('[SELF-TEST OK] Exact category top-k, ties, all 3 stages in A/B, S1 agreement, edge integrity, archive roundtrip and overwrite protection. No project data read.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for flag in ('self-test', 'verify-inputs', 'smoke-test', 'generate'):
        modes.add_argument('--'+flag, action='store_true')
    parser.add_argument('--scenario', choices=('A', 'B'))
    parser.add_argument('--stage', type=int, choices=(1, 2, 3))
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='auto')
    parser.add_argument('--data-root', type=Path, default=st.DEFAULT_DATA)
    parser.add_argument('--training-dir', type=Path, default=st.DEFAULT_OUTPUT)
    parser.add_argument('--feature-dir', type=Path, default=st.DEFAULT_FEATURES)
    parser.add_argument('--synthetic-data-dir', type=Path, default=st.DEFAULT_SYNTHETIC_DATA)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.verify_inputs:
        plan, _, _, _, provenance = load_inputs(args)
        print(json.dumps(plan, indent=2, allow_nan=False))
        print(f"[INPUTS OK] Dynamic selection plan {provenance['plan_sha256']}; no generation.")
    elif args.smoke_test:
        run(args, smoke=True)
    else:
        if args.scenario is None or args.stage is None:
            parser.error('--generate requires --scenario and --stage')
        run(args)

if __name__ == '__main__':
    main()
