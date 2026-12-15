"""Snapshot-only batch training for temporal directed cold-start link prediction.

Separate experiment: no changes to the earlier transition-trained protocol.
Train on the current cumulative snapshot only, using simulated cold-start
node masking. Save a frozen checkpoint before opening the next transition.
Evaluate all eligible directed pairs in the next snapshot. No synthetic data.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
import platform
import math

import numpy as np
import torch

from .models import GraphBundle, DirectedGraphSAGELinkPredictor, PROJECT_ROOT, load_bundle
from .minibatch import TransitionPairs, sample_directed_negatives, load_transition
from .supervised_train import (ALL_TRANSITIONS, FeatureScaler,
    fix_seeds, resolve_device, prepare_context, train_one_context,
    predict_probabilities, _model_fingerprint, _atomic_save, _atomic_json,
    _atomic_csv, _check_temporal_metadata)
from .metrics import (binary_evaluation, _eligible_targets, _rank_source,
    _score_all_targets, _source_positive_index, _offer_category_heap,
    _category_label, _category_targets, _category_ranking_summary,
    _expected_random_ap)
from .utils import sha256, directed_network_properties

PROTOCOL = 'snapshot_only_batch_node_masking_v1'
SNAPSHOTS = ('2016-2021', '2022', '2023', '2024', 'Jan-Jul_25', 'Jul_25')
CATEGORIES = ('old->new', 'new->old', 'new->new')
CONFIG = dict(input_dim=768, hidden_dim=128, embedding_dim=128,
              decoder_hidden_dim=128, direction='inout', dropout=0.1,
              use_target_popularity=False)
SEED = 42
EPOCHS = 40
MASK_FRACTION = 0.20
TRAIN_CHUNK = 4096
EVAL_CHUNK = 8192
EVAL_POSITIVES = 10000
TOP_LINKS = 100000
KS = (10, 50, 100)
PATH_SOURCES = 32
FILES = ('G.json', 'id_map.json', 'feats.npy')
CODE = ('snapshot_batch.py', 'supervised_train.py', 'models.py', 'aggregators.py',
        'prediction.py', 'minibatch.py', 'metrics.py', 'utils.py')


@dataclass(frozen=True)
class TrainingConfig:
    """Fixed training budget selected before reading the arrival snapshot."""

    seed: int = SEED
    epochs: int = EPOCHS
    mask_fraction: float = MASK_FRACTION
    lr: float = 0.001
    weight_decay: float = 0.0001
    clip_grad: float = 1.0
    training_chunk: int = TRAIN_CHUNK
    hidden_dim: int = CONFIG['hidden_dim']
    embedding_dim: int = CONFIG['embedding_dim']
    decoder_hidden_dim: int = CONFIG['decoder_hidden_dim']
    dropout: float = CONFIG['dropout']
    direction: str = CONFIG['direction']
    negative_ratio: int = 1

    def __post_init__(self):
        for name in ('hidden_dim', 'embedding_dim', 'decoder_hidden_dim', 'negative_ratio'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not 0 <= self.dropout < 1:
            raise ValueError('Dropout must be in [0, 1)')
        if self.direction not in ('inout', 'undirected'):
            raise ValueError('Direction must be inout or undirected')
        if not 0 <= self.seed <= 2**32 - 1 - 3000 - self.epochs:
            raise ValueError('Seed outside supported range')
        if self.epochs < 1 or self.training_chunk < 1:
            raise ValueError('Epochs and training chunk must be positive')
        if not 0 < self.mask_fraction < 1:
            raise ValueError('Mask fraction must be strictly between zero and one')
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError('Learning rate must be finite and positive')
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError('Weight decay must be finite and nonnegative')
        if not math.isfinite(self.clip_grad) or self.clip_grad <= 0:
            raise ValueError('Gradient clipping must be finite and positive')

    def model_config(self) -> dict:
        return {**CONFIG, **{name: getattr(self, name) for name in CONFIG
                            if hasattr(self, name)}}

    def metadata(self) -> dict:
        """Keep the established checkpoint schema, including architecture metadata."""
        return {**{k: v for k, v in asdict(self).items() if k not in CONFIG},
                'model_config': self.model_config()}

    @classmethod
    def from_checkpoint(cls, checkpoint: dict):
        architecture = checkpoint.get('model_config', {})
        config = cls(**{field.name: (architecture[field.name]
                      if field.name in architecture else checkpoint[field.name])
                      for field in fields(cls)})
        if 'model_config' in checkpoint and architecture != config.model_config():
            raise ValueError('Unsupported checkpoint architecture')
        return config


def snapshot_folder(root: Path, stage: int) -> Path:
    """Resolve the cumulative graph used for a training stage."""
    return root / 'snapshots' / SNAPSHOTS[stage-1]


def transition_folder(root: Path, stage: int) -> Path:
    """Resolve the arrival transition used for evaluation."""
    return root / 'transitions' / ALL_TRANSITIONS[stage-1]


def stage_folder(root: Path, stage: int) -> Path:
    """Resolve the output directory for a single train/evaluate iteration."""
    return root / f'stage_{stage:02d}_T{stage}_to_T{stage+1}'


def input_hashes(folder: Path, prefix: str) -> dict:
    """Fingerprint the graph, ID mapping and feature matrix."""
    return {f'{prefix}-{s}':sha256(folder/f'{prefix}-{s}') for s in FILES}


def code_hashes() -> dict:
    """Record the implementation files used by the snapshot protocol."""
    return {s:sha256(Path(__file__).parent/s) for s in CODE}


def edge_set(bundle: GraphBundle) -> set[tuple[int, int]]:
    """Represent the observed directed arcs as ordered index pairs."""
    return set(map(tuple, bundle.edge_index.t().tolist()))


def masked_training_data(bundle: GraphBundle, seed: int,
                         mask_fraction: float = MASK_FRACTION) -> TransitionPairs:
    """Hide every edge incident to a uniformly chosen pseudo-new node.

    Node membership is sampled without using degrees or later snapshots.
    Features are the current snapshot features; all observed edges are either
    context or supervision, never both. The existing negative sampler excludes
    their union, including positives omitted by the smoke-test cap.
    """
    n = bundle.num_nodes
    if n < 3 or bundle.num_edges == 0:
        raise ValueError('Snapshot too small or empty for node masking')
    if not 0 < mask_fraction < 1:
        raise ValueError("Mask fraction must be strictly between zero and one")
    count = min(n-1, max(1, int(round(mask_fraction*n))))
    mask = torch.zeros(n, dtype=torch.bool)
    indices = np.random.default_rng(seed).choice(n, count, replace=False)
    mask[torch.from_numpy(indices)] = True
    edges = bundle.edge_index
    hide = mask[edges[0]] | mask[edges[1]]
    positives = edges[:, hide].t().contiguous()
    known = edges[:, ~hide].contiguous()
    if len(positives) == 0:
        raise ValueError('This fixed mask has no positive edges; do not silently resample using labels')
    historical = set(map(tuple, known.t().tolist()))
    positive = set(map(tuple, positives.tolist()))
    if historical & positive or len(historical)+len(positive) != bundle.num_edges:
        raise AssertionError('Masked context/positive partition is not exact')
    if bool((mask[known[0]] | mask[known[1]]).any()):
        raise AssertionError('Pseudo-new node is not isolated')
    masked = replace(bundle, edge_index=known, new_node_mask=mask, prefix='inference')
    return TransitionPairs(masked, positives, historical, positive,
                           {'protocol':PROTOCOL, 'mask_seed':seed, 'pseudo_new_nodes':count})


def train_snapshot(bundle: GraphBundle, device, *, smoke=False,
                   config: TrainingConfig = TrainingConfig()):
    # Fit once on T_i only, including the pseudo-new nodes (all belong to training).
    fix_seeds(config.seed)
    first = masked_training_data(bundle, config.seed + 1000, config.mask_fraction)
    scaler = FeatureScaler.fit([first])
    if scaler.examples != bundle.num_nodes:
        raise AssertionError('Scaler must count current snapshot rows only')
    model = DirectedGraphSAGELinkPredictor(**config.model_config()).to(device)
    initial = _model_fingerprint(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    history = []
    epochs = 1 if smoke else config.epochs
    for epoch in range(1, epochs + 1):
        mask_seed = config.seed + 999 + epoch
        data = first if epoch == 1 else masked_training_data(bundle, mask_seed, config.mask_fraction)
        context = prepare_context(data, scaler, device, config.direction, model_type='graphsage')
        examples = sample_directed_negatives(data, seed=config.seed+2000+epoch,
                     negatives_per_positive=config.negative_ratio,
                     max_positives=128 if smoke else None)
        loss = train_one_context(model, optimizer, context, examples, batch_size=config.training_chunk,
                                 seed=config.seed+3000+epoch, clip_grad=config.clip_grad)
        history.append(dict(epoch=epoch, mask_seed=mask_seed, pseudo_new_nodes=int(data.new_mask.sum()),
                    context_edges=len(data.historical_edges), masked_positive_edges=len(data.positive_set),
                    sampled_positives=examples.positive_count, sampled_negatives=examples.negative_count,
                    training_loss=loss))
        print(f'[TRAIN {epoch:02d}/{epochs}] masked={len(data.positive_set):,}; '
              f'context={len(data.historical_edges):,}; loss={loss:.6f}', flush=True)
        del context, examples, data
    return model, scaler, initial, history


def train_stage(root: Path, output: Path, stage: int, device, *, smoke=False,
                config: TrainingConfig = TrainingConfig()):
    folder = snapshot_folder(root, stage)
    out = stage_folder(output, stage)/'training'
    if not smoke and out.exists():
        raise FileExistsError(f'Training output already exists: {out}; choose a NEW output root, never overwrite')
    hashes = input_hashes(folder, 'graph')
    source_hashes = code_hashes()
    bundle = load_bundle(folder, prefix='graph')
    if bool(bundle.new_node_mask.any()):
        raise ValueError('Expected a cumulative training graph, not an inference bundle')
    print(f'[TRAIN ONLY] T{stage} {SNAPSHOTS[stage-1]}: {bundle.num_nodes:,} nodes, '
          f'{bundle.num_edges:,} edges. No arrival snapshot or transition read.', flush=True)
    model, scaler, initial, history = train_snapshot(bundle, device, smoke=smoke, config=config)
    if smoke:
        print('[SMOKE OK] No output saved; no next snapshot read.')
        return
    if input_hashes(folder, 'graph') != hashes:
        raise RuntimeError('Training input changed during training')
    if code_hashes() != source_hashes:
        raise RuntimeError('Source code changed during training')
    manifest = dict(protocol=PROTOCOL, stage=stage, training_snapshot=SNAPSHOTS[stage-1],
        evaluation_transition=ALL_TRANSITIONS[stage-1], model_type='graphsage',
        **config.metadata(), optimizer='AdamW',
        optimizer_updates=len(history), training_nodes=bundle.num_nodes, training_edges=bundle.num_edges,
        normalizer_rows=scaler.examples, initial_weights_sha256=initial,
        final_weights_sha256=_model_fingerprint(model), training_input_sha256=hashes,
        code_sha256=source_hashes, next_snapshot_read=False, selection='fixed training budget; no next-snapshot feedback',
        prior_T6_evaluation_known=True, environment=dict(python=platform.python_version(),
        torch=str(torch.__version__), numpy=np.__version__, device=str(device)))
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = out/'graphsage_snapshot_batch.pt'
    _atomic_save(checkpoint, dict(**manifest, model_state_dict={k:v.detach().cpu() for k, v in model.state_dict().items()},
                               normalizer_mean=scaler.mean, normalizer_std=scaler.std))
    _atomic_csv(out/'history.csv', list(history[0]), history)
    _atomic_json(out/'training_manifest.json', dict(**manifest, checkpoint_sha256=sha256(checkpoint)))
    print(f'[TRAIN SAVED] {out}; no next-snapshot evaluation performed.', flush=True)


def verify_arrival(train: GraphBundle, data: TransitionPairs, arrival: GraphBundle):
    """Check that the arrival bundle matches the historical context and held-out labels."""
    n = train.num_nodes
    if data.bundle.node_ids[:n] != train.node_ids or arrival.node_ids != data.bundle.node_ids:
        raise AssertionError('Non-append-only or misaligned node mapping')
    if not np.array_equal(data.new_mask, np.arange(data.bundle.num_nodes) >= n):
        raise AssertionError('New node mask differs from cumulative population difference')
    if edge_set(train) != data.historical_edges:
        raise AssertionError('Inference adjacency is not exactly T_i')
    if data.historical_edges | data.positive_set != edge_set(arrival):
        raise AssertionError('Observed cumulative arrival graph differs from historical + labels')
    if not torch.equal(data.bundle.x, arrival.x):
        raise AssertionError('Arrival features do not match inference features')


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


@torch.inference_mode()
def evaluate_ranking(model, context, device, *, budget=TOP_LINKS, progress=True):
    """Rank eligible directed candidates, computing source-wise AP and global Top-K."""
    data = context.data
    mask = data.new_mask
    new = np.flatnonzero(mask)
    old = np.flatnonzero(~mask)
    all_nodes = np.arange(len(mask))
    index = _source_positive_index(data.positive_pairs)
    model.eval()
    z = model.encode(context.features, context.neighborhoods)
    rows = []
    categories = defaultdict(list)
    heap = []
    # Ascending source order is required by the existing exact top-K heap helper.
    for u in range(len(mask)):
        targets = _eligible_targets(u, mask, new, all_nodes)
        scores = _score_all_targets(model, z, u, targets, device, EVAL_CHUNK)
        true = index.get(u, set())
        row, order = _rank_source(targets, scores, true, KS)
        rows.append(dict(source_index=u, source_new=bool(mask[u]), **row))
        _offer_category_heap(heap, budget, scores, u, targets)
        # Reuse the complete ranking; no extra inference or sampled candidates.
        ranked = targets[order]
        for cat, cat_targets in _category_targets(u, mask, old, new):
            if not len(cat_targets):
                continue
            cat_ranked = ranked[mask[ranked] == cat.endswith('new')]
            cat_order = np.searchsorted(cat_targets, cat_ranked)
            pos = {v for v in true if bool(mask[v]) == cat.endswith('new')}
            cr = _category_ranking_summary(cat_targets, cat_order, pos, KS)
            categories[cat].append(cr)
        if progress and ((u+1)%100 == 0 or u+1 == len(mask)):
            print(f'[RANK] {u+1:,}/{len(mask):,} sources', flush=True)
    predicted = []
    for rank, (score, nu, nv) in enumerate(sorted(heap, reverse=True), 1):
        u, v = -nu, -nv
        predicted.append(dict(rank_global=rank, source_index=u, target_index=v, category=_category_label(u, v, mask),
            logit=score, score=float(1/(1+np.exp(-np.clip(score, -80, 80)))), observed_in_next_snapshot=(u, v) in data.positive_set))
    positives = len(data.positive_set)
    hits = sum(r['observed_in_next_snapshot'] for r in predicted)
    candidates = sum(r['candidates'] for r in rows)
    expected = 2*len(old)*len(new)+len(new)*(len(new)-1)
    if candidates != expected or sum(r['positives'] for r in rows) != positives:
        raise AssertionError('Incomplete candidate or label coverage')
    if len(predicted) != min(budget, candidates):
        raise AssertionError('Incomplete global Top-K')
    pos_rows = [r for r in rows if r['positives']]
    # E[AP] affine in m for fixed n; only two distinct candidate sizes.
    groups = defaultdict(list)
    for r in pos_rows:
        groups[r['candidates']].append(r['positives'])
    random_map = sum(len(ms)*_expected_random_ap(n, float(np.mean(ms))) for n, ms in groups.items())/len(pos_rows)
    metrics = dict(sources=len(rows), positive_sources=len(pos_rows), candidates=candidates, positive_edges=positives,
        full_map=mean(r['ap_full'] for r in pos_rows), random_expected_map=random_map,
        global_top_k=len(predicted), global_hits=hits, global_precision=hits/len(predicted),
        global_recall=hits/positives, global_f1=2*hits/(len(predicted)+positives),
        random_expected_global_hits=len(predicted)*positives/candidates)
    for k in KS:
        metrics[f'map_at_{k}'] = mean(r[f'ap_at_{k}'] for r in pos_rows)
        metrics[f'macro_precision_at_{k}'] = mean(r[f'precision_at_{k}'] for r in rows)
        metrics[f'macro_recall_at_{k}'] = mean(r[f'recall_at_{k}'] for r in pos_rows)
    category_rows = []
    for cat in CATEGORIES:
        rs = categories[cat]
        sel = [r for r in predicted if r['category'] == cat]
        category_rows.append(dict(category=cat, candidates=sum(r['candidates'] for r in rs),
            positives=sum(r['positives'] for r in rs), positive_sources=sum(r['positives'] > 0 for r in rs),
            category_map=mean(r['ap_full'] for r in rs), expected_random_map=mean(r['expected_random_ap'] for r in rs),
            global_selected=len(sel), global_observed=sum(r['observed_in_next_snapshot'] for r in sel)))
    if sum(r['candidates'] for r in category_rows) != candidates or sum(r['positives'] for r in category_rows) != positives:
        raise AssertionError('Category coverage differs from complete ranking')
    return metrics, rows, predicted, category_rows


def evaluate_stage(root: Path, output: Path, stage: int, device, *, network_properties=False,
                   confirm_prior_test_exposed=False, budget=TOP_LINKS):
    if budget < 1:
        raise ValueError('Global ranking budget must be positive')
    if stage == 5 and not confirm_prior_test_exposed:
        raise ValueError('T6 was evaluated in the previous protocol. Explicitly acknowledge with --confirm-prior-test-exposed')
    base = stage_folder(output, stage)
    out = base/'evaluation'
    if out.exists():
        raise FileExistsError(f'Evaluation already exists: {out}; never overwrite')
    checkpoint = base/'training'/'graphsage_snapshot_batch.pt'
    manifest = json.loads((base/'training'/'training_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('checkpoint_sha256') != sha256(checkpoint):
        raise ValueError('Checkpoint hash mismatch')
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    expected = dict(protocol=PROTOCOL, stage=stage, training_snapshot=SNAPSHOTS[stage-1],
        evaluation_transition=ALL_TRANSITIONS[stage-1], model_type='graphsage',
        next_snapshot_read=False, optimizer='AdamW')
    if any(ck.get(k) != v or manifest.get(k) != v for k, v in expected.items()):
        raise ValueError('Wrong protocol, snapshot, configuration')
    config = TrainingConfig.from_checkpoint(ck)
    if ck['code_sha256'] != code_hashes():
        print('[PROVENANCE] Evaluating a checkpoint trained with earlier source files; both revisions recorded.')
    if any(manifest.get(key) != value for key, value in config.metadata().items()):
        raise ValueError('Training configuration differs from checkpoint')
    for key in ('training_input_sha256', 'final_weights_sha256', 'normalizer_rows',
                'training_nodes', 'training_edges', 'optimizer_updates', 'code_sha256'):
        if manifest.get(key) != ck.get(key):
            raise ValueError(f'Training manifest differs from checkpoint: {key}')
    if ck['optimizer_updates'] != config.epochs:
        raise ValueError('Incomplete training budget')
    folder = snapshot_folder(root, stage)
    if ck['training_input_sha256'] != input_hashes(folder, 'graph'):
        raise ValueError('Training data changed since checkpoint')
    model = DirectedGraphSAGELinkPredictor(**config.model_config())
    model.load_state_dict(ck['model_state_dict'], strict=True)
    if _model_fingerprint(model) != ck['final_weights_sha256']:
        raise ValueError('Weight fingerprint mismatch')
    model.to(device).eval()
    scaler = FeatureScaler(ck['normalizer_mean'], ck['normalizer_std'], ck['normalizer_rows'])
    if scaler.mean.shape != (768,) or scaler.std.shape != (768,) or not torch.isfinite(scaler.mean).all() or not torch.isfinite(scaler.std).all() or not (scaler.std > 0).all():
        raise ValueError('Invalid saved scaler')
    # Only NOW open the next transition and its observed cumulative graph.
    train = load_bundle(folder, prefix='graph')
    if scaler.examples != train.num_nodes:
        raise ValueError('Wrong scaler training population')
    trans = transition_folder(root, stage)
    evaluation_hashes = {**input_hashes(trans, 'inference'), **{f:sha256(trans/f) for f in ('metadata.json', 'positive_edges.edg')}}
    arrival_hashes = input_hashes(snapshot_folder(root, stage+1), 'graph')
    data = load_transition(trans)
    _check_temporal_metadata(ALL_TRANSITIONS[stage-1], data.metadata)
    arrival = load_bundle(snapshot_folder(root, stage+1), prefix='graph')
    verify_arrival(train, data, arrival)
    del train, arrival
    print(f'[EVALUATE] T{stage} -> T{stage+1}; frozen snapshot-only model; '
          f'{data.bundle.num_nodes:,} sources; {len(data.positive_set):,} observed links', flush=True)
    context = prepare_context(data, scaler, device, config.direction, model_type='graphsage')
    metrics, rows, predicted, category_rows = evaluate_ranking(model, context, device, budget=budget)
    sample = sample_directed_negatives(data, seed=config.seed, max_positives=EVAL_POSITIVES)
    probs = predict_probabilities(model, context, sample, batch_size=EVAL_CHUNK)
    d = binary_evaluation(sample.labels.numpy(), probs, threshold=0.5).as_dict()
    d.pop('threshold_from_validation', None)
    d['fixed_threshold'] = 0.5
    topology = []
    if network_properties:
        edges = {(r['source_index'], r['target_index']) for r in predicted}
        for name, es in [('historical', data.historical_edges), ('observed', data.historical_edges|data.positive_set),
                        ('predicted', data.historical_edges|edges)]:
            print(f'[TOPOLOGY] {name}', flush=True)
            topology.append(dict(graph=name, **directed_network_properties(data.bundle.num_nodes, es, path_sources=PATH_SOURCES, seed=config.seed)))
    if evaluation_hashes != {**input_hashes(trans, 'inference'), **{f:sha256(trans/f) for f in ('metadata.json', 'positive_edges.edg')}} or arrival_hashes != input_hashes(snapshot_folder(root, stage+1), 'graph'):
        raise RuntimeError('Evaluation inputs changed during evaluation')
    report = dict(protocol=PROTOCOL, stage=stage, transition=ALL_TRANSITIONS[stage-1],
        checkpoint_sha256=sha256(checkpoint), training_input_sha256=ck['training_input_sha256'],
        evaluation_input_sha256=evaluation_hashes,
        arrival_input_sha256=arrival_hashes, code_sha256=code_hashes(),
        training_config=asdict(config), training_code_sha256=ck['code_sha256'],
        global_top_k_requested=budget,
        ranking=metrics, sampled_binary=d, category_metrics=category_rows, network_properties=topology,
        prior_T6_evaluation_known=True, independent_final_holdout_claim=False,
        evaluation_policy='All eligible ordered pairs, at least one arrival node; raw logits; fixed global budget; fixed threshold only for sampled diagnostics',
        merge_policy='Next stage uses observed cumulative snapshot; never predicted edges',
        limitations=['Retrospective protocol realignment after previous T6 evaluation',
                     'Random node masking approximates cold start, not an observed historical transition',
                     'Arrival text available; follow timestamps unavailable',
                     'Balanced diagnostic scores not calibrated population probabilities'])
    out.mkdir(parents=True, exist_ok=False)
    _atomic_csv(out/'per_source.csv', list(rows[0]), rows)
    _atomic_csv(out/'top_predictions.csv', list(predicted[0]), predicted)
    _atomic_csv(out/'category_metrics.csv', list(category_rows[0]), category_rows)
    if topology:
        _atomic_csv(out/'network_properties.csv', list(topology[0]), topology)
    # Prefix diagnostics to avoid collisions with full-ranking fields.
    combined = dict(stage=stage, transition=ALL_TRANSITIONS[stage-1], **metrics)
    combined.update({f'sampled_{k.removesuffix("_sampled")}':v for k, v in d.items()})
    _atomic_csv(out/'metrics.csv', list(combined), [combined])
    _atomic_json(out/'experiment.json', report)
    print(f"[EVALUATION SAVED] MAP={metrics['full_map']:.8f}; random MAP={metrics['random_expected_map']:.8f}; hits={metrics['global_hits']:,}; {out}", flush=True)


def self_test():
    # Artificial unit-test graph, unrelated to the supplied synthetic dataset.
    n = 24
    rng = np.random.default_rng(77)
    ids = [str(i) for i in range(n)]
    edges = torch.tensor([(i, (i+1)%n) for i in range(n)]+[(i, (i+5)%n) for i in range(n)], dtype=torch.long).t().contiguous()
    b = GraphBundle(
        ids,
        {s:i for i, s in enumerate(ids)},
        torch.from_numpy(rng.normal(size=(n, 768)).astype(np.float32)),
        edges,
        torch.zeros(n, dtype=torch.bool),
        Path('.'),
        'graph'
    )
    a = masked_training_data(b, SEED+1000)
    a2 = masked_training_data(b, SEED+1000)
    assert torch.equal(a.bundle.new_node_mask, a2.bundle.new_node_mask)
    assert a.positive_set|a.historical_edges == edge_set(b)
    p = sample_directed_negatives(a, seed=123)
    neg = set(map(tuple, p.pairs[p.labels == 0].tolist()))
    assert len(neg) == p.negative_count and not neg&edge_set(b)
    print('[OK] Exact incident-edge masking, isolated pseudo-new users, deterministic mask, valid negatives')
    model, scaler, initial, h = train_snapshot(b, torch.device('cpu'), smoke=True)
    assert _model_fingerprint(model) != initial and scaler.examples == n and len(h) == 1
    context = prepare_context(a, scaler, torch.device('cpu'), 'inout')
    m, rows, pred, cats = evaluate_ranking(model, context, torch.device('cpu'), budget=17, progress=False)
    # Brute force exact global ordering and AP on the same small candidate space.
    with torch.inference_mode():
        z = model.encode(context.features, context.neighborhoods)
        all_pairs = [(u, v) for u in range(n) for v in range(n) if u != v and (a.new_mask[u] or a.new_mask[v])]
        # Score one source at a time just as the real evaluator does, avoiding float differences across GEMM shapes.
        triples = []
        for u in range(n):
            tt = np.array([v for s, v in all_pairs if s == u], dtype=np.int64)
            ss = _score_all_targets(model, z, u, tt, torch.device('cpu'), EVAL_CHUNK)
            triples.extend((float(s), u, int(v)) for s, v in zip(ss, tt))
        best = sorted(triples, key=lambda t:(-t[0], t[1], t[2]))[:17]
        assert [(r['source_index'], r['target_index']) for r in pred] == [(u, v) for s, u, v in best]
    assert m['candidates'] == len(all_pairs) and m['positive_edges'] == len(a.positive_set)
    assert sum(r['global_selected'] for r in cats) == 17
    assert 0 <= m['full_map'] <= 1
    print('[OK] Training gradients, full ranking, exact global Top-K, category coverage; no real data read')
    # Exercise non-default settings without changing the historical defaults.
    custom = TrainingConfig(seed=13, epochs=2, mask_fraction=0.25, training_chunk=64,
                            hidden_dim=32, embedding_dim=16, decoder_hidden_dim=24,
                            dropout=0.2, direction="undirected", negative_ratio=2)
    assert TrainingConfig.from_checkpoint(custom.metadata()) == custom
    for overrides in ({'epochs': 0}, {'mask_fraction': 1.0}, {'lr': float('nan')},
                      {'hidden_dim': 0}, {'dropout': 1.0}, {'negative_ratio': 0},
                      {'direction': 'invalid'}):
        try:
            TrainingConfig(**overrides)
        except ValueError:
            pass
        else:
            raise AssertionError(f'Invalid training configuration accepted: {overrides}')
    _, _, _, custom_history = train_snapshot(b, torch.device('cpu'), config=custom)
    assert len(custom_history) == custom.epochs
    assert [row['mask_seed'] for row in custom_history] == [1013, 1014]
    assert all(row['pseudo_new_nodes'] == 6 for row in custom_history)
    print('[OK] Configurable training, validated parameters and checkpoint configuration round-trip')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    for flag in ('self-test', 'dry-run', 'smoke-test', 'train', 'evaluate'):
        modes.add_argument('--'+flag, action='store_true')
    p.add_argument('--stage', type=int, choices=range(1, 6), default=1)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--data-root', type=Path, default=PROJECT_ROOT/'processed'/'graphsage_temporal')
    p.add_argument('--output-dir', type=Path, default=PROJECT_ROOT/'reports'/'snapshot_batch_alignment')
    p.add_argument('--network-properties', action='store_true')
    p.add_argument('--confirm-prior-test-exposed', action='store_true')
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--mask-fraction', type=float, default=None)
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--weight-decay', type=float, default=None)
    p.add_argument('--clip-grad', type=float, default=None)
    p.add_argument('--training-chunk', type=int, default=None)
    p.add_argument('--hidden-dim', type=int, default=None)
    p.add_argument('--embedding-dim', type=int, default=None)
    p.add_argument('--decoder-hidden-dim', type=int, default=None)
    p.add_argument('--dropout', type=float, default=None)
    p.add_argument('--direction', choices=('inout', 'undirected'), default=None)
    p.add_argument('--negative-ratio', type=int, default=None)
    p.add_argument('--top-links', type=int, default=None, help='Global evaluation budget (default: 100000)')
    args = p.parse_args()
    overrides = {field.name: getattr(args, field.name) for field in fields(TrainingConfig)
                 if getattr(args, field.name) is not None}
    if overrides and (args.evaluate or args.self_test):
        p.error('Training parameters are set during training, not evaluation or self-test')
    if args.top_links is not None and not (args.evaluate or args.dry_run):
        p.error('--top-links requires --evaluate or --dry-run')
    try:
        config = TrainingConfig(**overrides)
        budget = TOP_LINKS if args.top_links is None else args.top_links
        if budget < 1:
            raise ValueError('Global ranking budget must be positive')
    except ValueError as exc:
        p.error(str(exc))
    if args.self_test:
        self_test()
        return
    if args.dry_run:
        for i in range(1, 6):
            print(f'[PLAN] Iteration {i}: Train(T{i}: {SNAPSHOTS[i-1]}) -> Evaluate(T{i+1}: {SNAPSHOTS[i]}); merge observed data only')
        print('[TRAINING PARAMETERS]', json.dumps(asdict(config), sort_keys=True))
        print(f'[FROZEN CONFIG] seed={config.seed}; epochs={config.epochs}; mask fraction={config.mask_fraction}; GraphSAGE; global Top-{budget:,}; T6 previously evaluated. No dataset read.')
        return
    if args.network_properties and not args.evaluate:
        p.error('--network-properties requires --evaluate')
    if args.smoke_test and args.stage != 1:
        p.error('Smoke test restricted to T1')
    device = resolve_device(args.device)
    if args.evaluate:
        evaluate_stage(args.data_root, args.output_dir, args.stage, device, network_properties=args.network_properties,
                       confirm_prior_test_exposed=args.confirm_prior_test_exposed, budget=budget)
    else:
        train_stage(args.data_root, args.output_dir, args.stage, device, smoke=args.smoke_test, config=config)


if __name__ == '__main__':
    main()
