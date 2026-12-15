"""Metrics for directed temporal link prediction, adapted from the TF1 GraphSAGE code.

Sampled ROC-AUC, AP, precision, recall and F1 are diagnostic measures, not
estimates of candidate-complete population ranking. Full source-wise MAP
requires ranking all eligible destinations (--rank-validation --max-sources 0).
Sampled MAP averages AP over sources with both positive and negative samples.
Global binary AP is distinct from source-wise MAP.

Run python -m graphsage.metrics --self-test for data-free checks.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BinaryEvaluation:
    roc_auc: float
    average_precision_sampled: float
    precision: float
    recall: float
    f1: float
    threshold: float
    positives: int
    negatives: int
    sampled_map_mixed_sources: float | None = None
    sampled_map_num_sources: int = 0
    positive_sources: int = 0

    def as_dict(self) -> dict:
        return {
            "roc_auc_sampled": self.roc_auc,
            "average_precision_sampled": self.average_precision_sampled,
            "precision_sampled": self.precision,
            "recall_sampled": self.recall,
            "f1_sampled": self.f1,
            "threshold_from_validation": self.threshold,
            "positives": self.positives,
            "negatives": self.negatives,
            "sampled_map_mixed_sources": self.sampled_map_mixed_sources,
            "sampled_map_num_sources": self.sampled_map_num_sources,
            "positive_sources": self.positive_sources,
            "warning": "Metriche su negativi campionati: NON equivalgono a ranking candidate-complete o a precision reale di popolazione",
        }


def _validate(labels, scores) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.ndim != 1 or len(y) == 0 or y.shape != s.shape:
        raise ValueError("Label e score devono essere vettori non vuoti della stessa dimensione")
    if not np.all(np.isfinite(s)):
        raise ValueError("Score non finiti")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("Label diverse da 0 o 1")
    y = y.astype(np.int8, copy=False)
    if not y.any() or y.all():
        raise ValueError("Le metriche richiedono positivi e negativi")
    return y, s


def ranking_auc_ap(labels, scores) -> tuple[float, float]:
    """ROC-AUC and non-interpolated AP; ties handled as score groups."""
    y, s = _validate(labels, scores)
    n = len(y)
    pos = int(y.sum())
    neg = n - pos
    # Ascending for rank-based ROC AUC, with 1-based midranks for ties.
    order = np.argsort(s, kind="mergesort")
    ascending_s = s[order]
    ascending_y = y[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ascending_s) != 0) + 1]
    ends = np.r_[starts[1:], n]
    pos_per_group = np.add.reduceat(ascending_y, starts).astype(np.float64)
    midranks = (starts + 1 + ends).astype(np.float64) / 2.0
    rank_pos_sum = float(np.dot(pos_per_group, midranks))
    auc = (rank_pos_sum - pos * (pos + 1) / 2.0) / (pos * neg)

    # Descending score groups, AP = sum(DeltaRecall * PrecisionAtGroupEnd).
    descending_pos = pos_per_group[::-1]
    descending_size = (ends - starts)[::-1]
    tp = np.cumsum(descending_pos)
    taken = np.cumsum(descending_size)
    ap = float(np.dot(descending_pos / pos, tp / taken))
    return float(auc), ap


def best_f1_threshold(labels, scores) -> float:
    """Choose threshold maximizing F1 on VALIDATION only; deterministic ties."""
    y, s = _validate(labels, scores)
    order = np.argsort(-s, kind="mergesort")
    sorted_scores = s[order]
    sorted_y = y[order]
    group_ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(y) - 1]
    tp = np.cumsum(sorted_y, dtype=np.int64)[group_ends]
    predicted = group_ends + 1
    p = int(y.sum())
    f1 = (2 * tp) / (p + predicted)
    best = int(np.argmax(f1))
    return float(sorted_scores[group_ends[best]])


def binary_evaluation(labels, scores, *, threshold: float = 0.5,
                      source_indices=None) -> BinaryEvaluation:
    y, s = _validate(labels, scores)
    if not np.isfinite(threshold):
        raise ValueError("Threshold non finito")
    auc, ap = ranking_auc_ap(y, s)
    predictions = s >= threshold
    tp = int(np.sum((y == 1) & predictions))
    fp = int(np.sum((y == 0) & predictions))
    fn = int(np.sum((y == 1) & (~predictions)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0

    sampled_map = None
    mixed_sources = 0
    positive_sources = 0
    if source_indices is not None:
        sources = np.asarray(source_indices).reshape(-1)
        if sources.shape != y.shape:
            raise ValueError("source_indices deve contenere una sorgente per coppia")
        order = np.argsort(sources, kind="stable")
        sorted_sources = sources[order]
        splits = np.r_[0, np.flatnonzero(sorted_sources[1:] != sorted_sources[:-1]) + 1, len(y)]
        per_source_aps: list[float] = []
        for start, end in zip(splits[:-1], splits[1:]):
            yy = y[order[start:end]]
            if yy.any():
                positive_sources += 1
                if not yy.all():
                    mixed_sources += 1
                    per_source_aps.append(ranking_auc_ap(yy, s[order[start:end]])[1])
        if per_source_aps:
            sampled_map = float(np.mean(per_source_aps))

    return BinaryEvaluation(auc, ap, precision, recall, f1, float(threshold),
                            int(y.sum()), int((1 - y).sum()), sampled_map,
                            mixed_sources, positive_sources)


def _self_test() -> None:
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8])
    auc, ap = ranking_auc_ap(y, s)
    assert np.isclose(auc, 0.75) and np.isclose(ap, (1.0 + 2.0/3.0) / 2)
    # Perfect separation incl ties within same class.
    assert ranking_auc_ap([1, 1, 0, 0], [0.8, 0.8, 0.1, 0.1]) == (1.0, 1.0)
    assert ranking_auc_ap([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]) == (0.5, 0.5)
    th = best_f1_threshold(y, s)
    assert np.isclose(th, .35)
    report = binary_evaluation(y, s, threshold=th, source_indices=[0, 1, 0, 1])
    assert report.positives == 2 and report.negatives == 2
    assert report.sampled_map_num_sources == 2
    assert np.isclose(report.f1, 0.8)
    try:
        ranking_auc_ap([1, 1], [.2, .4])
    except ValueError:
        pass
    else:
        raise AssertionError("Should reject single-class input")
    print("[OK] Metrics: ROC-AUC, AP, threshold validation, F1, sampled MAP, tie handling")


# --- Directed, candidate-complete PER-SOURCE ranking (validation only). ---
# Deliberately separate from sampled ROC-AUC/AP above. Scores are computed for
# EVERY eligible destination of each selected source, in small GPU chunks.
# Full exact MAP is obtained with --max-sources 0. No huge N x N matrix.


def _eligible_targets(source: int, new_mask: np.ndarray,
                      new_targets: np.ndarray, all_targets: np.ndarray) -> np.ndarray:
    """Enumerate admissible destinations without self-loops or historical edges."""
    if new_mask[source]:
        return all_targets[all_targets != source]
    return new_targets


def _rank_source(targets: np.ndarray, scores: np.ndarray,
                 positive_targets: set[int], ks: tuple[int, ...]) -> tuple[dict, np.ndarray]:
    """Exact AP for one source, all eligible candidates; deterministic ties."""
    if len(targets) != len(scores) or not np.isfinite(scores).all():
        raise ValueError('Score candidati non finiti o non allineati')
    if positive_targets and not positive_targets.issubset(set(targets.tolist())):
        raise ValueError('Ground truth contiene destinatari non ammissibili')
    order = np.lexsort((targets, -scores))
    positives = np.isin(targets[order], np.fromiter(positive_targets, dtype=np.int64))
    npos = len(positive_targets)
    if npos:
        hit_positions = np.flatnonzero(positives) + 1
        ap = float(np.mean(np.arange(1, npos+1) / hit_positions))
    else:
        ap = None
    summary = {'positives': npos, 'candidates': len(targets), 'ap_full': ap}
    for k in ks:
        take = min(k, len(targets))
        rel = positives[:take]
        hits = int(rel.sum())
        summary[f'hits_at_{k}'] = hits
        summary[f'precision_at_{k}'] = hits / take if take else 0.0
        summary[f'recall_at_{k}'] = hits/npos if npos else None
        denom = min(k, npos)
        if denom:
            ranks = np.flatnonzero(rel) + 1
            summary[f'ap_at_{k}'] = float(np.sum(np.arange(1,len(ranks)+1)/ranks) / denom)
        else:
            summary[f'ap_at_{k}'] = None
    return summary, order


def _candidate_sources(mask: np.ndarray, max_sources: int, seed: int) -> np.ndarray:
    """Fixed, label-independent cohort stratified 50:50 old/new where possible."""
    if max_sources < 0:
        raise ValueError('--max-sources deve essere >= 0')
    n = len(mask)
    if max_sources == 0 or max_sources >= n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    old = np.flatnonzero(~mask)
    new = np.flatnonzero(mask)
    nold = min(len(old), max_sources // 2)
    nnew = min(len(new), max_sources - nold)
    if nold + nnew < max_sources:
        nold += min(len(old) - nold, max_sources - nold - nnew)
    chosen = np.r_[rng.choice(old, nold, replace=False), rng.choice(new, nnew, replace=False)]
    return np.sort(chosen.astype(np.int64))


def _category_label(source: int, target: int, mask: np.ndarray) -> str:
    return ('new' if mask[source] else 'old') + '->' + ('new' if mask[target] else 'old')


def _source_positive_index(positive_pairs) -> dict[int, set[int]]:
    """Index observed positive destinations by source for ranking evaluation."""
    result: dict[int,set[int]] = {}
    for a,b in positive_pairs.tolist():
        result.setdefault(int(a), set()).add(int(b))
    return result


def _model_from_checkpoint(path, device, *, phase: str = 'validation'):
    """Only load trusted local project checkpoints, using safe weight-only IO."""
    from pathlib import Path
    import torch
    from .models import DirectedGraphSAGELinkPredictor, FeatureOnlyLinkPredictor
    from .supervised_train import TRAIN_TRANSITIONS, VALIDATION_TRANSITION, TEST_TRANSITION
    path = Path(path)
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(ck, dict):
        raise ValueError('Checkpoint non e un dizionario')
    if phase == 'validation':
        train_expected = list(TRAIN_TRANSITIONS)
        val_expected = VALIDATION_TRANSITION
        if ck.get('rolling_stage') not in (None, 3):
            raise ValueError('La validation richiede checkpoint Stage 3, non il refit')
    elif phase == 'final_test':
        train_expected = [*TRAIN_TRANSITIONS, VALIDATION_TRANSITION]
        val_expected = None
        if (ck.get('rolling_stage') != 4
                or ck.get('rolling_protocol') != 'expanding_window_from_scratch'
                or ck.get('threshold_from_validation') is not None):
            raise ValueError('TEST: richiesto checkpoint stage 4, senza threshold della validation')
    else:
        raise ValueError('Fase del checkpoint sconosciuta')
    if ck.get('training_transitions') != train_expected:
        raise ValueError(f'Checkpoint con transizioni incompatibili per {phase}')
    if ck.get('validation_transition') != val_expected or ck.get('test_transition') != TEST_TRANSITION:
        raise ValueError(f'Checkpoint con split incompatibile per {phase}')
    cfg = ck['model_config']
    mt = ck.get('model_type', cfg.get('model_type', 'graphsage'))
    kwargs = dict(input_dim=int(cfg['input_dim']),hidden_dim=int(cfg['hidden_dim']),
                  embedding_dim=int(cfg['embedding_dim']),
                  decoder_hidden_dim=int(cfg['decoder_hidden_dim']),
                  dropout=float(cfg['dropout']))
    if kwargs['input_dim'] != 768:
        raise ValueError('Le feature degli snapshot richiedono 768 dimensioni')
    if mt in ('graphsage', 'graphsage_popularity'):
        use_pop = mt == 'graphsage_popularity'
        if bool(cfg.get('use_target_popularity', False)) != use_pop:
            raise ValueError('Configurazione popolarita incoerente con model_type')
        net = DirectedGraphSAGELinkPredictor(
            **kwargs, direction=cfg['direction'], use_target_popularity=use_pop)
    elif mt == 'features_only':
        net = FeatureOnlyLinkPredictor(**kwargs)
    else:
        raise ValueError('Tipo modello nel checkpoint non riconosciuto')
    net.load_state_dict(ck['model_state_dict'], strict=True)
    net.to(device).eval()
    mu = ck['normalizer_mean'].to(device)
    std = ck['normalizer_std'].to(device)
    if (mu.shape != (768,) or std.shape != (768,) or bool((std <= 0).any().item())
            or not bool(torch.isfinite(mu).all().item()) or not bool(torch.isfinite(std).all().item())):
        raise ValueError('Scaler checkpoint non valido')
    return net, ck, mt, mu, std


def _ranking_target_popularity(data, net, device):
    if not getattr(net, 'uses_target_popularity', False):
        return None
    from .models import historical_target_popularity
    return historical_target_popularity(
        data.bundle.edge_index, data.bundle.num_nodes, device=device,
        new_node_mask=data.bundle.new_node_mask)


def _score_ranking_logits(net, embeddings, pairs, prior):
    if getattr(net, 'uses_target_popularity', False):
        if prior is None:
            raise ValueError('Prior storico mancante in fase di ranking')
        return net.score_logits(embeddings, pairs, target_popularity=prior)
    return net.score_logits(embeddings, pairs)


def _optional_checkpoint_map(args) -> dict:
    checkpoints = {'graphsage': args.graphsage_checkpoint,
                   'features_only': args.baseline_checkpoint}
    if args.popularity_checkpoint is not None:
        checkpoints['graphsage_popularity'] = args.popularity_checkpoint
    return checkpoints


def _evaluate_ranking_model(data, checkpoint_path, sources: np.ndarray,
                            *, device, ks: tuple[int,...], top_links: int,
                            batch_size: int, seed: int,
                            output_folder, plot: bool,
                            phase: str = 'validation',
                            collect_categories: bool = False) -> dict:
    import heapq
    import torch
    from .aggregators import build_mean_neighborhoods
    from .utils import sha256, write_csv, write_json, prediction_figure, top_scores_figure
    from .models import GraphBundle
    from pathlib import Path

    output_folder = Path(output_folder)
    net, ck, mt, mu, std = _model_from_checkpoint(checkpoint_path, device, phase=phase)
    data_bundle: GraphBundle = data.bundle
    features = (data_bundle.x.to(device) - mu) / std
    neighborhoods = (build_mean_neighborhoods(data_bundle.edge_index, data_bundle.num_nodes,
                     direction=ck['model_config']['direction'], device=device)
                     if mt in ('graphsage', 'graphsage_popularity') else None)
    mask = data.new_mask
    new_targets = np.flatnonzero(mask).astype(np.int64)
    all_targets = np.arange(len(mask), dtype=np.int64)
    positive_by_source = _source_positive_index(data.positive_pairs)
    prior = _ranking_target_popularity(data, net, device)
    per_source: list[dict] = []
    category_rows: list[dict] = []
    heap: list[tuple[float,int,int]] = []
    count_candidates = 0
    n = len(sources)
    with torch.inference_mode():
        embeddings = net.encode(features, neighborhoods)
        for position, source in enumerate(sources):
            source = int(source)
            targets = _eligible_targets(source, mask, new_targets, all_targets)
            m = len(targets)
            if not m:
                raise ValueError('Sorgente senza candidati ammissibili')
            raw_logits = np.empty(m, dtype=np.float32)
            for i in range(0,m,batch_size):
                j = min(i+batch_size,m)
                pairs = torch.empty((j-i,2),dtype=torch.long,device=device)
                pairs[:,0] = source
                pairs[:,1] = torch.as_tensor(targets[i:j],dtype=torch.long,device=device)
                logits = _score_ranking_logits(net, embeddings, pairs, prior)
                raw_logits[i:j] = logits.cpu().numpy()
            if not np.isfinite(raw_logits).all():
                raise FloatingPointError(f'Score non finiti alla sorgente {source}')
            summary, order = _rank_source(targets, raw_logits,
                                          positive_by_source.get(source,set()),ks)
            summary['source_index'] = source
            summary['source_new'] = bool(mask[source])
            summary['source_id'] = data_bundle.node_ids[source]
            per_source.append(summary)
            if collect_categories:
                # Restrict the already complete source ranking to each category.
                # No additional scoring, no sampled negatives.
                full_rank_targets = targets[order]
                for cat, cat_targets in _category_targets(source, mask,
                        np.flatnonzero(~mask), new_targets):
                    if not len(cat_targets):
                        continue
                    is_cat = np.isin(full_rank_targets, cat_targets, assume_unique=True)
                    cat_rank_targets = full_rank_targets[is_cat]
                    cat_order = np.searchsorted(cat_targets, cat_rank_targets)
                    true_targets = positive_by_source.get(source, set())
                    cat_true = {int(t) for t in true_targets
                                if (bool(mask[int(t)]) == cat.endswith('new'))}
                    cat_metrics = _category_ranking_summary(
                        cat_targets, cat_order, cat_true, ks)
                    category_rows.append({'model':mt,'category':cat,
                        'source_index':source,'source_id':data_bundle.node_ids[source],
                        **cat_metrics})
            count_candidates += m
            # Exact top-L over selected source cohort: every target for every selected
            # source is ranked; the best L for each source suffice for global top-L.
            for idx in order[:min(top_links,m)]:
                tgt = int(targets[idx])
                val = float(raw_logits[idx])
                item = (val, -source, -tgt)
                if len(heap) == top_links and item <= heap[0]:
                    # Per-source order is descending: all remaining are worse.
                    break
                if len(heap) < top_links:
                    heapq.heappush(heap,item)
                elif item > heap[0]:
                    heapq.heapreplace(heap,item)
            if (position+1) % 100 == 0 or position+1 == n:
                print(f'[{mt}] sorgenti {position+1:,}/{n:,}, coppie {count_candidates:,}')
    top = sorted(heap, reverse=True)
    top_rows = []
    label_key = 'observed_in_test' if phase == 'final_test' else 'observed_in_validation'
    for rank, (raw_logit, minus_src, minus_tgt) in enumerate(top, 1):
        src,tgt = -minus_src,-minus_tgt
        top_rows.append({
            'rank_global':rank,'source_index':src,'target_index':tgt,
            'source_id':data_bundle.node_ids[src], 'target_id':data_bundle.node_ids[tgt],
            'source_new':bool(mask[src]),'target_new':bool(mask[tgt]),
            'category':_category_label(src,tgt,mask),
            'logit':raw_logit, 'score':float(1.0 / (1.0 + np.exp(-np.clip(raw_logit,-80,80)))),
            label_key:(src,tgt) in data.positive_set,
        })
    positives_cohort = sum(len(positive_by_source.get(int(u),set())) for u in sources)
    positive_rows = [r for r in per_source if r['positives']]
    total_hits = sum(int(r[label_key]) for r in top_rows)
    metrics = {
        'map_full_destinations': float(np.mean([r['ap_full'] for r in positive_rows])) if positive_rows else None,
        'positive_sources':len(positive_rows),'sources_evaluated':len(sources),
        'sources_without_positives':len(sources)-len(positive_rows),
        'candidate_pairs_scored':count_candidates,
        'positives_cohort':positives_cohort,
        'global_top_links_returned':len(top_rows),
        'global_top_links_true_positives':total_hits,
        'global_precision_at_top_links':total_hits/len(top_rows) if top_rows else None,
        'global_recall_at_top_links_cohort':total_hits/positives_cohort if positives_cohort else None,
    }
    for k in ks:
        metrics[f'map_at_{k}'] = (float(np.mean([r[f'ap_at_{k}'] for r in positive_rows]))
                                  if positive_rows else None)
        metrics[f'precision_at_{k}_macro_all_sources'] = float(np.mean([r[f'precision_at_{k}'] for r in per_source]))
        metrics[f'recall_at_{k}_macro_positive_sources'] = (float(np.mean([r[f'recall_at_{k}'] for r in positive_rows]))
                                                        if positive_rows else None)
        metrics[f'hits_at_{k}_all_sources'] = sum(r[f'hits_at_{k}'] for r in per_source)
    if phase == 'final_test':
        # Fixed global link budget F1: TP, FP=top_links-TP, FN=observed-TP.
        metrics['global_f1_at_top_links'] = (
            (2*total_hits)/(len(top_rows)+positives_cohort)
            if len(top_rows)+positives_cohort else None)
    for cat in ('old->new','new->old','new->new'):
        # Full AP for category-restricted candidate lists is separately measured
        # in a later optional drill-down. Here report outcome of global top-L.
        subset = [r for r in top_rows if r['category'] == cat]
        metrics[f'global_top_links_{cat}_selected'] = len(subset)
        metrics[f'global_top_links_{cat}_observed'] = sum(r[label_key] for r in subset)

    output_folder.mkdir(parents=True,exist_ok=True)
    per_columns = ['source_index','source_id','source_new','positives','candidates','ap_full'] + [
        field for k in ks for field in (f'hits_at_{k}',f'precision_at_{k}',f'recall_at_{k}',f'ap_at_{k}')]
    write_csv(output_folder/'per_source.csv',per_source,per_columns)
    top_columns = ['rank_global','source_index','target_index','source_id','target_id',
                   'source_new','target_new','category','logit','score',label_key]
    write_csv(output_folder/'top_predictions.csv',top_rows,top_columns)
    if plot:
        # The existing plotting utilities use this internal key. Do not write a
        # misleading validation label into test CSVs.
        plot_rows = [dict(r,observed_in_validation=r[label_key]) for r in top_rows[:20]]
        title_period = 'TEST Jan–Jul → Jul 2025' if phase == 'final_test' else 'validation 2024 → Jan–Jul 2025'
        prediction_figure(plot_rows,output_folder/'prediction_network_preview.png',
                          title=f'{mt} — {title_period}',seed=seed)
        top_scores_figure(plot_rows,output_folder/'top_scores_preview.png',
                          title=f'{mt} — esempi di link, {title_period}')
    if collect_categories:
        if phase != 'final_test':
            raise ValueError('Riepiloghi categoria estesi solo in modalita final_test')
        columns = list(category_rows[0]) if category_rows else []
        if columns:
            write_csv(output_folder/'per_source_category.csv',category_rows,columns)
    summary = {
        'model_type':mt,'checkpoint':str(checkpoint_path),
        'checkpoint_sha256':sha256(checkpoint_path),
        'checkpoint_best_epoch':int(ck['best_epoch']),
        'checkpoint_threshold_sampled_validation':(
            float(ck['threshold_from_validation']) if ck['threshold_from_validation'] is not None else None),
        'ranking_metrics':metrics,
        'scope':'FULL all sources' if len(sources)==data_bundle.num_nodes else 'COHORT selected sources; complete destinations per source',
        'ranking_definition':'Rank by raw logits, deterministic ties by ascending target index; full AP per source; macro over sources with >=1 observed positive; AP@k denominator min(k, positives)',
        'eligibility':'directed (u,v), u != v, at least one new user, and all old->old pairs excluded',
        'ground_truth':('positive_edges.edg of FINAL TEST, only for evaluation, never added to encoder'
                        if phase == 'final_test' else
                        'positive_edges.edg of validation ONLY, never added to encoder graph'),
        'limitations':[
            'No timestamps of real follow; first observed in snapshot only',
            'Scores sigmoid not calibrated for real world prevalence',
            'Full MAP is complete only if all sources are evaluated',
            'P@K computed over candidate destinations for each selected source; no balanced negatives',
        ],
    }
    write_json(output_folder/'summary.json',summary)
    if collect_categories:
        by_category = []
        for cat in _DIAG_CATEGORIES:
            subset = [r for r in category_rows if r['category'] == cat]
            nonempty = [r for r in subset if r['positives']]
            result = {
                'model':mt,'category':cat,'sources_evaluated':len(subset),
                'positive_sources':len(nonempty),
                'eligible_candidates':sum(r['candidates'] for r in subset),
                'positives_observed':sum(r['positives'] for r in subset),
                'map_on_positive_sources':float(np.mean([r['ap_full'] for r in nonempty])) if nonempty else None,
            }
            for k in ks:
                result[f'map_at_{k}'] = float(np.mean([r[f'ap_at_{k}'] for r in nonempty])) if nonempty else None
                result[f'precision_at_{k}_all_sources'] = float(np.mean([r[f'precision_at_{k}'] for r in subset])) if subset else None
                result[f'recall_at_{k}_positive_sources'] = float(np.mean([r[f'recall_at_{k}'] for r in nonempty])) if nonempty else None
            by_category.append(result)
    else:
        by_category = []
    return {'metrics':metrics,'summary':summary,'top_rows':top_rows,
            'category_metrics':by_category}


def _verified_previous_rankings(args, folder, sources, all_possible):
    """Reuse original full validation summaries, verified before only scoring the variant.

    This is not a new inference result. The reference report remains immutable,
    and output clearly records the reference artifact and its SHA-256.
    """
    if args.reference_ranking_report is None:
        return None
    if args.popularity_checkpoint is None:
        raise ValueError('--reference-ranking-report richiede --popularity-checkpoint')
    if args.network_properties:
        raise ValueError('Con --reference-ranking-report non usare --network-properties: '
                         'il confronto topologico e disponibile dal run originale')
    from .utils import sha256
    import json,hashlib
    path = args.reference_ranking_report
    if not path.is_file():
        raise FileNotFoundError(f'Report precedente assente: {path}')
    meta = json.loads(path.read_text(encoding='utf-8'))
    if (meta.get('transition') != '2024__to__Jan-Jul_25'
            or meta.get('seed') != args.seed
            or meta.get('top_links_budget') != args.top_links
            or meta.get('ks') != list(args.ks)
            or meta.get('selected_sources') != len(sources)
            or meta.get('all_candidate_pairs') != all_possible
            or meta.get('selected_source_indices_sha256') != hashlib.sha256(sources.tobytes()).hexdigest()
            or meta.get('network_properties') is None):
        raise ValueError('Il ranking di riferimento ha coorte/budget/split/seed non compatibili')
    for name in ('inference-G.json','inference-id_map.json','inference-feats.npy',
                 'positive_edges.edg','metadata.json'):
        if meta['input_sha256'].get(name) != sha256(folder/name):
            raise ValueError(f'Input del ranking di riferimento modificato: {name}')
    for mt,p in [('graphsage',args.graphsage_checkpoint),('features_only',args.baseline_checkpoint)]:
        reference = meta['models'][mt]
        if reference.get('checkpoint_sha256') != sha256(p):
            raise ValueError(f'Checkpoint di riferimento modificato: {mt}')
        expected_pairs = all_possible if len(sources) == meta['all_sources'] else None
        if (expected_pairs is not None and
                reference['ranking_metrics']['candidate_pairs_scored'] != expected_pairs):
            raise ValueError('Numero coppie incompatibile nel ranking precedente')
        if reference['ranking_metrics']['global_top_links_returned'] != args.top_links:
            raise ValueError(f'Budget diverso nella reference: {mt}')
    print(f'[RIUSO] Ranking completo GraphSAGE e baseline verificato con SHA-256: {path}')
    return meta


def _validation_ranking(args) -> None:
    from pathlib import Path
    import hashlib
    import platform
    import torch
    from .minibatch import load_transition
    from .supervised_train import VALIDATION_TRANSITION, resolve_device
    from .utils import sha256, write_json, write_csv, directed_network_properties
    if args.top_links < 1 or args.batch_size < 1:
        raise ValueError('--top-links e --batch-size devono essere positivi')
    if args.max_sources < 0:
        raise ValueError('--max-sources deve essere >=0')
    if not args.ks or any(k<1 for k in args.ks) or len(args.ks) != len(set(args.ks)):
        raise ValueError('--ks non validi')
    if args.network_properties and args.max_sources != 0:
        raise ValueError('--network-properties richiede --max-sources 0 (top-L completo)')
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError('Directory output non vuota: specificare una nuova --output-dir o --overwrite')
    device = resolve_device(args.device)
    folder = args.data_root/'transitions'/VALIDATION_TRANSITION
    print(f'[VALIDATION ONLY] Lettura transizione: {folder}')
    data = load_transition(folder)
    mask = data.new_mask
    sources = _candidate_sources(mask,args.max_sources,args.seed)
    all_possible = int(2*int((~mask).sum())*int(mask.sum()) + int(mask.sum())*(int(mask.sum())-1))
    print(f'[INFO] {len(sources):,} sorgenti selezionate / {len(mask):,}, {all_possible:,} coppie eleggibili totali')
    if len(sources) == len(mask):
        print('[INFO] Ranking COMPLETO su tutte le sorgenti; score calcolati a chunk')
    else:
        print('[INFO] DEMO: sorgenti selezionate senza usare le label; ranking completo dei loro destinatari')
    if args.network_properties:
        print('[INFO] Topologia su grafo pieno con Louvain, clustering e BFS campionata: operazione CPU')
    reference = _verified_previous_rankings(args, folder, sources, all_possible)
    results = ({mt:{'summary':reference['models'][mt],
                    'metrics':reference['models'][mt]['ranking_metrics'],
                    'top_rows':[]} for mt in ('graphsage','features_only')}
               if reference is not None else {})
    active = ({'graphsage_popularity':args.popularity_checkpoint} if reference is not None
              else _optional_checkpoint_map(args))
    for mt,check in active.items():
        print(f'[MODELLO] {mt}: {check}')
        r = _evaluate_ranking_model(data,check,sources,device=device,
                                    ks=args.ks,top_links=args.top_links,
                                    batch_size=args.batch_size,seed=args.seed,
                                    output_folder=args.output_dir/mt,plot=not args.no_plots)
        if r['summary']['model_type'] != mt:
            raise ValueError(f'Checkpoint sbagliato per {mt}: {check}')
        results[mt] = r
        print(f"[OK] {mt}: MAP(full dest)={r['metrics']['map_full_destinations']}, "
              f"top-{args.top_links} hits={r['metrics']['global_top_links_true_positives']}")
    if len(sources) == len(mask):
        for mt, rr in results.items():
            if rr['metrics']['candidate_pairs_scored'] != all_possible:
                raise AssertionError(f'Numero coppie incomplete per {mt}')
    common = ['map_full_destinations',*[f'map_at_{k}' for k in args.ks],
              *[f'precision_at_{k}_macro_all_sources' for k in args.ks],
              *[f'recall_at_{k}_macro_positive_sources' for k in args.ks],
              'global_precision_at_top_links','global_recall_at_top_links_cohort']
    rows = []
    for k in common:
        a = results['graphsage']['metrics'].get(k)
        b = results['features_only']['metrics'].get(k)
        row={'metric':k,'graphsage':a,'features_only':b,
             'difference_graphsage_minus_baseline': a-b if a is not None and b is not None else None}
        if 'graphsage_popularity' in results:
            c=results['graphsage_popularity']['metrics'].get(k)
            row.update(graphsage_popularity=c,
                       difference_popularity_minus_graphsage=(c-a if c is not None and a is not None else None))
        rows.append(row)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    write_csv(args.output_dir/'comparison.csv',rows,list(rows[0]))
    topology_rows = []
    if args.network_properties:
        edge_history = data.historical_edges
        all_real = edge_history | data.positive_set
        for label,edges in [
            ('history', edge_history),('actual_validation', all_real),
            ('predicted_graphsage',edge_history | {
                (r['source_index'],r['target_index']) for r in results['graphsage']['top_rows']}),
            ('predicted_features_only',edge_history | {
                (r['source_index'],r['target_index']) for r in results['features_only']['top_rows']}),
            *([('predicted_graphsage_popularity',edge_history | {
                (r['source_index'],r['target_index']) for r in results['graphsage_popularity']['top_rows']})]
              if 'graphsage_popularity' in results else [])
        ]:
            print(f'[TOPOLOGIA] {label}: {len(edges):,} archi')
            props = directed_network_properties(data.bundle.num_nodes, edges,
                                                path_sources=args.path_sources,seed=args.seed)
            topology_rows.append({'graph':label,**props})
        write_csv(args.output_dir/'network_properties.csv',topology_rows,list(topology_rows[0]))
        write_json(args.output_dir/'network_properties.json',{
            'notes':['I grafi predetti contengono top-L archi, non un numero di archi predetti calibrato.',
                     'Il grafo reale e usato SOLO dopo il ranking, come riferimento nella validation.',
                     'Short path = stima BFS su LCC proiezione non orientata; Louvain seed fisso.'],
            'rows':topology_rows})
    write_json(args.output_dir/'experiment.json',{
        'schema_version':1,'phase':'validation only, test transition NEVER opened',
        'environment': {'python':platform.python_version(), 'pytorch':torch.__version__,
                        'numpy':np.__version__,
                        'networkx':__import__('networkx').__version__ if args.network_properties else 'not loaded'},
        'code_sha256': {name:sha256(Path(__file__).parent/name) for name in ('metrics.py','utils.py','models.py','aggregators.py','prediction.py','minibatch.py')},
        'selected_source_indices_sha256':hashlib.sha256(sources.tobytes()).hexdigest(),
        'transition':VALIDATION_TRANSITION,'seed':args.seed,
        'sources_selection':'all' if args.max_sources==0 else 'uniform without labels, stratified old/new 1:1',
        'selected_sources':len(sources),'all_sources':data.bundle.num_nodes,
        'all_candidate_pairs':all_possible,
        'top_links_budget':args.top_links,'ks':list(args.ks),
        'batch_size':args.batch_size,'network_properties':args.network_properties,
        'actual_ground_truth_positive_count':len(data.positive_set),
        'input_sha256':{name:sha256(folder/name) for name in (
            'inference-G.json','inference-id_map.json','inference-feats.npy','positive_edges.edg','metadata.json')},
        'models':{key:res['summary'] for key,res in results.items()},
        'reference_ranking': ({'path':str(args.reference_ranking_report),
                              'sha256':sha256(args.reference_ranking_report),
                              'reused_models':['graphsage','features_only']}
                             if reference is not None else None),
        'comparison':rows,
        'network_property_rows':topology_rows,
        'limitations':[
            'No test labels read; do NOT use these results as held-out final test',
            'Scores across all destinations per source; global AP/AUC of all pairs is NOT calculated',
            'Ranking demo MAP over cohort is NOT MAP over all sources',
            'No future graph edges in encoder, features from arrival snapshot available',
            'Same top-L budget across models; topology gap versus actual graph can reflect number of added edges',
        ],
    })
    print(f'[SALVATO] {args.output_dir}/comparison.csv, experiment.json')
    print('[COMPLETATO] Ranking VALIDATION e esempi predetti generati; test finale NON LETTO')


# --- Independent category-specific ranking audit (validation only). ---
# This does not change the existing ranking: it is a separate experiment
# with separate outputs and all eligible destinations per selected source,
# without reading the final held-out transition.

_DIAG_CATEGORIES = ('old->new', 'new->old', 'new->new')
_DIAG_MODELS = ('graphsage', 'features_only', 'random', 'target_popularity')


def _category_targets(source: int, mask: np.ndarray,
                      old: np.ndarray, new: np.ndarray) -> list[tuple[str, np.ndarray]]:
    if not bool(mask[source]):
        return [('old->new', new)]
    return [('new->old', old), ('new->new', new[new != source])]


def _expected_random_ap(n: int, m: int) -> float | None:
    """Expected AP for a uniform permutation of m positives among n candidates."""
    if not 0 <= m <= n or n < 1:
        raise ValueError('Positivi/candidati non validi per l\'aspettativa casuale')
    if m == 0:
        return None
    if n == 1:
        return 1.0
    harmonic = float(np.sum(1.0 / np.arange(1, n + 1, dtype=np.float64)))
    return float(harmonic/n + (m-1)*(n-harmonic)/(n*(n-1)))


def _category_ranking_summary(targets: np.ndarray, order: np.ndarray,
                              positives: set[int], ks: tuple[int, ...]) -> dict:
    """Exact category AP, P@K and R@K; AP is undefined for sources without positives."""
    n = len(targets)
    m = len(positives)
    if order.ndim != 1 or len(order) != n:
        raise ValueError('Ranking categoria non allineato')
    # Targets are in ascending order, with unique IDs by construction.
    positive_array = np.fromiter(positives, dtype=np.int64, count=m)
    if m and not bool(np.isin(positive_array, targets).all()):
        raise ValueError('Label positive fuori dalla categoria dei candidati')
    hit_mask = np.isin(targets[order], positive_array, assume_unique=False)
    hits = np.flatnonzero(hit_mask) + 1  # indici 1-based
    if len(hits) != m:
        raise AssertionError('Numero di label positive incoerente con il ranking')
    summary: dict = {
        'positives':m,'candidates':n,
        'positive_rate':m/n if n else None,
        'ap_full':float(np.mean(np.arange(1,m+1,dtype=np.float64)/hits)) if m else None,
        'expected_random_ap':_expected_random_ap(n,m) if n else None,
    }
    for k in ks:
        take = min(k,n)
        n_hits = int(np.searchsorted(hits, take, side='right'))
        summary[f'hits_at_{k}'] = n_hits
        summary[f'precision_at_{k}'] = n_hits/take if take else 0.0
        summary[f'recall_at_{k}'] = n_hits/m if m else None
        denominator = min(k,m)
        summary[f'ap_at_{k}'] = (
            float(np.sum(np.arange(1,n_hits+1,dtype=np.float64)/hits[:n_hits])/denominator)
            if denominator else None
        )
    return summary


def _ranking_summary_without_positives(n: int, ks: tuple[int, ...]) -> dict:
    summary = {'positives':0, 'candidates':n, 'positive_rate':0.0,
               'ap_full':None, 'expected_random_ap':None}
    for k in ks:
        summary.update({f'hits_at_{k}':0, f'precision_at_{k}':0.0,
                        f'recall_at_{k}':None, f'ap_at_{k}':None})
    return summary


def _score_all_targets(net, embeddings, source: int, targets: np.ndarray,
                       device, batch_size: int, *, prior=None) -> np.ndarray:
    import torch
    raw = np.empty(len(targets), dtype=np.float32)
    for start in range(0,len(targets),batch_size):
        stop = min(start+batch_size,len(targets))
        pairs = torch.empty((stop-start,2), device=device, dtype=torch.long)
        pairs[:,0] = source
        pairs[:,1] = torch.as_tensor(targets[start:stop], device=device, dtype=torch.long)
        raw[start:stop] = _score_ranking_logits(net,embeddings,pairs,prior).detach().cpu().numpy()
    if not bool(np.isfinite(raw).all()):
        raise FloatingPointError('Score del modello non finiti')
    return raw


def _diagnostic_per_source(data, sources: np.ndarray, *, ks: tuple[int,...],
                           seed: int, checkpoints: dict, device,
                           batch_size: int, output_folder) -> list[dict]:
    """Exact category ranking for two models and two baselines with a common seed."""
    import torch
    from pathlib import Path
    from .aggregators import build_mean_neighborhoods
    from .utils import write_csv
    output_folder = Path(output_folder)
    mask = data.new_mask
    old = np.flatnonzero(~mask).astype(np.int64)
    new = np.flatnonzero(mask).astype(np.int64)
    positive_by_source = _source_positive_index(data.positive_pairs)
    indeg = np.bincount(data.bundle.edge_index[1].numpy(),
                        minlength=data.bundle.num_nodes).astype(np.int64)
    positive_category_counts: dict[str, int] = {c:0 for c in _DIAG_CATEGORIES}
    row_fields = ['model','category','source_index','source_id','source_new','positives',
                  'candidates','positive_rate','ap_full','expected_random_ap'] + [
                    field for k in ks for field in (f'hits_at_{k}',f'precision_at_{k}',
                                                  f'recall_at_{k}',f'ap_at_{k}')]
    evaluated_models = (*checkpoints.keys(), 'random', 'target_popularity')
    all_rows: dict[str,list[dict]] = {model:[] for model in evaluated_models}
    for model_name in evaluated_models:
        net = embeddings = None
        if model_name in checkpoints:
            net, ck, got_model, mean, std = _model_from_checkpoint(checkpoints[model_name],device)
            if got_model != model_name:
                raise ValueError(f'Checkpoint per {model_name} non corrisponde al modello atteso')
            x = (data.bundle.x.to(device) - mean)/std
            nb = (build_mean_neighborhoods(data.bundle.edge_index,data.bundle.num_nodes,
                   direction=ck['model_config']['direction'],device=device)
                  if model_name in ('graphsage','graphsage_popularity') else None)
            with torch.inference_mode():
                embeddings=net.encode(x,nb)
            if not torch.isfinite(embeddings).all():
                raise FloatingPointError('Embedding GraphSAGE o baseline non finiti')
            prior = _ranking_target_popularity(data, net, device)
            del x,nb
        print(f'[DIAGNOSTICA] {model_name}: {len(sources):,} sorgenti selezionate')
        scored_pairs=0
        records=all_rows[model_name]
        for idx,source in enumerate(sources):
            source=int(source)
            src_pos=positive_by_source.get(source,set())
            for cat_idx,(cat,targets) in enumerate(_category_targets(source,mask,old,new)):
                n=len(targets)
                if n==0:
                    continue
                if cat=='new->old':
                    positives={int(t) for t in src_pos if not bool(mask[t])}
                else:
                    positives={int(t) for t in src_pos if bool(mask[t])}
                m=len(positives)
                if model_name=='graphsage':
                    positive_category_counts[cat] += m
                if m==0:
                    result=_ranking_summary_without_positives(n,ks)
                else:
                    if model_name in checkpoints:
                        with torch.inference_mode():
                            logits=_score_all_targets(net,embeddings,source,targets,device,batch_size,
                                                      prior=prior)
                        # Identical tie policy to the original ranking.
                        order=np.lexsort((targets,-logits))
                        scored_pairs+=n
                    elif model_name=='random':
                        rng=np.random.default_rng(np.random.SeedSequence([seed,source,cat_idx,101]))
                        order=np.argsort(rng.random(n),kind='stable')
                    else:
                        # Target in-degree is known ONLY on the historical graph.
                        # New targets have degree zero: random, label-independent tie break.
                        rng=np.random.default_rng(np.random.SeedSequence([seed,source,cat_idx,202]))
                        order=np.lexsort((rng.random(n),-indeg[targets]))
                    result=_category_ranking_summary(targets,order,positives,ks)
                records.append({'model':model_name,'category':cat,
                                'source_index':source,'source_id':data.bundle.node_ids[source],
                                'source_new':bool(mask[source]),**result})
            if (idx+1)%1000==0 or idx+1==len(sources):
                print(f'[{model_name}] {idx+1:,}/{len(sources):,} sorgenti; '
                      f'{scored_pairs:,} coppie scored dal modello (solo sorgenti con positivi)')
        output_folder.mkdir(parents=True,exist_ok=True)
        write_csv(output_folder/f'per_source_category_{model_name}.csv',records,row_fields)
        del net,embeddings
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if len(sources)==data.bundle.num_nodes:
        if positive_category_counts != data.positive_counts:
            raise AssertionError(f'Conteggi positivi categorie diversi da ground truth: '
                                 f'{positive_category_counts} vs {data.positive_counts}')
    rows=[]
    for model_name, records in all_rows.items():
        for cat in _DIAG_CATEGORIES:
            subset=[r for r in records if r['category']==cat]
            nonempty=[r for r in subset if r['positives']]
            result={
                'model':model_name,'category':cat,
                'sources_evaluated':len(subset),'positive_sources':len(nonempty),
                'candidate_pairs_eligible':sum(r['candidates'] for r in subset),
                'positives_observed':sum(r['positives'] for r in subset),
                'map_on_positive_sources':float(np.mean([r['ap_full'] for r in nonempty])) if nonempty else None,
                'expected_random_map':float(np.mean([r['expected_random_ap'] for r in nonempty])) if nonempty else None,
            }
            for k in ks:
                result[f'map_at_{k}']=float(np.mean([r[f'ap_at_{k}'] for r in nonempty])) if nonempty else None
                result[f'precision_at_{k}_all_sources']=float(np.mean([r[f'precision_at_{k}'] for r in subset])) if subset else None
                result[f'recall_at_{k}_positive_sources']=float(np.mean([r[f'recall_at_{k}'] for r in nonempty])) if nonempty else None
            rows.append(result)
    columns=list(rows[0])
    write_csv(output_folder/'category_metrics.csv',rows,columns)
    return rows


def _uniform_category_pairs(mask: np.ndarray, category: str,
                            samples: int, seed: int) -> np.ndarray:
    """Source/dest uniformi nella categoria; MAI label-based."""
    old=np.flatnonzero(~mask).astype(np.int64)
    new=np.flatnonzero(mask).astype(np.int64)
    if category=='old->new':
        src,dst=old,new
        width=len(dst)
        total=len(src)*width
    elif category=='new->old':
        src,dst=new,old
        width=len(dst)
        total=len(src)*width
    elif category=='new->new':
        src,dst=new,new
        width=len(new)-1
        total=len(new)*width
    else:
        raise ValueError(f'Categoria sconosciuta: {category}')
    if total < 1 or samples < 1:
        raise ValueError('Nessuna coppia ammissibile o --score-samples non positivo')
    rng=np.random.default_rng(seed)
    keys=rng.choice(total,size=min(total,samples),replace=False)
    a=(keys//width).astype(np.int64)
    b=(keys%width).astype(np.int64)
    if category=='new->new':
        b=b+(b>=a)
    return np.column_stack((src[a],dst[b]))


def _quantiles(scores: np.ndarray) -> dict:
    q=np.quantile(scores,[0,.01,.05,.25,.5,.75,.95,.99,1])
    return {'min_logit':float(q[0]),'p01_logit':float(q[1]),
            'p05_logit':float(q[2]),'p25_logit':float(q[3]),
            'median_logit':float(q[4]),'p75_logit':float(q[5]),
            'p95_logit':float(q[6]),'p99_logit':float(q[7]),
            'max_logit':float(q[8]),'mean_logit':float(np.mean(scores)),
            'std_logit':float(np.std(scores))}


def _score_distribution_audit(data, checkpoints: dict, *, device, samples: int,
                              batch_size: int, seed: int, output_folder) -> list[dict]:
    import torch
    from .aggregators import build_mean_neighborhoods
    from .utils import write_csv
    masks=data.new_mask
    sampled={cat:_uniform_category_pairs(masks,cat,samples,seed+987+i)
             for i,cat in enumerate(_DIAG_CATEGORIES)}
    stats=[]
    example_rows=[]
    for mt,path in checkpoints.items():
        net,ck,got,mu,std=_model_from_checkpoint(path,device)
        if got!=mt:
            raise ValueError(f'Checkpoint errato per {mt}')
        x=(data.bundle.x.to(device)-mu)/std
        nb=(build_mean_neighborhoods(data.bundle.edge_index,data.bundle.num_nodes,
            direction=ck['model_config']['direction'],device=device) if mt in ('graphsage','graphsage_popularity') else None)
        with torch.inference_mode():
            z=net.encode(x,nb)
        prior = _ranking_target_popularity(data, net, device)
        for cat,pairs in sampled.items():
            values=np.empty(len(pairs),dtype=np.float32)
            with torch.inference_mode():
                for i in range(0,len(pairs),batch_size):
                    j=min(i+batch_size,len(pairs))
                    values[i:j]=_score_ranking_logits(net,z,torch.as_tensor(
                        pairs[i:j],dtype=torch.long,device=device),prior).cpu().numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError('Score campionati non finiti')
            observed=np.fromiter(((int(a),int(b)) in data.positive_set for a,b in pairs),
                                 dtype=np.bool_,count=len(pairs))
            stats.append({'model':mt,'category':cat,'sampling':'uniform without replacement, '
                          'whole eligible category; seed independent of labels',
                          'count':len(pairs),'positives_in_sample':int(observed.sum()),
                          'sampled_positive_rate':float(np.mean(observed)),**_quantiles(values)})
            # Examples: four positives and four highest-scoring unobserved sample pairs.
            for label in (True,False):
                eligible=np.flatnonzero(observed==label)
                selected=eligible[np.argsort(-values[eligible],kind='stable')[:4]]
                for ix in selected:
                    a,b=map(int,pairs[ix])
                    example_rows.append({'model':mt,'category':cat,
                          'source_id':data.bundle.node_ids[a],
                          'target_id':data.bundle.node_ids[b],
                          'source_index':a,'target_index':b,
                          'logit':float(values[ix]),'observed_in_validation':bool(label),
                          'selection':'top logit WITHIN UNIFORM PAIR SAMPLE, not global top'})
            print(f'[SCORE] {mt} {cat}: {len(pairs):,} coppie uniformi; '
                  f'logit mediano={float(np.median(values)):.4f}; '
                  f'positivi campione={int(observed.sum())}')
        del net,z,x,nb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    from .utils import write_csv
    write_csv(output_folder/'score_distributions.csv',stats,list(stats[0]))
    write_csv(output_folder/'score_sample_examples.csv',example_rows,list(example_rows[0]))
    return stats


def _prior_global_top_audit(args, checkpoints: dict, data, folder, output_folder):
    """Reuse previous ranking outputs only when input and checkpoint hashes match."""
    import csv
    import json
    from .utils import sha256,write_csv
    prior=args.ranking_report
    if prior is None:
        return {'status':'not requested'}
    if not prior.is_file():
        raise FileNotFoundError(f'Ranking precedente non trovato: {prior}')
    meta=json.loads(prior.read_text(encoding='utf-8'))
    if meta.get('transition')!='2024__to__Jan-Jul_25' or meta.get('sources_selection')!='all':
        raise ValueError('Il ranking precedente deve essere COMPLETO e riferito alla validation')
    for key in ('inference-G.json','inference-id_map.json','inference-feats.npy',
                'positive_edges.edg','metadata.json'):
        if meta['input_sha256'].get(key)!=sha256(folder/key):
            raise ValueError(f'Hash dati non coerente con ranking precedente: {key}')
    for mt,path in checkpoints.items():
        if meta['models'][mt]['checkpoint_sha256'] != sha256(path):
            raise ValueError(f'Hash checkpoint non coerente con ranking precedente: {mt}')
    result=[]
    for mt in ('graphsage','features_only'):
        path=prior.parent/mt/'top_predictions.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Predizioni globali assenti: {path}')
        with path.open('r',encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        if len(rows)!=meta['models'][mt]['ranking_metrics']['global_top_links_returned']:
            raise ValueError('Numero righe top_predictions non coerente con il report')
        source_counts={}
        target_counts={}
        seen=set()
        for rank,r in enumerate(rows,1):
            src=int(r['source_index']);tgt=int(r['target_index'])
            if not (0 <= src < data.bundle.num_nodes and 0 <= tgt < data.bundle.num_nodes):
                raise ValueError(f'Top-{mt}: indici fuori dal grafo')
            pair=(src,tgt)
            if src==tgt or pair in seen or not (data.new_mask[src] or data.new_mask[tgt]):
                raise ValueError(f'Top-{mt}: arco non ammissibile o duplicato')
            if int(r['rank_global']) != rank:
                raise ValueError(f'Top-{mt}: rank_global non consecutivo')
            if r['category'] != _category_label(src,tgt,data.new_mask):
                raise ValueError(f'Top-{mt}: categoria errata al rank {rank}')
            obs=str(r['observed_in_validation']).strip().lower() in ('true','1')
            if obs != (pair in data.positive_set):
                raise ValueError(f'Top-{mt}: etichetta osservata errata al rank {rank}')
            seen.add(pair)
            source_counts[src]=source_counts.get(src,0)+1
            target_counts[tgt]=target_counts.get(tgt,0)+1
        size=len(rows)
        top10share=sum(sorted(source_counts.values(),reverse=True)[:10])/size
        hhi=sum((v/size)**2 for v in source_counts.values())
        for cat in _DIAG_CATEGORIES:
            subset=[r for r in rows if r['category']==cat]
            npos=sum(str(r['observed_in_validation']).lower() in ('true','1') for r in subset)
            result.append({'model':mt,'category':cat,'top_links_budget':size,
                           'selected':len(subset),'share_of_top':len(subset)/size,
                           'observed':npos,'precision_in_selected_category':npos/len(subset) if subset else None,
                           'unique_source_nodes':len(source_counts),
                           'unique_target_nodes':len(target_counts),
                           'share_links_from_top10_sources':top10share,
                           'source_concentration_hhi':hhi})
    write_csv(output_folder/'previous_global_top_mix.csv',result,list(result[0]))
    return {'status':'verified and analyzed','ranking_report':str(prior),
            'ranking_report_sha256':sha256(prior),
            'top_predictions_sha256':{mt:sha256(prior.parent/mt/'top_predictions.csv')
                                      for mt in ('graphsage','features_only')}}


def _diagnostic_plots(aggregates: list[dict], distributions: list[dict], output_folder) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    groups=['graphsage','features_only','graphsage_popularity','random','target_popularity']
    present={r['model'] for r in aggregates}
    groups=[g for g in groups if g in present]
    labels={'graphsage':'GraphSAGE','features_only':'DistilBERT + MLP',
            'graphsage_popularity':'GraphSAGE + indegree storico',
            'random':'Casuale','target_popularity':'Popolarita storica'}
    colors={'graphsage':'#407FAD','features_only':'#DC8B45',
            'graphsage_popularity':'#9262BC',
            'random':'#839198','target_popularity':'#69A083'}
    categories=list(_DIAG_CATEGORIES)
    fig,ax=plt.subplots(figsize=(11,5.6))
    x=np.arange(len(categories)); width=.76/len(groups)
    for i,group in enumerate(groups):
        y=[]
        for cat in categories:
            row=next(r for r in aggregates if r['model']==group and r['category']==cat)
            y.append(row['map_on_positive_sources'] or 0)
        ax.bar(x+(i-(len(groups)-1)/2)*width,y,width,label=labels[group],color=colors[group])
    ax.set_xticks(x,categories)
    ax.set_ylabel('MAP per sorgente con almeno un link positivo')
    ax.set_title('Validation: ranking separato per categoria di arco')
    ax.legend(ncol=2)
    ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    fig.savefig(output_folder/'category_map_comparison.png',dpi=180)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(11,5.5))
    x=np.arange(len(categories))
    scored=[g for g in ('graphsage','features_only','graphsage_popularity') if g in present]
    for i,mt in enumerate(scored):
        shift=(i-(len(scored)-1)/2)*.24
        for ix,cat in enumerate(categories):
            row=next(r for r in distributions if r['model']==mt and r['category']==cat)
            low=row['p25_logit'];mid=row['median_logit'];high=row['p75_logit']
            ax.plot([ix+shift]*2,[low,high],linewidth=9,alpha=.7,color=colors[mt],
                    solid_capstyle='round')
            ax.scatter([ix+shift],[mid],marker='o',color=colors[mt],edgecolor='white',s=62,zorder=3)
    ax.set_xticks(x,categories)
    ax.axhline(0,color='#b5b5b5',linewidth=.75)
    ax.set_ylabel('Logit grezzo: mediana e intervallo interquartile')
    ax.set_title('Punteggi per categoria (coppie uniformemente campionate)')
    ax.legend(handles=[Line2D([0],[0],color=colors[mt],linewidth=6,label=labels[mt])
                       for mt in scored])
    ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    fig.savefig(output_folder/'score_by_category.png',dpi=180)
    plt.close(fig)


def _validation_diagnostics(args) -> None:
    import hashlib
    import json
    import platform
    from pathlib import Path
    import torch
    from .models import PROJECT_ROOT
    from .minibatch import load_transition
    from .supervised_train import VALIDATION_TRANSITION,resolve_device
    from .utils import sha256,write_json
    if not args.ks or any(k<1 for k in args.ks) or len(set(args.ks))!=len(args.ks):
        raise ValueError('--ks non validi')
    if args.batch_size<1 or args.score_samples<1:
        raise ValueError('--batch-size e --score-samples devono essere positivi')
    if args.max_sources<0:
        raise ValueError('--max-sources deve essere >=0')
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError('Directory output non vuota: usare nuova --output-dir o --overwrite')
    folder=args.data_root/'transitions'/VALIDATION_TRANSITION
    print(f'[VALIDATION ONLY] Diagnostica di {folder}')
    data=load_transition(folder)
    sources=_candidate_sources(data.new_mask,args.max_sources,args.seed)
    all_pairs=int(2*int((~data.new_mask).sum())*int(data.new_mask.sum())+
                  int(data.new_mask.sum())*(int(data.new_mask.sum())-1))
    print(f'[INFO] {len(sources):,} sorgenti selezionate su {data.bundle.num_nodes:,}; '
          f'{all_pairs:,} coppie eleggibili nel grafo intero')
    if len(sources)<data.bundle.num_nodes:
        print('[NOTA] Coorte stratificata old/new, NON campione proporzionale; '
              'MAP categoria e ranking esatti SOLO per le sorgenti scelte')
    device=resolve_device(args.device)
    checkpoints=_optional_checkpoint_map(args)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    prior=_prior_global_top_audit(args,
          {k:checkpoints[k] for k in ('graphsage','features_only')},
          data,folder,args.output_dir)
    category_rows=_diagnostic_per_source(data,sources,ks=args.ks,seed=args.seed,
                         checkpoints=checkpoints,device=device,batch_size=args.batch_size,
                         output_folder=args.output_dir)
    score_rows=_score_distribution_audit(data,checkpoints,device=device,
                          samples=args.score_samples,batch_size=args.batch_size,
                          seed=args.seed,output_folder=args.output_dir)
    if not args.no_plots:
        _diagnostic_plots(category_rows,score_rows,args.output_dir)
    sources_hash=hashlib.sha256(sources.tobytes()).hexdigest()
    write_json(args.output_dir/'diagnostic_manifest.json',{
        'schema_version':1,
        'phase':'validation only; final test never opened',
        'transition':VALIDATION_TRANSITION,
        'environment':{'python':platform.python_version(),'torch':torch.__version__,
                       'numpy':np.__version__},
        'seed':args.seed,'max_sources':args.max_sources,
        'selected_sources':len(sources),'all_sources':data.bundle.num_nodes,
        'source_selection':'all' if len(sources)==data.bundle.num_nodes else
            'old/new 50:50 label-independent; NOT population-proportional',
        'selected_sources_sha256':sources_hash,
        'candidate_pairs_whole_validation':all_pairs,
        'category_eligible_pairs_whole_validation':{
            'old->new':int((~data.new_mask).sum())*int(data.new_mask.sum()),
            'new->old':int((~data.new_mask).sum())*int(data.new_mask.sum()),
            'new->new':int(data.new_mask.sum())*(int(data.new_mask.sum())-1)},
        'category_positive_counts_whole_validation':data.positive_counts,
        'ks':list(args.ks),'batch_size':args.batch_size,
        'score_samples_per_category':args.score_samples,
        'score_sampling':'uniform without replacement, independently of labels',
        'model_checkpoints_sha256':{mt:sha256(path) for mt,path in checkpoints.items()},
        'input_sha256':{filename:sha256(folder/filename) for filename in
            ('inference-G.json','inference-id_map.json','inference-feats.npy','positive_edges.edg','metadata.json')},
        'code_sha256':{f:sha256(Path(__file__).parent/f) for f in
                        ('metrics.py','utils.py','models.py','aggregators.py','prediction.py','minibatch.py')},
        'previous_ranking_global_top_audit':prior,
        'category_summary':category_rows,
        'warnings':[
            'MAP per categoria condizionata alla sorgente con almeno un positivo IN QUELLA categoria',
            'P@K macro comprende anche le sorgenti senza positivi nella categoria; recall solo positive',
            'Non confrontare MAP per categorie con MAP full destinations: cambiano candidati e macro-denominatore',
            'Baseline popolarita: indegree dei target sul grafo STORICO, zero per i nuovi target',
            'Tie popolarita spezzati CASUALMENTE con seed e senza label; non usando ID come segnale',
            'Score distribuzioni: logit NON calibrati e campione uniforme per categoria',
            'F1/AUC/AP sui negativi bilanciati non equivalgono alle metriche candidate-complete',
            'La previsione usa post snapshot di arrivo senza conoscere archi futuri',
            'Archi senza timestamp: prima osservazione, non data certa di creazione',
            'Nessun test finale letto',
        ]})
    print(f'[SALVATO] {args.output_dir}/category_metrics.csv, score_distributions.csv, '
          'diagnostic_manifest.json')
    print('[COMPLETATO] Diagnostica VALIDATION; test finale NON LETTO, nessun training')


def _diagnostic_self_test() -> None:
    mask=np.array([False,False,True,True])
    old=np.array([0,1],dtype=np.int64)
    new=np.array([2,3],dtype=np.int64)
    assert [c for c,_ in _category_targets(0,mask,old,new)]==['old->new']
    assert [c for c,_ in _category_targets(2,mask,old,new)]==['new->old','new->new']
    assert np.array_equal(_category_targets(2,mask,old,new)[1][1],[3])
    assert np.array_equal(_uniform_category_pairs(mask,'new->new',10,42),[[2,3],[3,2]])
    assert len(_uniform_category_pairs(mask,'new->old',100,42))==4
    assert _expected_random_ap(1,1)==1.0
    assert _expected_random_ap(5,0) is None
    assert _expected_random_ap(5,5)==1.0
    targets=np.array([0,1,3],dtype=np.int64)
    summary=_category_ranking_summary(targets,np.array([2,0,1]),{3,1},(1,2,3))
    assert np.isclose(summary['ap_full'],(1+2/3)/2)
    assert summary['hits_at_1']==1 and summary['hits_at_2']==1
    assert summary['hits_at_3']==2 and np.isclose(summary['ap_at_3'],(1+2/3)/2)
    assert _ranking_summary_without_positives(3,(1,))['ap_full'] is None
    print('[OK] Diagnostica: categorie, baseline casuale, aspettativa AP, ranking, no self-loop')


def _ranking_self_test() -> None:
    mask = np.array([False,False,True,True])
    assert np.array_equal(_eligible_targets(0,mask,np.array([2,3]),np.arange(4)),[2,3])
    assert np.array_equal(_eligible_targets(2,mask,np.array([2,3]),np.arange(4)),[0,1,3])
    r, order = _rank_source(np.array([2,3,4]),np.array([.9,.7,.8]),{2,4},(1,2,3))
    assert np.isclose(r['ap_full'],1) and r['hits_at_2']==2 and r['ap_at_2']==1
    r, order = _rank_source(np.array([2,3,4]),np.array([.1,.9,.8]),{2},(1,2,3))
    assert np.isclose(r['ap_full'],1/3) and np.isclose(r['ap_at_2'],0)
    assert len(_candidate_sources(mask,3,8))==3
    assert np.array_equal(_candidate_sources(mask,0,8),np.arange(4))
    print('[OK] Ranking: candidati diretti, AP esatta, AP@K, P@K, cohort deterministica')



# --- Fixed-quota, label-blind link selection for validation network generation. ---
# Scores are evaluated on every admissible pair using the *existing* model.
# This changes only WHICH edges are selected for the generated network;
# source-wise AP/MAP of the model do NOT change.

_BUDGET_CATEGORIES = ('old->new', 'new->old', 'new->new')


def _candidate_category_counts(mask: np.ndarray) -> dict[str, int]:
    nnew = int(np.count_nonzero(mask))
    nold = len(mask) - nnew
    return {'old->new': nold * nnew,
            'new->old': nnew * nold,
            'new->new': nnew * (nnew - 1)}


def _proportional_category_budgets(candidate_counts: dict[str, int], budget: int) -> dict[str, int]:
    """Largest-remainder apportionment, ties by fixed public category order.

    Depends ONLY on admissible graph sizes, not on positive edge labels.
    """
    if type(budget) is not int or budget < 1:
        raise ValueError('Budget archi non valido')
    counts = [int(candidate_counts[c]) for c in _BUDGET_CATEGORIES]
    if any(v < 0 for v in counts) or sum(counts) < budget:
        raise ValueError('Budget superiore ai candidati ammissibili')
    total = sum(counts)
    floors = [(budget * v) // total for v in counts]
    # Compare exact integer remainders: never rely on floating point rounding.
    remain = budget - sum(floors)
    remainders = [(budget * v) % total for v in counts]
    for i in sorted(range(len(counts)), key=lambda idx: (-remainders[idx], idx))[:remain]:
        floors[i] += 1
    assert sum(floors) == budget and all(floors[i] <= counts[i] for i in range(len(counts)))
    return dict(zip(_BUDGET_CATEGORIES, floors))


def _offer_category_heap(heap: list[tuple[float, int, int]], capacity: int,
                         scores: np.ndarray, source: int, targets: np.ndarray) -> None:
    """Stream exact top-K, deterministic ties: smaller source/target wins."""
    import heapq
    if capacity == 0 or len(scores) == 0:
        return
    if len(scores) != len(targets) or not np.isfinite(scores).all():
        raise ValueError('Score di categoria non finiti o non allineati')
    if len(heap) == capacity:
        # Scores equal to the current minimum cannot beat its earlier source;
        # the caller scans sources and targets in ascending index order.
        indices = np.flatnonzero(scores > heap[0][0])
    else:
        indices = np.arange(len(scores))
    if len(indices) == 0:
        return
    # Do not iterate over 20K targets when the heap only needs a small number.
    # Full lexsort here ensures exact, deterministic selection even for ties.
    indices = indices[np.lexsort((targets[indices], -scores[indices]))]
    for idx in indices:
        item = (float(scores[idx]), -int(source), -int(targets[idx]))
        if len(heap) < capacity:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
        else:
            # Sorted by descending scores and ascending target. Every later
            # candidate in this source is no better than the heap minimum.
            break


def _read_verified_ranking_reference(args, folder, data, counts: dict[str, int]) -> tuple[dict, dict]:
    """Verify historical full-rank outputs, before reusing them as the baseline."""
    import csv
    import hashlib
    import json
    from .utils import sha256
    path = args.ranking_report
    if path is None or not path.is_file():
        raise ValueError('--category-budget-validation richiede --ranking-report esistente')
    if args.popularity_checkpoint is None or not args.popularity_checkpoint.is_file():
        raise ValueError('--category-budget-validation richiede --popularity-checkpoint esistente')
    report = json.loads(path.read_text(encoding='utf-8'))
    n = data.bundle.num_nodes
    sources_digest = hashlib.sha256(np.arange(n,dtype=np.int64).tobytes()).hexdigest()
    if (report.get('transition') != '2024__to__Jan-Jul_25'
            or report.get('selected_sources') != n
            or report.get('sources_selection') != 'all'
            or report.get('selected_source_indices_sha256') != sources_digest
            or report.get('all_candidate_pairs') != sum(counts.values())
            or report.get('top_links_budget') != args.top_links
            or report.get('seed') != args.seed
            or report.get('actual_ground_truth_positive_count') != len(data.positive_set)):
        raise ValueError('Ranking precedente con split/coorte/budget/seed non compatibili')
    for name in ('inference-G.json','inference-id_map.json','inference-feats.npy',
                 'positive_edges.edg','metadata.json'):
        if report['input_sha256'].get(name) != sha256(folder/name):
            raise ValueError(f'Input differente rispetto al ranking precedente: {name}')
    models = report.get('models', {})
    if models.get('graphsage_popularity',{}).get('checkpoint_sha256') != sha256(args.popularity_checkpoint):
        raise ValueError('Il checkpoint popolarita non coincide con quello del ranking precedente')
    if report.get('network_properties') is not True and args.network_properties:
        raise ValueError('Per confrontare topologia occorre un ranking-report con network_properties=true')
    old_top = {}
    for mt in ('graphsage','features_only','graphsage_popularity'):
        if mt not in models:
            raise ValueError(f'Manca il modello {mt} nel ranking-report')
        summary = models[mt]['ranking_metrics']
        if (summary['candidate_pairs_scored'] != sum(counts.values())
                or summary['global_top_links_returned'] != args.top_links):
            raise ValueError(f'Il ranking precedente di {mt} non e completo')
        top_file = path.parent/mt/'top_predictions.csv'
        if not top_file.is_file():
            raise FileNotFoundError(f'Manca il file delle predizioni precedenti: {top_file}')
        rows = []
        seen = set()
        by_category = {c:0 for c in _BUDGET_CATEGORIES}
        observed_by_category = {c:0 for c in _BUDGET_CATEGORIES}
        previous_key = None
        with top_file.open(encoding='utf-8-sig', newline='') as f:
            for i, row in enumerate(csv.DictReader(f),1):
                src,tgt = int(row['source_index']),int(row['target_index'])
                if not 0 <= src < n or not 0 <= tgt < n or src == tgt:
                    raise ValueError(f'ID nodo non valido nel ranking {mt}')
                cat = _category_label(src,tgt,data.new_mask)
                if cat not in counts or row['category'] != cat:
                    raise ValueError(f'Categoria incoerente nel ranking {mt}')
                if (src,tgt) in seen or int(row['rank_global']) != i:
                    raise ValueError(f'Duplicati/rank non ordinati nel ranking {mt}')
                seen.add((src,tgt))
                logit = float(row['logit'])
                key = (logit,-src,-tgt)
                if not np.isfinite(logit) or (previous_key is not None and key > previous_key):
                    raise ValueError(f'Score non ordinati nel ranking {mt}')
                previous_key = key
                observed = str(row['observed_in_validation']).lower() == 'true'
                if observed != ((src,tgt) in data.positive_set):
                    raise ValueError(f'Ground truth non corrispondente al ranking {mt}')
                by_category[cat] += 1
                observed_by_category[cat] += int(observed)
                rows.append((src,tgt))
        if len(rows) != args.top_links:
            raise ValueError(f'Ranking precedente incompleto: {mt}')
        if (sum(observed_by_category.values()) != summary['global_top_links_true_positives']
                or any(by_category[c] != summary[f'global_top_links_{c}_selected']
                       or observed_by_category[c] != summary[f'global_top_links_{c}_observed']
                       for c in _BUDGET_CATEGORIES)):
            raise ValueError(f'Riepilogo del ranking {mt} incoerente con gli archi')
        old_top[mt] = {'pairs':rows,'top_file':top_file,'top_file_sha256':sha256(top_file),
                       'per_category':by_category,'correct_per_category':observed_by_category}
    return report,old_top


def _category_budget_validation(args) -> None:
    """Exact label-blind fixed-quota top-L for the already validated checkpoint.

    Re-scores GraphSAGE+popularity once. Historic global rank is re-used from
    a hash-verified FULL validation report; no model is trained or updated.
    """
    from pathlib import Path
    import hashlib
    import platform
    import heapq
    import torch
    from .minibatch import load_transition
    from .supervised_train import VALIDATION_TRANSITION, resolve_device
    from .aggregators import build_mean_neighborhoods
    from .utils import (sha256,write_json,write_csv,prediction_figure,
                        top_scores_figure,directed_network_properties)

    if args.max_sources != 0:
        raise ValueError('La selezione per budget di categoria richiede --max-sources 0')
    if args.top_links < 1 or args.batch_size < 1 or args.path_sources < 1:
        raise ValueError('--top-links, --batch-size e --path-sources devono essere positivi')
    if args.reference_ranking_report is not None:
        raise ValueError('Usare --ranking-report, non --reference-ranking-report, in questa modalita')
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError('Directory output non vuota: specificare nuova --output-dir o --overwrite')
    device = resolve_device(args.device)
    folder = args.data_root/'transitions'/VALIDATION_TRANSITION
    print(f'[VALIDATION ONLY] Quota per categorie; transizione: {folder}')
    data = load_transition(folder)
    mask = data.new_mask
    counts = _candidate_category_counts(mask)
    quotas = _proportional_category_budgets(counts,args.top_links)
    print(f'[BUDGET] {quotas} (dalle sole numerosita dei candidati, senza label)')
    report,old_top = _read_verified_ranking_reference(args,folder,data,counts)
    print('[RIUSO] Ranking globale completo precedente verificato: 3 modelli, top-K e input coerenti')
    if args.network_properties:
        for row in report.get('network_property_rows',[]):
            if (row['seed'] != args.seed
                    or row['shortest_path_sampled_sources'] != min(args.path_sources,row['largest_weak_component_nodes'])):
                raise ValueError('Stime topologiche precedenti usano seed/numero BFS differenti')
        expected = {'history','actual_validation','predicted_graphsage',
                    'predicted_features_only','predicted_graphsage_popularity'}
        if {r['graph'] for r in report['network_property_rows']} != expected:
            raise ValueError('Righe topologiche preesistenti mancanti o non confrontabili')
    net,ck,mt,mu,std = _model_from_checkpoint(args.popularity_checkpoint,device)
    if mt != 'graphsage_popularity':
        raise ValueError('Il checkpoint scelto non e GraphSAGE + Popolarita')
    features = (data.bundle.x.to(device) - mu)/std
    neighbors = build_mean_neighborhoods(data.bundle.edge_index, data.bundle.num_nodes,
                   direction=ck['model_config']['direction'],device=device)
    prior = _ranking_target_popularity(data,net,device)
    old_targets = np.flatnonzero(~mask).astype(np.int64)
    new_targets = np.flatnonzero(mask).astype(np.int64)
    heaps = {cat:[] for cat in _BUDGET_CATEGORIES}
    candidate_count = 0
    with torch.inference_mode():
        embeddings = net.encode(features,neighbors)
        for src in range(data.bundle.num_nodes):
            # No future labels are inspected at any point in this loop.
            categories = ([('old->new',new_targets)] if not mask[src]
                          else [('new->old',old_targets),
                                ('new->new',new_targets[new_targets != src])])
            for cat,targets in categories:
                cap = quotas[cat]
                for i in range(0,len(targets),args.batch_size):
                    subset = targets[i:i+args.batch_size]
                    pairs = torch.empty((len(subset),2),dtype=torch.long,device=device)
                    pairs[:,0] = src
                    pairs[:,1] = torch.as_tensor(subset,dtype=torch.long,device=device)
                    scores = _score_ranking_logits(net,embeddings,pairs,prior).cpu().numpy()
                    candidate_count += len(subset)
                    _offer_category_heap(heaps[cat],cap,scores,src,subset)
            if (src+1) % 1000 == 0 or src+1 == data.bundle.num_nodes:
                print(f'[QUOTA] sorgenti {src+1:,}/{data.bundle.num_nodes:,}, coppie {candidate_count:,}')
    if candidate_count != sum(counts.values()):
        raise AssertionError('Spazio candidato valutato incompleto')
    for cat in _BUDGET_CATEGORIES:
        if len(heaps[cat]) != quotas[cat]:
            raise AssertionError(f'Quota {cat} non raggiunta')
    chosen = []
    for cat in _BUDGET_CATEGORIES:
        for i,(score,minus_src,minus_tgt) in enumerate(sorted(heaps[cat],reverse=True),1):
            chosen.append((score,minus_src,minus_tgt,cat,i))
    chosen.sort(key=lambda t:(t[0],t[1],t[2]),reverse=True)
    selected_rows = []
    for i,(logit,ms,mtgt,cat,rank_within) in enumerate(chosen,1):
        src,tgt=-ms,-mtgt
        selected_rows.append({
            'rank_global':i,'rank_within_category':rank_within,
            'source_index':src,'target_index':tgt,
            'source_id':data.bundle.node_ids[src], 'target_id':data.bundle.node_ids[tgt],
            'source_new':bool(mask[src]),'target_new':bool(mask[tgt]),
            'category':cat,'logit':logit,
            'score':float(1.0/(1.0+np.exp(-np.clip(logit,-80,80)))),
            'observed_in_validation':(src,tgt) in data.positive_set,
        })
    if len(selected_rows)!=args.top_links or len({(r['source_index'],r['target_index']) for r in selected_rows})!=args.top_links:
        raise AssertionError('Duplicati o archi mancanti nella selezione per categorie')
    total_hits = sum(r['observed_in_validation'] for r in selected_rows)
    positives = len(data.positive_set)
    strategy_rows = []
    for key in ('graphsage','features_only','graphsage_popularity'):
        metric = report['models'][key]['ranking_metrics']
        strategy_rows.append({'strategy':f'global_{key}', 'model_type':key,
            'selected_edges':args.top_links,
            'hits':metric['global_top_links_true_positives'],
            'precision':metric['global_precision_at_top_links'],
            'recall':metric['global_recall_at_top_links_cohort'],
            'map_full_destinations':metric['map_full_destinations'],
            **{f'selected_{c}':old_top[key]['per_category'][c] for c in _BUDGET_CATEGORIES},
            **{f'hits_{c}':old_top[key]['correct_per_category'][c] for c in _BUDGET_CATEGORIES}})
    pmetric=report['models']['graphsage_popularity']['ranking_metrics']
    quota_row={'strategy':'candidate_proportional_graphsage_popularity',
        'model_type':'graphsage_popularity','selected_edges':args.top_links,
        'hits':total_hits,'precision':total_hits/args.top_links,
        'recall':total_hits/positives,
        'map_full_destinations':pmetric['map_full_destinations'],
        **{f'selected_{c}':quotas[c] for c in _BUDGET_CATEGORIES},
        **{f'hits_{c}':sum(bool(r['observed_in_validation']) for r in selected_rows if r['category']==c)
           for c in _BUDGET_CATEGORIES}}
    strategy_rows.append(quota_row)
    by_cat = []
    for c in _BUDGET_CATEGORIES:
        actual = sum(1 for (src,tgt) in data.positive_set if _category_label(src,tgt,mask)==c)
        by_cat.append({'category':c, 'eligible_candidates':counts[c],
                       'precommitted_quota':quotas[c],
                       'true_positives_validation_evaluation_only':actual,
                       'global_selected':old_top['graphsage_popularity']['per_category'][c],
                       'global_hits':old_top['graphsage_popularity']['correct_per_category'][c],
                       'quota_selected':quotas[c], 'quota_hits':quota_row[f'hits_{c}'],
                       'quota_precision':(quota_row[f'hits_{c}']/quotas[c] if quotas[c] else None),
                       'quota_recall':(quota_row[f'hits_{c}']/actual if actual else None)})
    output = args.output_dir
    selected_dir = output/'candidate_proportional_graphsage_popularity'
    selected_dir.mkdir(parents=True,exist_ok=True)
    top_columns = ['rank_global','rank_within_category','source_index','target_index','source_id','target_id',
                   'source_new','target_new','category','logit','score','observed_in_validation']
    write_csv(selected_dir/'top_predictions.csv',selected_rows,top_columns)
    write_csv(output/'strategy_comparison.csv',strategy_rows,list(strategy_rows[0]))
    write_csv(output/'category_comparison.csv',by_cat,list(by_cat[0]))
    if not args.no_plots:
        # A mixed preview across all three categories, not just 16 highest
        # score (which could all belong to a single category).
        mixed=[]
        for cat in _BUDGET_CATEGORIES:
            mixed.extend([r for r in selected_rows if r['category']==cat][:6])
        prediction_figure(mixed,selected_dir/'prediction_network_preview.png',
                          title='Quota proporzionale — tre categorie, validation',seed=args.seed,limit=18)
        top_scores_figure(mixed,selected_dir/'top_scores_preview.png',
                          title='Esempi da ciascuna categoria, validation',limit=18)
    props=[]
    if args.network_properties:
        props = [dict(row) for row in report['network_property_rows']]
        new_edges = data.historical_edges | {(r['source_index'],r['target_index']) for r in selected_rows}
        print(f'[TOPOLOGIA] category_budget: {len(new_edges):,} archi; Louvain/clustering/BFS')
        row = directed_network_properties(data.bundle.num_nodes,new_edges,
                                          path_sources=args.path_sources,seed=args.seed)
        props.append({'graph':'predicted_graphsage_popularity_category_budget',**row})
        write_csv(output/'network_properties.csv',props,list(props[0]))
        write_json(output/'network_properties.json',{
            'reference':'metriche globali verificate e riusate dal ranking precedente',
            'note':'32 BFS sulla LCC non orientata; grafo reale piu denso delle reti predette',
            'rows':props})
    write_json(output/'experiment.json',{
        'schema_version':1,'phase':'validation only; test NEVER opened',
        'method':'candidate-proportional fixed category quotas; model logits unchanged',
        'selection_uses_future_labels':False,
        'selection_uses_only':'eligible pair counts from the inference new-node mask and model logits',
        'evaluation_uses_validation_labels_after_selection':True,
        'transition':VALIDATION_TRANSITION,
        'budget':args.top_links,'budget_by_category':quotas,'eligible_by_category':counts,
        'source_count':data.bundle.num_nodes,'candidate_pairs_scored':candidate_count,
        'seed':args.seed,'batch_size':args.batch_size,
        'checkpoint':str(args.popularity_checkpoint),'checkpoint_sha256':sha256(args.popularity_checkpoint),
        'ranking_reference':str(args.ranking_report),'ranking_reference_sha256':sha256(args.ranking_report),
        'reference_top_predictions_sha256':{k:v['top_file_sha256'] for k,v in old_top.items()},
        'input_sha256':{f:sha256(folder/f) for f in (
            'inference-G.json','inference-id_map.json','inference-feats.npy','positive_edges.edg','metadata.json')},
        'code_sha256':{name:sha256(Path(__file__).parent/name) for name in (
            'metrics.py','utils.py','models.py','aggregators.py','prediction.py','minibatch.py')},
        'environment':{'python':platform.python_version(),'torch':torch.__version__,
                       'numpy':np.__version__},
        'strategy_comparison':strategy_rows,
        'category_comparison':by_cat,
        'topology_rows':props,
        'limitations':[
            'Quota per categoria non e calibrazione degli score e non migliora la MAP per sorgente',
            'Quota proporzionale ai candidati: criterio strutturale, non necessariamente ottimale',
            'Le label di validation sono usate SOLO per valutare la selezione, mai per stabilire le quote',
            'I modelli mantengono le stesse limitazioni cold-start e i medesimi checkpoint',
            'Confronto topologico con grafo reale influenzato da budget di archi differente',
            'I link non osservati entro lo snapshot non sono necessariamente falsi per sempre',
            'Test finale riservato: nessun accesso in questo esperimento',
        ],
    })
    print('[RISULTATO] global_popularity hits=',pmetric['global_top_links_true_positives'],
          '; category_budget hits=',total_hits,
          '; budget=',quotas)
    print(f'[SALVATO] {output}/strategy_comparison.csv, category_comparison.csv, experiment.json')
    print('[COMPLETATO] Confronto politiche VALIDATION; test finale NON LETTO, nessun training')


def _category_budget_self_test() -> None:
    m=np.array([False,False,True,True])
    assert _candidate_category_counts(m)=={'old->new':4,'new->old':4,'new->new':2}
    assert _proportional_category_budgets(_candidate_category_counts(m),5)=={
        'old->new':2,'new->old':2,'new->new':1}
    assert _proportional_category_budgets(_candidate_category_counts(m),10)=={
        'old->new':4,'new->old':4,'new->new':2}
    try:
        _proportional_category_budgets(_candidate_category_counts(m),11)
    except ValueError:
        pass
    else:
        raise AssertionError('Deve bloccare budget superiore allo spazio candidato')
    # Ties must favour the earlier source and then earlier destination.
    heap=[]
    _offer_category_heap(heap,2,np.array([1.,1.,0.9]),0,np.array([2,3,4]))
    _offer_category_heap(heap,2,np.array([1.1,1.]),1,np.array([2,3]))
    assert sorted(heap,reverse=True)==[(1.1,-1,-2),(1.,0,-2)]
    # Oracle on a fixed list of scored pairs, including exact ties.
    from itertools import product
    rng=np.random.default_rng(42)
    for cap in (1,2,3,5,8):
        sample={(s,t):float(rng.choice([-.5,0.,.5,1.])) for s,t in product(range(4),range(3))}
        heap=[]
        for s in range(4):
            _offer_category_heap(heap,cap,np.array([sample[(s,t)] for t in range(3)]),s,np.arange(3))
        exact=sorted(((v,-s,-t) for (s,t),v in sample.items()),reverse=True)[:cap]
        assert sorted(heap,reverse=True)==exact
    print('[OK] Budget categorie: quote label-blind, heap top-K esatto, tie e vincoli')




# --- STEP 12: final held-out temporal test, Stage 4 checkpoints only. ---
# PRE-FLIGHT NEVER READS THE TEST DATA. The actual held-out labels are read
# only in the explicitly confirmed --test-final mode. Never tune afterwards.

def _verify_refit_selection(path, ck, data_root):
    """Verify the selected budget against the sibling stage-3 validation run.

    No final-test data is opened. Both manifests are generated by rolling training.
    """
    import json
    from .supervised_train import TRAIN_TRANSITIONS, VALIDATION_TRANSITION
    from .utils import sha256

    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))

    final_dir = path.parent
    # The canonical name is defined by the rolling protocol, not a CLI argument.
    from .supervised_train import ROLLING_STAGES
    validation_dir = final_dir.parent / ROLLING_STAGES[2].name
    final = read(final_dir / 'run_manifest.json')
    validation = read(validation_dir / 'run_manifest.json')
    for folder, manifest, stage, training, val in (
        (validation_dir, validation, 3, list(TRAIN_TRANSITIONS), VALIDATION_TRANSITION),
        (final_dir, final, 4, [*TRAIN_TRANSITIONS, VALIDATION_TRANSITION], None),
    ):
        if (manifest.get('stage') != stage or manifest.get('training_transitions') != training
                or manifest.get('validation_transition') != val
                or manifest.get('protocol') != 'expanding_window_reinitialized_from_scratch'
                or manifest.get('test_labels_read') is not False):
            raise ValueError('Invalid rolling run manifest')
        report_path = folder / 'metrics.json'
        if manifest.get('output_sha256', {}).get('metrics.json') != sha256(report_path):
            raise ValueError('Rolling report fingerprint mismatch')
        inputs = manifest.get('input_sha256', {})
        if set(inputs) != set(training + ([val] if val else [])):
            raise ValueError('Unexpected rolling input transitions')
        for transition, hashes in inputs.items():
            required = {'inference-G.json', 'inference-id_map.json', 'inference-feats.npy',
                        'positive_edges.edg', 'metadata.json'}
            if set(hashes) != required or any(
                sha256(data_root / 'transitions' / transition / name) != digest
                for name, digest in hashes.items()
            ):
                raise ValueError('Rolling training inputs changed')
    if final.get('output_sha256', {}).get(path.name) != sha256(path):
        raise ValueError('Final checkpoint fingerprint mismatch')
    selected_path = validation_dir / 'metrics.json'
    if final.get('stage3_selection_reference_sha256') != sha256(selected_path):
        raise ValueError('Refit selection does not match stage-3 validation')
    selected, report = read(selected_path), read(final_dir / 'metrics.json')
    epochs = selected.get('best_epoch')
    if (type(epochs) is not int or epochs < 1 or ck.get('best_epoch') != epochs
            or report.get('best_epoch') != epochs
            or report.get('final_refit_epochs_selected_from_stage3') != epochs
            or [row.get('epoch') for row in report.get('history', [])] != list(range(1, epochs + 1))):
        raise ValueError('Refit budget differs from validation selection or history')
    hp = final['hyperparameters']
    reference_hp = validation['hyperparameters']
    comparable = set(hp) - {'epochs_max', 'patience'}
    if (selected.get('hyperparameters') != reference_hp or report.get('hyperparameters') != hp
            or any(hp[key] != reference_hp.get(key) for key in comparable)
            or selected.get('model_type') != ck['model_type'] or report.get('model_type') != ck['model_type']
            or hp.get('model_type') != ck['model_type'] or hp.get('seed') != ck.get('seed')
            or any(hp.get(key) != ck['model_config'].get(key) for key in
                   ('hidden_dim', 'embedding_dim', 'decoder_hidden_dim', 'direction', 'dropout'))
            or selected.get('test') is not None or report.get('test') is not None):
        raise ValueError('Refit configuration differs from validation or checkpoint')
    return epochs


def _final_test_checkpoints(args, device):
    from .utils import sha256
    if args.popularity_checkpoint is None:
        raise ValueError('TEST: specificare --popularity-checkpoint dello stage_04_final_refit')
    checks = {'graphsage':args.graphsage_checkpoint,
              'graphsage_popularity':args.popularity_checkpoint}
    result = {}
    for mt, path in checks.items():
        if not path.is_file():
            raise FileNotFoundError(f'TEST: checkpoint finale assente: {path}')
        net,ck,actual,mu,std = _model_from_checkpoint(path,device,phase='final_test')
        if actual != mt:
            raise ValueError(f'TEST: atteso {mt}, trovato {actual}')
        _verify_refit_selection(path, ck, args.data_root)
        if (not bool(__import__('torch').isfinite(mu).all().item())
                or not bool(__import__('torch').isfinite(std).all().item())):
            raise ValueError('TEST: scaler non finito')
        result[mt] = {'checkpoint':str(path),'sha256':sha256(path),
                      'epochs_fixed':ck['best_epoch'],
                      'normalizer_train_rows':int(ck['normalizer_train_rows']),
                      'params':sum(p.numel() for p in net.parameters())}
        del net
    return checks, result




def _test_final_sampled_diagnostics(data, checkpoints, *, device, seed, batch_size):
    """Fixed 1:1 diagnostic sample. Never use to tune model/threshold."""
    import torch
    from .minibatch import sample_directed_negatives
    from .aggregators import build_mean_neighborhoods
    sample = sample_directed_negatives(
        data, negatives_per_positive=1, seed=seed, max_positives=10000)
    rows = []
    for mt,checkpoint in checkpoints.items():
        net,ck,actual,mu,std=_model_from_checkpoint(checkpoint,device,phase='final_test')
        if actual!=mt:
            raise AssertionError('TEST: modello del campione non corrisponde')
        features=(data.bundle.x.to(device)-mu)/std
        nb=build_mean_neighborhoods(data.bundle.edge_index,data.bundle.num_nodes,
                                    direction=ck['model_config']['direction'],device=device)
        prior=_ranking_target_popularity(data,net,device)
        values=np.empty(len(sample.labels),dtype=np.float32)
        with torch.inference_mode():
            z=net.encode(features,nb)
            for i in range(0,len(values),batch_size):
                j=min(i+batch_size,len(values))
                pairs=sample.pairs[i:j].to(device)
                values[i:j]=_score_ranking_logits(net,z,pairs,prior).cpu().numpy()
        report=binary_evaluation(sample.labels.numpy(),values,threshold=0.0,
            source_indices=sample.pairs[:,0].numpy()).as_dict()
        rows.append({'model':mt,'sampling':'fixed validation-style balanced 1:1, '
                     f'seed {seed}, up to 10000 positive labels; NOT real world prevalence',
                     'threshold_definition':'logit >= 0 (sigmoid >= 0.5), fixed a priori; NOT calibrated',
                     **report})
        print(f"[TEST SAMPLED DIAGNOSTIC {mt}] AUC={report['roc_auc_sampled']:.4f}, "
              f"AP={report['average_precision_sampled']:.4f}, "
              f"F1@0.5={report['f1_sampled']:.4f}")
        del net,z,features,nb,prior
    return rows


def _test_final(args, *, preflight: bool) -> None:
    import hashlib
    import platform
    from pathlib import Path
    import torch
    from .supervised_train import TEST_TRANSITION, resolve_device
    from .utils import sha256, write_csv, write_json, directed_network_properties
    from .minibatch import load_transition

    if args.diagnose_validation or args.rank_validation or args.category_budget_validation:
        raise ValueError('TEST: non combinare con modalita di validation')
    if args.reference_ranking_report is not None or args.ranking_report is not None:
        raise ValueError('TEST: non riusare i risultati della validation')
    if args.overwrite:
        raise ValueError('TEST: --overwrite proibito per proteggere la valutazione unica')
    if not 0 <= args.seed < 2**32 or not args.ks or min(args.ks) < 1 or args.batch_size < 1:
        raise ValueError('TEST: invalid seed, K or scoring batch size')
    # Preserve full-source evaluation, with a configurable budget fixed before scoring.
    if (args.max_sources != 0 or args.top_links < 1
            or not args.network_properties or args.path_sources < 1):
        raise ValueError('TEST: requires all sources, network properties and positive budgets')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('TEST: output non vuoto, impossibile sovrascrivere risultati')
    if args.device == 'auto':
        raise ValueError('TEST: specificare esplicitamente --device cuda o cpu')
    device = resolve_device(args.device)
    # Stage-4 file checks, no test transition touched.
    checks,check_manifest = _final_test_checkpoints(args,device)
    print('[TEST CHECKPOINT] Due refit stage 4, schema/pesi/scaler validi:')
    for mt,record in check_manifest.items():
        print(f"  {mt}: epochs={record['epochs_fixed']}; sha256={record['sha256'][:16]}...; "
              f"scaler_rows={record['normalizer_train_rows']}")
    if preflight:
        print('[PRE-FLIGHT OK] Nessuna directory o etichetta del test letta, nessun output scritto')
        return
    if not args.confirm_frozen_test:
        raise ValueError('TEST: manca --confirm-frozen-test, autorizzazione esplicita obbligatoria')

    folder = args.data_root/'transitions'/TEST_TRANSITION
    print(f'[TEST HOLDOUT UNA SOLA VOLTA] Transizione finale: {folder}')
    data = load_transition(folder)
    mask=data.new_mask
    sources=np.arange(data.bundle.num_nodes,dtype=np.int64)
    eligible=int(2*int((~mask).sum())*int(mask.sum())+int(mask.sum())*(int(mask.sum())-1))
    if args.top_links > eligible:
        raise ValueError('TEST: budget superiore allo spazio dei candidati')
    print(f'[TEST] {len(sources):,} sorgenti; {eligible:,} candidati; '
          f'{len(data.positive_set):,} label positive; mai usate nella propagazione')
    results={}
    for mt,path in checks.items():
        r=_evaluate_ranking_model(data,path,sources,device=device,ks=args.ks,
            top_links=args.top_links,batch_size=args.batch_size,seed=args.seed,
            output_folder=args.output_dir/mt,plot=not args.no_plots,
            phase='final_test',collect_categories=True)
        if (r['summary']['model_type']!=mt
                or r['metrics']['candidate_pairs_scored']!=eligible
                or r['metrics']['sources_evaluated']!=len(sources)
                or len(r['top_rows'])!=args.top_links
                or sum(cat['eligible_candidates'] for cat in r['category_metrics'])!=eligible
                or sum(cat['positives_observed'] for cat in r['category_metrics'])!=len(data.positive_set)):
            raise AssertionError('TEST: modello, budget, categorie o spazio candidati incoerenti')
        results[mt]=r
        print(f"[TEST {mt}] MAP={r['metrics']['map_full_destinations']:.8f}; "
              f"Top-{args.top_links:,} veri={r['metrics']['global_top_links_true_positives']:,}")
    sampled_rows=_test_final_sampled_diagnostics(data,checks,device=device,
                                                 seed=args.seed,batch_size=args.batch_size)
    all_real=data.historical_edges | data.positive_set
    topology=[]
    for name,edges in (
        ('history', data.historical_edges), ('actual_test', all_real),
        ('predicted_graphsage', data.historical_edges | {
            (r['source_index'],r['target_index']) for r in results['graphsage']['top_rows']}),
        ('predicted_graphsage_popularity', data.historical_edges | {
            (r['source_index'],r['target_index']) for r in results['graphsage_popularity']['top_rows']}),
    ):
        print(f'[TOPOLOGIA TEST] {name}: {len(edges):,} archi')
        props=directed_network_properties(data.bundle.num_nodes,edges,
                                          path_sources=args.path_sources,seed=args.seed)
        topology.append({'graph':name,**props})
    summary_rows=[]
    category_rows=[]
    for mt, result in results.items():
        summary_rows.append({'model':mt,**result['metrics']})
        category_rows.extend(result['category_metrics'])
    args.output_dir.mkdir(parents=True,exist_ok=True)
    write_csv(args.output_dir/'comparison.csv',summary_rows,list(summary_rows[0]))
    write_csv(args.output_dir/'category_metrics.csv',category_rows,list(category_rows[0]))
    write_csv(args.output_dir/'sampled_binary_metrics.csv',sampled_rows,list(sampled_rows[0]))
    write_csv(args.output_dir/'network_properties.csv',topology,list(topology[0]))
    write_json(args.output_dir/'experiment.json',{
        'schema_version':1,'phase':'FINAL HELD-OUT TEST, no training or tuning',
        'transition':TEST_TRANSITION,'confirm_frozen_test':True,
        'selection_protocol':'global directed logits top-L, no category quotas',
        'model_selection':'validation 2024__to__Jan-Jul_25 ONLY; frozen before this run',
        'checkpoint_stage':4,'checkpoint_sha256':check_manifest,
        'source_indices_sha256':hashlib.sha256(sources.tobytes()).hexdigest(),
        'sources':len(sources),'candidates_scored_per_model':eligible,
        'positive_edges':len(data.positive_set),'top_links_budget':args.top_links,
        'seed':args.seed,'ks':list(args.ks),'batch_size':args.batch_size,
        'network_properties':True,'path_sources':args.path_sources,
        'input_sha256':{f:sha256(folder/f) for f in (
            'inference-G.json','inference-id_map.json','inference-feats.npy',
            'positive_edges.edg','metadata.json')},
        'code_sha256':{name:sha256(Path(__file__).parent/name) for name in (
            'metrics.py','utils.py','models.py','aggregators.py','prediction.py','minibatch.py')},
        'environment':{'python':platform.python_version(),
                       'torch':torch.__version__,'numpy':np.__version__},
        'models':{mt:r['summary'] for mt,r in results.items()},
        'category_metrics':category_rows,'sampled_binary_metrics':sampled_rows,
        'network_property_rows':topology,
        'limitations':[
            'Test used once after validation-only model selection: never tune after this run',
            'Link timestamps unavailable: first observed snapshot is not the true follow time',
            'New users content available from arriving snapshot, but their incoming/outgoing edges hidden',
            'Ground-truth positives never used in encoder neighborhood or historic target indegree',
            'MAP is per-source macro over sources with at least one true positive',
            f'Top-{args.top_links} global precision/recall/F1 at fixed budget; scores uncalibrated',
            'Sampled AUC/AP/F1 diagnostics use balanced 1:1 negatives and fixed 0-logit threshold; NOT real world prevalence',
            'Topology has fewer added edges than observed reality; mean shortest path is sampled undirected LCC',
            'Unobserved links within this snapshot need not be eternally false',
        ]})
    print(f'[SALVATO TEST] {args.output_dir}/comparison.csv, category_metrics.csv, '
          'sampled_binary_metrics.csv, network_properties.csv, experiment.json')
    print('[TEST COMPLETATO] Nessun training. Non usare il test per ulteriori modifiche.')


def _test_protocol_self_test():
    # Only metadata/logic: no test paths and no test labels touched.
    old=['2016-2021__to__2022','2022__to__2023','2023__to__2024']
    from .supervised_train import TRAIN_TRANSITIONS, VALIDATION_TRANSITION
    assert list(TRAIN_TRANSITIONS)==old
    assert VALIDATION_TRANSITION=='2024__to__Jan-Jul_25'
    assert _candidate_category_counts(np.array([False,False,True,True]))=={
        'old->new':4,'new->old':4,'new->new':2}
    print('[OK] Test holdout: split stage 4, nessun test letto, K/budget congelati')


def main() -> None:
    import argparse
    from pathlib import Path
    from .models import PROJECT_ROOT
    p = argparse.ArgumentParser(description='Metriche binarie e ranking candidate-complete per sorgente sulla VALIDATION')
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--rank-validation', action='store_true', help='Ranking validation: due checkpoint storici, piu eventuale GraphSAGE+popolarita')
    p.add_argument('--diagnose-validation', action='store_true', help='Diagnosi per categoria, baseline casuale/popolarita e logit, SOLO validation')
    p.add_argument('--category-budget-validation', action='store_true', help='Confronta global top-L con quota per categoria, SOLO validation')
    p.add_argument('--test-preflight',action='store_true',
                   help='Stage 4 checkpoint preflight: NON apre file o label del test')
    p.add_argument('--test-final',action='store_true',
                   help='Valutazione finale UNA VOLTA su test riservato: SOLO checkpoint stage 4')
    p.add_argument('--confirm-frozen-test',action='store_true',
                   help='Conferma esplicita che protocollo e modello sono congelati')
    p.add_argument('--graphsage-checkpoint',type=Path,
                   default=PROJECT_ROOT/'reports'/'training_full'/'graphsage_mean_temporal.pt')
    p.add_argument('--baseline-checkpoint',type=Path,
                   default=PROJECT_ROOT/'reports'/'baseline_features_only_extended'/'features_only_temporal.pt')
    p.add_argument('--popularity-checkpoint',type=Path,default=None,
                   help='Checkpoint rolling stage 3 GraphSAGE + log1p(indegree target storico)')
    p.add_argument('--reference-ranking-report',type=Path,default=None,
                   help='Ranking validation preesistente con hash verificati: riusa i due modelli originali e valuta solo la variante')
    p.add_argument('--data-root',type=Path,default=PROJECT_ROOT/'processed'/'graphsage_temporal')
    p.add_argument('--output-dir',type=Path,default=PROJECT_ROOT/'reports'/'ranking_validation_demo')
    p.add_argument('--device',choices=('cpu','cuda','auto'),default='auto')
    p.add_argument('--max-sources',type=int,default=240,
                   help='240 demo cohort; 0 = ALL sources, candidate-complete exact MAP')
    p.add_argument('--top-links',type=int,default=30,
                   help='Global top-L among sources scored (L fixed in advance)')
    p.add_argument('--ks',type=str,default='10,50,100')
    p.add_argument('--batch-size',type=int,default=8192)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--network-properties',action='store_true',
                   help='Only --max-sources 0; compute historical/real/predicted topology')
    p.add_argument('--path-sources',type=int,default=32)
    p.add_argument('--score-samples',type=int,default=5000, help='Coppie per categoria campionate uniformemente SOLO per quantili logit')
    p.add_argument('--ranking-report',type=Path,default=None, help='experiment.json del ranking COMPLETO precedente, per audit Top-L senza nuovo ranking')
    p.add_argument('--no-plots',action='store_true')
    p.add_argument('--overwrite',action='store_true')
    args=p.parse_args()
    if args.self_test:
        _self_test()
        _ranking_self_test()
        _diagnostic_self_test()
        _category_budget_self_test()
        _test_protocol_self_test()
        return
    if args.reference_ranking_report is not None and args.diagnose_validation:
        p.error('--reference-ranking-report vale solo per --rank-validation')
    modes=(args.rank_validation,args.diagnose_validation,args.category_budget_validation,
           args.test_preflight,args.test_final)
    if sum(modes) > 1:
        p.error('Specificare una sola modalita di valutazione')
    if not any(modes):
        p.print_help();return
    try:
        args.ks=tuple(int(x) for x in args.ks.split(','))
    except ValueError as exc:
        p.error('--ks deve essere una lista di interi, es. 10,50,100')
    if args.test_preflight or args.test_final:
        _test_final(args,preflight=args.test_preflight)
    elif args.category_budget_validation:
        _category_budget_validation(args)
    elif args.diagnose_validation:
        _validation_diagnostics(args)
    else:
        _validation_ranking(args)


if __name__ == '__main__':
    try:
        main()
    except (OSError,ValueError,RuntimeError,AssertionError,KeyError,FloatingPointError) as exc:
        raise SystemExit(f'[ERRORE metrics] {exc}') from exc
