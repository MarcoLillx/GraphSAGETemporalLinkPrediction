"""Metriche per directed temporal link prediction, adattate da metrics.py (TF1).

AVVERTENZA METODOLOGICA:
  ROC-AUC, average precision (AP), precision/recall/F1 e sampled MAP calcolati
  su negativi campionati NON stimano automaticamente le prestazioni sull'intero
  spazio dei candidati. La MAP completa per sorgente richiede il ranking di
  TUTTI i destinatari eleggibili: sara' sviluppata separatamente.

Qui AP e' l'average precision GLOBALE della classificazione binaria.
La sampled MAP e' la media delle AP per sorgenti con almeno un positivo E
un negativo nel campione; si riportano anche il numero di sorgenti coperte.

Eseguire: python -m graphsage.metrics --self-test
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true", help="Test metriche senza file")
    args = p.parse_args()
    if args.self_test:
        _self_test()
    else:
        p.print_help()


if __name__ == "__main__":
    main()
