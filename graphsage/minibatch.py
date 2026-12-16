"""Directed, temporal, cold-start pair sampling for GraphSAGE (PyTorch).

Adaptation of the original TF1 `EdgeMinibatchIterator` to our directed
link-prediction task. Training consumes `inference-*` graph files and uses
`positive_edges.edg` ONLY as supervised targets. No future edge is added to
GraphSAGE's neighborhood matrices.

Every future positive edge must involve at least one node NEW in the arrival
snapshot. This is verified, not assumed silently.

Negative candidates are ordered pairs (u,v), u != v, involving a new node,
which are absent from BOTH the observed historical graph and the entire target
snapshot's positive labels. Negatives are sampled separately for old->new,
new->old, new->new, preserving the positive category counts (stratified 1:k).
This is label-aware sampling, not an actual prediction/inference procedure.

The negative distribution is ARTIFICIAL and class-balanced: its AUC, precision,
recall, F1 and sampled MAP are not automatically population-wide metrics. A
candidate-complete ranking evaluation is provided separately by graphsage.metrics.

CLI validation (no outputs, no training, CPU only):
    python -m graphsage.minibatch --self-test
    python -m graphsage.minibatch --transition 2016-2021__to__2022
    python -m graphsage.minibatch --transition 2022__to__2023 --negatives-per-positive 2
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch import Tensor

from .models import GraphBundle, PROJECT_ROOT, load_bundle

CATEGORY_NAMES = ("old->new", "new->old", "new->new")


def _category(u: int, v: int, is_new: np.ndarray) -> str:
    """Classify an ordered pair by the arrival status of its endpoints."""
    a, b = bool(is_new[u]), bool(is_new[v])
    if not a and b:
        return "old->new"
    if a and not b:
        return "new->old"
    if a and b:
        return "new->new"
    return "old->old"


@dataclass
class TransitionPairs:
    """A temporal inference graph and its disjoint, directed future labels."""

    bundle: GraphBundle
    positive_pairs: Tensor  # CPU int64 [P,2]
    historical_edges: set[tuple[int, int]]
    positive_set: set[tuple[int, int]]
    metadata: dict

    @property
    def new_mask(self) -> np.ndarray:
        return self.bundle.new_node_mask.numpy()

    @property
    def positive_counts(self) -> dict[str, int]:
        mask = self.new_mask
        counts = Counter(_category(int(a), int(b), mask) for a, b in self.positive_pairs.tolist())
        return {key: counts[key] for key in CATEGORY_NAMES}


def load_transition(folder: str | Path) -> TransitionPairs:
    """Validate disjoint supervision; never inject labels into the graph."""
    folder = Path(folder)
    bundle = load_bundle(folder, prefix="inference")
    metadata_path = folder / "metadata.json"
    if not metadata_path.is_file():
        raise ValueError(f"Metadati della transizione assenti: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("metadata.json non valido")
    expected_nodes = metadata.get("inference_graph_nodes")
    expected_history = metadata.get("inference_graph_edges")
    expected_new = metadata.get("test_new_nodes")
    if expected_nodes != bundle.num_nodes or expected_history != bundle.num_edges:
        raise ValueError("Conteggi grafo incongruenti con metadata.json")
    if expected_new != int(bundle.new_node_mask.sum()):
        raise ValueError("Numero nuovi utenti incoerente con metadata.json")
    if expected_new < 1:
        raise ValueError("Nessun utente nuovo nello snapshot: il protocollo cold-start non si applica")

    known_edges = set(zip(bundle.edge_index[0].tolist(), bundle.edge_index[1].tolist()))
    future_path = folder / "positive_edges.edg"
    positives: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    mask = bundle.new_node_mask.numpy()
    with future_path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, 1):
            tokens = line.strip().split()
            if len(tokens) != 2:
                raise ValueError(f"{future_path}: riga {line_num}, attese due colonne")
            a, b = tokens
            if a not in bundle.id_map or b not in bundle.id_map:
                raise ValueError(f"{future_path}: riga {line_num}, utente sconosciuto")
            u, v = bundle.id_map[a], bundle.id_map[b]
            pair = (u, v)
            if u == v:
                raise ValueError(f"{future_path}: riga {line_num}, self-loop")
            if pair in known_edges:
                raise ValueError(f"LEAKAGE: il positivo alla riga {line_num} e' gia' nel grafo storico")
            if pair in seen:
                raise ValueError(f"{future_path}: riga {line_num}, positivo duplicato")
            if not (mask[u] or mask[v]):
                raise ValueError(
                    f"{future_path}: riga {line_num}, arco old->old. "
                    "Gestire separatamente questo scenario, non forzare il campionamento cold-start."
                )
            seen.add(pair)
            positives.append(pair)
    if not positives:
        raise ValueError("positive_edges.edg e' vuoto")
    if len(positives) != metadata.get("future_positive_edges_separate"):
        raise ValueError("Numero positivi differente da metadata.json")
    counts = Counter(_category(u, v, mask) for u, v in positives)
    labels = {
        "old->new": "new_edges_old_to_new",
        "new->old": "new_edges_new_to_old",
        "new->new": "new_edges_new_to_new",
    }
    for key, meta_field in labels.items():
        if counts[key] != metadata.get(meta_field):
            raise ValueError(f"{meta_field}: il file delle label non coincide con metadata.json")
    if metadata.get("new_edges_old_to_old") != 0:
        raise ValueError("metadata.json contiene archi old->old: richiede un protocollo diverso")

    return TransitionPairs(
        bundle=bundle,
        positive_pairs=torch.tensor(positives, dtype=torch.long),
        historical_edges=known_edges,
        positive_set=seen,
        metadata=metadata,
    )


@dataclass
class SampledPairs:
    """Deterministic CPU tensors ready for training/evaluation."""

    pairs: Tensor  # int64 [P + N,2]
    labels: Tensor  # float32 [P + N]
    positive_count: int
    negative_count: int
    counts_by_category: dict[str, dict[str, int]]

    def batches(self, batch_size: int, *, shuffle: bool = True,
                seed: int = 0) -> Iterator[tuple[Tensor, Tensor]]:
        if batch_size < 1:
            raise ValueError("batch_size deve essere positivo")
        size = len(self.labels)
        order = np.random.default_rng(seed).permutation(size) if shuffle else np.arange(size)
        for start in range(0, size, batch_size):
            positions = torch.from_numpy(order[start:start + batch_size].copy())
            yield self.pairs[positions], self.labels[positions]


def sample_directed_negatives(
    data: TransitionPairs,
    *,
    negatives_per_positive: int = 1,
    seed: int = 42,
    max_positives: int | None = None,
) -> SampledPairs:
    """Generate class-stratified negatives via rejection, without NxN arrays.

    `max_positives` can bound a quick test/training run. It chooses positives
    randomly without changing their labels; default None uses ALL positives.

    Important: the excluded set always includes ALL target-snapshot positive
    edges, even when using a positive subset. This prevents false negatives.
    """
    if type(negatives_per_positive) is not int or negatives_per_positive < 1:
        raise ValueError("negatives_per_positive deve essere un intero >= 1")
    if max_positives is not None and (type(max_positives) is not int or max_positives < 1):
        raise ValueError("max_positives deve essere un intero >= 1")
    rng = np.random.default_rng(seed)
    full_positives = data.positive_pairs.numpy()
    if max_positives is not None and max_positives < len(full_positives):
        indices = rng.choice(len(full_positives), size=max_positives, replace=False)
        positives = full_positives[indices]
    else:
        positives = full_positives

    mask = data.new_mask
    new_indices = np.flatnonzero(mask)
    old_indices = np.flatnonzero(~mask)
    if not len(new_indices) or not len(old_indices):
        raise ValueError("Per il negative sampling servono almeno un utente storico e uno nuovo")

    category_labels = np.empty(len(positives), dtype=np.int8)
    category_labels[(~mask[positives[:, 0]]) & mask[positives[:, 1]]] = 0
    category_labels[mask[positives[:, 0]] & (~mask[positives[:, 1]])] = 1
    category_labels[mask[positives[:, 0]] & mask[positives[:, 1]]] = 2
    if bool(((~mask[positives[:, 0]]) & (~mask[positives[:, 1]])).any()):
        raise ValueError("Positivo old->old inatteso")

    forbidden = data.historical_edges | data.positive_set
    blocked_by_category = Counter(_category(u, v, mask) for u, v in forbidden)
    sampled: set[tuple[int, int]] = set()
    generated: list[tuple[int, int]] = []
    category_summary: dict[str, dict[str, int]] = {}

    for category_id, key in enumerate(CATEGORY_NAMES):
        pos_count = int((category_labels == category_id).sum())
        wanted = pos_count * negatives_per_positive
        if category_id in (0, 1):
            possible = len(old_indices) * len(new_indices)
        else:
            possible = len(new_indices) * (len(new_indices) - 1)
        # Count forbidden in *this* category (usually only ground truth), not
        # over the entire candidate space (would require huge NxN memory).
        blocked = blocked_by_category[key]
        available = possible - blocked
        if wanted > available:
            raise ValueError(
                f"Categoria {key}: richiesti {wanted:,} negativi univoci, "
                f"disponibili solo {available:,}"
            )
        collected = 0
        attempts = 0
        while collected < wanted:
            remaining = wanted - collected
            take = min(max(int(remaining * 1.3), 256), 65536)
            if category_id == 0:
                src = old_indices[rng.integers(len(old_indices), size=take)]
                dst = new_indices[rng.integers(len(new_indices), size=take)]
            elif category_id == 1:
                src = new_indices[rng.integers(len(new_indices), size=take)]
                dst = old_indices[rng.integers(len(old_indices), size=take)]
            else:
                src = new_indices[rng.integers(len(new_indices), size=take)]
                dst = new_indices[rng.integers(len(new_indices), size=take)]
            for u, v in zip(src, dst):
                pair = (int(u), int(v))
                if pair[0] == pair[1] or pair in forbidden or pair in sampled:
                    continue
                sampled.add(pair)
                generated.append(pair)
                collected += 1
                if collected == wanted:
                    break
            attempts += take
            if attempts > max(10000, 25 * max(1, wanted)):
                raise RuntimeError(f"Campionamento della categoria {key} non converge")
        category_summary[key] = {"positive": pos_count, "negative": collected}

    negatives = np.array(generated, dtype=np.int64).reshape(-1, 2)
    pairs = np.concatenate((positives, negatives), axis=0).astype(np.int64, copy=False)
    labels = np.concatenate((
        np.ones(len(positives), dtype=np.float32),
        np.zeros(len(negatives), dtype=np.float32),
    ))
    if not (len(pairs) == len(labels) and np.isfinite(labels).all()):
        raise AssertionError("Campioni non coerenti")
    return SampledPairs(
        pairs=torch.from_numpy(np.ascontiguousarray(pairs)),
        labels=torch.from_numpy(labels),
        positive_count=len(positives),
        negative_count=len(negatives),
        counts_by_category=category_summary,
    )


def _self_test() -> None:
    """Validate negative categories, directedness, no false negatives and seeds."""
    from .models import GraphBundle

    ids = [str(x) for x in range(6)]
    # Old: 0,1,2. New: 3,4,5. Historical 0->1 and 2->1.
    bundle = GraphBundle(
        node_ids=ids,
        id_map={x: i for i, x in enumerate(ids)},
        x=torch.zeros((6, 768)),
        edge_index=torch.tensor([[0, 2], [1, 1]], dtype=torch.long),
        new_node_mask=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.bool),
        folder=Path("unused"), prefix="inference",
    )
    positive = {(0, 3), (3, 0), (3, 4), (5, 1), (2, 4), (4, 5)}
    data = TransitionPairs(
        bundle=bundle,
        positive_pairs=torch.tensor(sorted(positive), dtype=torch.long),
        historical_edges={(0, 1), (2, 1)},
        positive_set=positive,
        metadata={},
    )
    examples = sample_directed_negatives(data, negatives_per_positive=1, seed=7)
    again = sample_directed_negatives(data, negatives_per_positive=1, seed=7)
    assert torch.equal(examples.pairs, again.pairs)
    assert torch.equal(examples.labels, again.labels)
    assert examples.positive_count == 6 and examples.negative_count == 6
    negatives = set(map(tuple, examples.pairs[6:].tolist()))
    assert not (negatives & positive)
    assert not (negatives & data.historical_edges)
    assert all(a != b and (bundle.new_node_mask[a] or bundle.new_node_mask[b]) for a, b in negatives)
    for key, stats in examples.counts_by_category.items():
        observed = sum(_category(a, b, data.new_mask) == key for a, b in negatives)
        assert observed == stats["negative"] == stats["positive"]
    assert len(list(examples.batches(4, shuffle=False))) == 3
    # Crucial: positive SUBSET must still blacklist ALL hidden positives.
    partial = sample_directed_negatives(data, max_positives=3, seed=3)
    partial_neg = set(map(tuple, partial.pairs[3:].tolist()))
    assert not (partial_neg & positive)
    try:
        sample_directed_negatives(data, negatives_per_positive=50)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected shortage of unique candidate negatives")
    print("[OK] Self-test sampling: orientamento, categorie, seed, falsi negativi, batch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Test senza dataset")
    parser.add_argument("--data-root", type=Path,
                        default=PROJECT_ROOT / "processed" / "graphsage_temporal")
    parser.add_argument("--transition", default="2016-2021__to__2022")
    parser.add_argument("--negatives-per-positive", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-positives", type=int, default=None,
                        help="Limita il test a N positivi, ma esclude comunque tutti i positivi reali dai negativi")
    args = parser.parse_args()

    _self_test()
    if args.self_test:
        print("[COMPLETATO] Test interni superati; nessun dato reale letto")
        return

    path = args.data_root / "transitions" / args.transition
    print(f"[INFO] Lettura transizione: {path}")
    data = load_transition(path)
    print(f"[OK] Grafo storico: {data.bundle.num_nodes:,} utenti; "
          f"{data.bundle.num_edges:,} archi; {int(data.bundle.new_node_mask.sum()):,} utenti nuovi")
    print(f"[OK] Etichette future: {len(data.positive_pairs):,} positivi, "
          "tutti disgiunti dal contesto; nessun old->old")
    sampled = sample_directed_negatives(
        data, negatives_per_positive=args.negatives_per_positive,
        seed=args.seed, max_positives=args.max_positives,
    )
    print(f"[OK] Campionamento: {sampled.positive_count:,} positivi e "
          f"{sampled.negative_count:,} negativi")
    for key, stats in sampled.counts_by_category.items():
        print(f"    {key}: {stats['positive']:,} positivi, {stats['negative']:,} negativi")
    print("[COMPLETATO] Negative sampling verificato; nessun training e nessun file generato")
    print("[NOTA] Metriche su negativi campionati NON equivalgono a ranking sull'intero spazio candidato")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, AssertionError, KeyError) as exc:
        raise SystemExit(f"[ERRORE minibatch] {exc}") from exc
