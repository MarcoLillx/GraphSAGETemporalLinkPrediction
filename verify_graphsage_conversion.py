#!/usr/bin/env python3
"""Independently verify temporal GraphSAGE bundles without modifying them.

Validate node order, append-only indices, exact directed edges, float32
features, compatibility labels and conversion provenance. Inference graphs
must contain historical edges only; separate positive edges must equal the
observed edge delta. Only the requested temporal prefix is inspected.

No GPU or DistilBERT inference is required. Structural verification does not
establish the correctness of downstream sampling, normalization or training.
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from bert_encoding_temporal import EMBEDDING_DIM, ROOT, SNAPSHOTS, collect_snapshots
from prepare_graphsage_data import bundle_hashes
from graphsage.utils import sha256


class VerificationError(ValueError):
    """Raised when an artifact fails a structural or provenance check."""
    pass


def require(condition: bool, message: str) -> None:
    """Raise a conversion verification error if an invariant fails."""
    if not condition:
        raise VerificationError(message)


def read_json(path: Path):
    """Load a required JSON artifact."""
    if not path.is_file():
        raise VerificationError(f"File mancante: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def slug(name: str) -> str:
    """Convert the known snapshot names to their artifact path form."""
    return name.replace(" ", "_")


def read_edge_file(path: Path, *, valid_ids: set[str], drop_loops: bool) -> set[tuple[str, str]]:
    """Read directed edges, allowing deduplication only for raw input lists."""
    if not path.is_file():
        raise VerificationError(f"Edge list mancante: {path}")
    edges: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            tokens = line.strip().split()
            if not tokens:
                continue
            require(len(tokens) == 2, f"{path}:{number}: attesi 2 ID")
            u, v = tokens
            require(u in valid_ids and v in valid_ids,
                    f"{path}:{number}: ID assente dal dizionario dei nodi: {u}, {v}")
            if u == v:
                if drop_loops:
                    continue
                raise VerificationError(f"{path}:{number}: self-loop non ammesso nei positivi")
            if not drop_loops:
                require((u, v) not in edges, f"{path}:{number}: arco duplicato")
            edges.add((u, v))
    return edges


def check_map(path: Path, expected_ids: set[str], previous_map: dict[str, int]) -> dict[str, int]:
    """Check exact node coverage and stable append-only indices."""
    mapping = read_json(path)
    require(isinstance(mapping, dict), f"{path}: JSON non e' un dizionario")
    require(set(mapping) == expected_ids,
            f"{path}: insieme degli utenti differente (mancanti {len(expected_ids - set(mapping))}, "
            f"extra {len(set(mapping) - expected_ids)})")
    values = list(mapping.values())
    require(all(type(i) is int for i in values), f"{path}: indici non interi")
    require(set(values) == set(range(len(expected_ids))), f"{path}: indici non 0..N-1")
    require(all(mapping[u] == ix for u, ix in previous_map.items()),
            f"{path}: gli indici degli utenti precedenti sono cambiati")
    new_ids = expected_ids - set(previous_map)
    require(set(mapping[u] for u in new_ids) == set(range(len(previous_map), len(expected_ids))),
            f"{path}: indici dei nuovi utenti non append-only")
    return mapping


def check_graph(path: Path, mapping: dict[str, int], expected_edges: set[tuple[str, str]],
                test_nodes: set[str]) -> None:
    """Verify node attributes and exact directed edge membership."""
    graph = read_json(path)
    require(isinstance(graph, dict), f"{path}: formato JSON non valido")
    require(graph.get("directed") is True, f"{path}: il grafo deve essere orientato")
    require(graph.get("multigraph") is False, f"{path}: multigraph non consentito")
    nodes = graph.get("nodes")
    links = graph.get("links")
    require(isinstance(nodes, list) and isinstance(links, list),
            f"{path}: campi nodes/links mancanti")
    require(len(nodes) == len(mapping), f"{path}: numero di nodi errato")
    require(len(links) == len(expected_edges),
            f"{path}: numero di archi errato (JSON={len(links)}, attesi={len(expected_edges)})")
    ordered_ids = [None] * len(mapping)
    for uid, index in mapping.items():
        ordered_ids[index] = uid
    for pos, entry in enumerate(nodes):
        require(isinstance(entry, dict) and entry.get("id") == ordered_ids[pos],
                f"{path}: nodo {pos} non allineato a id_map")
        require(entry.get("val") is False, f"{path}: nodo {pos} val inatteso")
        require(entry.get("test") is (ordered_ids[pos] in test_nodes),
                f"{path}: flag test errato per nodo {ordered_ids[pos]}")
    observed: set[tuple[str, str]] = set()
    for link in links:
        require(isinstance(link, dict), f"{path}: link malformato")
        edge = (link.get("source"), link.get("target"))
        require(edge[0] in mapping and edge[1] in mapping,
                f"{path}: arco con nodo sconosciuto {edge}")
        require(edge[0] != edge[1], f"{path}: self-loop inatteso {edge}")
        require(edge not in observed, f"{path}: arco duplicato {edge}")
        observed.add(edge)
    if observed != expected_edges:
        missing = expected_edges - observed
        extra = observed - expected_edges
        raise VerificationError(
            f"{path}: archi diversi dalla sorgente (mancanti={len(missing)}, extra={len(extra)}; "
            f"esempio mancante={next(iter(missing), None)}, extra={next(iter(extra), None)})"
        )
    del graph, observed
    gc.collect()


def check_class_map(path: Path, expected_ids: set[str]) -> None:
    """Verify all-zero compatibility labels; these are not targets."""
    class_map = read_json(path)
    require(isinstance(class_map, dict) and set(class_map) == expected_ids,
            f"{path}: class_map non allineata ai nodi")
    require(all(type(value) is int and value == 0 for value in class_map.values()),
            f"{path}: class_map deve contenere solo placeholder 0")


def check_feature_matrix(path: Path, mapping: dict[str, int], *, dictionary_path: Path | None,
                         reference_matrix: np.ndarray | None = None) -> np.ndarray:
    """Validate a feature matrix against a dictionary or reference matrix."""
    if not path.is_file():
        raise VerificationError(f"Matrice mancante: {path}")
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    require(matrix.shape == (len(mapping), EMBEDDING_DIM),
            f"{path}: shape errata {matrix.shape}")
    require(matrix.dtype == np.dtype("float32"), f"{path}: dtype errato {matrix.dtype}")
    require(bool(np.isfinite(matrix).all()), f"{path}: valori NaN o infiniti")
    if reference_matrix is not None:
        require(bool(np.array_equal(matrix, reference_matrix)),
                f"{path}: feature diverse da quelle dello snapshot corrente")
    if dictionary_path is not None:
        if not dictionary_path.is_file():
            raise VerificationError(f"Dizionario mancante: {dictionary_path}")
        with dictionary_path.open("rb") as handle:
            dictionary = pickle.load(handle)
        require(isinstance(dictionary, dict) and len(dictionary) == len(mapping),
                f"{dictionary_path}: dizionario inatteso")
        require(set(dictionary) == {int(u) for u in mapping},
                f"{dictionary_path}: ID differenti")
        for uid, index in mapping.items():
            vector = dictionary[int(uid)]
            if hasattr(vector, "detach"):
                vector = vector.detach().cpu().numpy()
            values = np.asarray(vector)
            require(values.shape == (EMBEDDING_DIM,) and values.dtype == np.float32,
                    f"{dictionary_path}: vettore non float32/768 dell'utente {uid}")
            require(bool(np.array_equal(matrix[index], values)),
                    f"{path}: riga {index} differente dall'embedding utente {uid}")
        del dictionary
        gc.collect()
    return matrix


def verify(args: argparse.Namespace) -> None:
    """Check the selected snapshot and transition prefix against source data."""
    bundle = read_json(args.output_dir / "conversion_manifest.json")
    require(bundle.get("format") == "graphsage-temporal-v1",
            "conversion_manifest.json: formato sconosciuto")
    require(bundle.get("graph_directed") is True, "Manifest: il grafo non risulta orientato")
    require(bundle.get("feature_dim") == EMBEDDING_DIM,
            "Manifest: numero di dimensioni errato")
    require(bundle.get("edge_direction") == "follower_to_followed",
            "Manifest: semantica degli archi inattesa")

    sources, combined_posts, additions = collect_snapshots(args.dataset_root, args.through)
    del combined_posts
    manifest_path = args.embeddings_dir / "manifest.json"
    emb_manifest = read_json(manifest_path)
    has_provenance = "embedding_manifest_sha256" in bundle
    if has_provenance:
        require(bundle["embedding_manifest_sha256"] == sha256(manifest_path),
                "Embedding manifest changed since conversion")
        require(bundle.get("encoder") == emb_manifest.get("encoder"),
                "Encoder metadata differs from the embedding manifest")
    else:
        print("[LEGACY] No recorded conversion hashes; performing structural checks only.")
    require(emb_manifest.get("snapshots", [])[:len(sources)] == sources,
            "Manifest degli embedding differente dai CSV originali")
    print("[OK] Fingerprint e manifest degli embedding coerenti con i CSV")
    # --through selects a prefix even when conversion produced all snapshots.
    # Only the selected files are verified; later entries are not evidence of
    # verification and must not force opening the held-out final transition.
    require(isinstance(bundle.get("snapshots"), list) and
            len(sources) <= len(bundle["snapshots"]) <= len(SNAPSHOTS),
            "Manifest conversione: numero di snapshot errato")
    require(isinstance(bundle.get("transitions"), list) and
            len(bundle["transitions"]) == len(bundle["snapshots"]) - 1,
            "Manifest conversione: numero di transizioni errato")

    earlier_map: dict[str, int] = {}
    earlier_edges: set[tuple[str, str]] = set()
    cumulative_ids: set[str] = set()
    earlier_name: str | None = None

    for i, (src, current_posts) in enumerate(zip(sources, additions)):
        name = src["name"]
        new_ids = set(current_posts["account_id"].astype(str)) - cumulative_ids
        cumulative_ids.update(new_ids)
        ids = set(cumulative_ids)
        prefix = args.output_dir / "snapshots" / slug(name) / "graph"
        current_map = check_map(Path(str(prefix) + "-id_map.json"), ids, earlier_map)
        current_edges = read_edge_file(args.dataset_root / name / "social_network.edg",
                                       valid_ids=ids, drop_loops=True)
        check_graph(Path(str(prefix) + "-G.json"), current_map, current_edges, set())
        check_class_map(Path(str(prefix) + "-class_map.json"), ids)
        current_features = check_feature_matrix(
            Path(str(prefix) + "-feats.npy"), current_map,
            dictionary_path=args.embeddings_dir / f"user_features_{slug(name)}.pkl")

        snap_meta = bundle["snapshots"][i]
        if has_provenance:
            require(snap_meta.get("input_sha256") == {
                "edges": sha256(args.dataset_root / name / "social_network.edg"),
                "features": sha256(args.embeddings_dir / f"user_features_{slug(name)}.pkl"),
            }, f"{name}: conversion input hash mismatch")
            require(snap_meta.get("output_sha256") == bundle_hashes(prefix.parent, "graph"),
                    f"{name}: snapshot bundle hash mismatch")
        require(snap_meta.get("name") == name and snap_meta.get("nodes") == len(ids) and
                snap_meta.get("edges") == len(current_edges) and
                snap_meta.get("new_users") == len(new_ids),
                f"Manifest: statistiche dello snapshot {name} non coerenti")
        print(f"[OK] SNAPSHOT {name}: {len(ids):,} nodi, {len(current_edges):,} archi; "
              f"feature {current_features.shape} allineate ai .pkl")

        if earlier_name is not None:
            require(earlier_edges <= current_edges,
                    f"{name}: gli archi storici non sono tutti presenti nello snapshot")
            folder = (args.output_dir / "transitions" /
                      f"{slug(earlier_name)}__to__{slug(name)}")
            if has_provenance:
                require(bundle["transitions"][i - 1].get("output_sha256") ==
                        bundle_hashes(folder, "inference", transition=True),
                        f"{name}: transition bundle hash mismatch")
            inf_prefix = folder / "inference"
            inf_map = check_map(Path(str(inf_prefix) + "-id_map.json"), ids, earlier_map)
            require(inf_map == current_map,
                    f"{name}: ID map del contesto differente da quella dello snapshot")
            check_graph(Path(str(inf_prefix) + "-G.json"), inf_map, earlier_edges, new_ids)
            check_class_map(Path(str(inf_prefix) + "-class_map.json"), ids)
            _ = check_feature_matrix(Path(str(inf_prefix) + "-feats.npy"), inf_map,
                                     dictionary_path=None, reference_matrix=current_features)
            positive_edges = read_edge_file(folder / "positive_edges.edg", valid_ids=ids,
                                            drop_loops=False)
            delta = current_edges - earlier_edges
            require(positive_edges == delta,
                    f"{name}: positive_edges.edg diverso dal delta reale "
                    f"(mancanti={len(delta-positive_edges)}, extra={len(positive_edges-delta)})")
            require(not (positive_edges & earlier_edges),
                    f"{name}: data leakage, target presenti nel grafo storico")
            n_new, n_old = len(new_ids), len(ids) - len(new_ids)
            categories = Counter((a in new_ids, b in new_ids) for a, b in delta)
            expected = {
                "training_snapshot": earlier_name,
                "test_snapshot": name,
                "train_edges_known": len(earlier_edges),
                "inference_graph_edges": len(earlier_edges),
                "inference_graph_nodes": len(ids),
                "test_new_nodes": len(new_ids),
                "future_positive_edges_separate": len(delta),
                "new_edges_old_to_old": categories[(False, False)],
                "new_edges_old_to_new": categories[(False, True)],
                "new_edges_new_to_old": categories[(True, False)],
                "new_edges_new_to_new": categories[(True, True)],
                "candidate_pairs_involving_new_nodes": 2 * n_old * n_new + n_new * (n_new - 1),
            }
            metadata = read_json(folder / "metadata.json")
            for key, value in expected.items():
                require(metadata.get(key) == value,
                        f"{folder / 'metadata.json'}: {key}: atteso {value}, ottenuto "
                        f"{metadata.get(key)}")
                require(bundle["transitions"][i - 1].get(key) == value,
                        f"Manifest: transizione {earlier_name} -> {name}: {key} incoerente")
            require(metadata.get("strict_no_future_edge_in_inference_graph") is True,
                    f"{name}: metadata non conferma separazione futura")
            print(f"    [OK] TRANSIZIONE {earlier_name} -> {name}: "
                  f"{len(earlier_edges):,} archi storici; {len(delta):,} positivi "
                  "separati, zero leakage strutturale")
            del positive_edges, delta, metadata

        earlier_map = current_map
        earlier_edges = current_edges
        earlier_name = name
        del current_features
        gc.collect()

    print(f"\n[VERIFICA COMPLETATA] Bundle e contesti verificati fino a {args.through}; "
          "gli snapshot successivi non sono stati verificati.")
    print("Nessun file originale o generato e' stato modificato.")
    print("IMPORTANTE: questo controllo non valuta negative sampling, "
          "normalizzazione o correttezza del futuro training.")


def parse_args() -> argparse.Namespace:
    """Parse the dataset, embedding and conversion artifact locations."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset")
    parser.add_argument("--embeddings-dir", type=Path, default=ROOT / "embeddings")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "processed" / "graphsage_temporal")
    parser.add_argument("--through", choices=SNAPSHOTS, default=SNAPSHOTS[-1])
    return parser.parse_args()


if __name__ == "__main__":
    try:
        verify(parse_args())
    except (OSError, ValueError, TypeError, KeyError, IndexError, pickle.UnpicklingError) as error:
        print(f"\n[ERRORE VERIFICA] {error}", file=sys.stderr)
        sys.exit(1)
