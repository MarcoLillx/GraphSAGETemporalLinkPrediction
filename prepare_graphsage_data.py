#!/usr/bin/env python3
"""Convert real snapshots into GraphSAGE bundles and inductive contexts.

For snapshot t, export the observed graph, stable append-only node indices,
and raw user features. For transition t -> t+1, the inference graph contains
all nodes and features available at t+1, but only observed edges from t.
Future positive edges are stored separately for evaluation.

Outputs use the legacy node-link format under processed/graphsage_temporal/.
class_map is an all-zero compatibility placeholder, not a training target.
Feature normalization is fitted downstream on training data only. Source
CSV, edge lists and embedding files are read-only.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from bert_encoding_temporal import EMBEDDING_DIM, ROOT, SNAPSHOTS, collect_snapshots
from analyze_temporal_graphs import read_edges
from graphsage.utils import sha256


class ConversionError(ValueError):
    """Raised when incompatible inputs make graph conversion unsafe."""


def slug(name: str) -> str:
    """Convert snapshot whitespace to underscores for artifact paths."""
    return re.sub(r"\s+", "_", name)


def atomic_path(target: Path, writer) -> None:
    """Write a binary artifact atomically without exposing partial output."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".tmp_", suffix=target.suffix, dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, target)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write_json(target: Path, payload: Any) -> None:
    """Serialize graph metadata using the existing JSON format."""
    def writer(handle):
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        handle.write(text.encode("utf-8"))
    atomic_path(target, writer)


def write_npy(target: Path, data: np.ndarray) -> None:
    """Write a NumPy feature matrix without pickled objects."""
    atomic_path(target, lambda handle: np.save(handle, data, allow_pickle=False))


def write_edge_list(target: Path, edges: set[tuple[str, str]], idx: dict[str, int]) -> None:
    """Write directed pairs in stable source and target index order."""
    def writer(handle):
        for a, b in sorted(edges, key=lambda x: (idx[x[0]], idx[x[1]])):
            handle.write(f"{a}\t{b}\n".encode("utf-8"))
    atomic_path(target, writer)


def write_node_link(target: Path, ordered_ids: list[str], idx: dict[str, int],
                    edges: set[tuple[str, str]], test_nodes: set[str]) -> None:
    """Stream nodes and sorted links without building a second large edge list."""
    def writer(handle):
        handle.write(b'{"directed":true,"multigraph":false,"graph":{},"nodes":[')
        for i, uid in enumerate(ordered_ids):
            if i:
                handle.write(b",")
            handle.write(json.dumps({
                "id": uid, "val": False, "test": uid in test_nodes
            }, separators=(",", ":")).encode("utf-8"))
        handle.write(b'],"links":[')
        for i, (src, dst) in enumerate(sorted(edges, key=lambda e: (idx[e[0]], idx[e[1]]))):
            if i:
                handle.write(b",")
            handle.write(json.dumps({"source": src, "target": dst},
                                    separators=(",", ":")).encode("utf-8"))
        handle.write(b"]}")
    atomic_path(target, writer)


def assert_available_output(out_dir: Path, force: bool) -> None:
    """Prevent accidental overwrite of an existing conversion."""
    # --overwrite permits replacing conversion outputs only.
    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        raise ConversionError(
            f"Output esistente: {out_dir}. Non sovrascrivo automaticamente. "
            "Per ricrearlo dopo aver verificato gli input, usa --overwrite "
            "oppure scegli --output-dir diverso."
        )


def check_manifest(sources: list[dict], embeddings_dir: Path) -> dict:
    """Check that the embedding manifest matches the selected dataset prefix."""
    p = embeddings_dir / "manifest.json"
    if not p.is_file():
        raise ConversionError(f"Manifest degli embedding mancante: {p}")
    with p.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    registered = obj.get("snapshots", [])
    if not isinstance(registered, list) or registered[:len(sources)] != sources:
        raise ConversionError(
            "Il manifest degli embedding non coincide con i CSV: "
            "non convertire dati di versioni differenti."
        )
    print("[OK] Manifest e fingerprint dei CSV coincidono con gli embedding")
    return obj


def vector_matrix(path: Path, ordered_ids: list[str]) -> np.ndarray:
    """Align raw user vectors to graph indices and validate dimensions and dtype."""
    if not path.is_file():
        raise ConversionError(f"Dizionario delle feature mancante: {path}")
    # Only unpickle trusted, locally generated embedding files.
    with path.open("rb") as f:
        mapping = pickle.load(f)
    if not isinstance(mapping, dict) or any(type(k) is not int for k in mapping):
        raise ConversionError(f"{path}: atteso dizionario con chiavi int")
    actual = set(mapping)
    expected = {int(u) for u in ordered_ids}
    if actual != expected:
        raise ConversionError(
            f"{path}: chiavi differenti dagli utenti correnti "
            f"(mancanti {len(expected-actual)}, extra {len(actual-expected)})"
        )
    matrix = np.empty((len(ordered_ids), EMBEDDING_DIM), dtype=np.float32)
    for i, uid in enumerate(ordered_ids):
        value = mapping[int(uid)]
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        arr = np.asarray(value)
        if arr.shape != (EMBEDDING_DIM,) or arr.dtype != np.float32:
            raise ConversionError(
                f"{path}: embedding errato per utente {uid}: "
                f"shape={arr.shape}, dtype={arr.dtype}"
            )
        if not np.isfinite(arr).all():
            raise ConversionError(f"{path}: NaN/Inf nell'embedding dell'utente {uid}")
        matrix[i] = arr
    return matrix


def write_bundle(folder: Path, prefix: str, ordered_ids: list[str],
                 id_map: dict[str, int], graph_edges: set[tuple[str, str]],
                 features: np.ndarray, test_nodes: set[str], *, dry_run: bool) -> None:
    """Export a graph, node index, feature matrix and compatibility labels."""
    if dry_run:
        return
    folder.mkdir(parents=True, exist_ok=True)
    write_node_link(folder / f"{prefix}-G.json", ordered_ids, id_map, graph_edges, test_nodes)
    write_json(folder / f"{prefix}-id_map.json", id_map)
    write_npy(folder / f"{prefix}-feats.npy", features)
    # Legacy format placeholder; never use it as a supervised target.
    write_json(folder / f"{prefix}-class_map.json", {uid: 0 for uid in ordered_ids})


def bundle_hashes(folder: Path, prefix: str, *, transition: bool = False) -> dict[str, str]:
    """Fingerprint exactly the files produced by this conversion step."""
    names = [f"{prefix}-{suffix}" for suffix in
             ("G.json", "id_map.json", "feats.npy", "class_map.json")]
    if transition:
        names.extend(("positive_edges.edg", "metadata.json"))
    return {name: sha256(folder / name) for name in names}


def verify_report_if_available(path: Path | None) -> None:
    """An optional audit is supplementary, never a dependency on a past run."""
    if path is None:
        return
    if not path.is_file():
        raise ConversionError(f"Requested audit report not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    violations = data.get("violations")
    if violations:
        raise ConversionError(
            f"L'audit precedente presenta violazioni ({len(violations)}): {path}"
        )


def execute(args: argparse.Namespace) -> None:
    """Build the selected snapshot prefix and temporally isolated transitions."""
    sources, _all_posts, additions = collect_snapshots(args.dataset_root, args.through)
    del _all_posts
    embedding_manifest_path = args.embeddings_dir / "manifest.json"
    manifest_hash = sha256(embedding_manifest_path)
    embedding_manifest = check_manifest(sources, args.embeddings_dir)
    verify_report_if_available(args.audit_report)
    assert_available_output(args.output_dir, args.overwrite or args.dry_run)

    ordered_ids: list[str] = []
    id_map: dict[str, int] = {}
    prior_edges: set[tuple[str, str]] = set()
    prior_snapshot: str | None = None
    summary: dict[str, Any] = {
        "format": "graphsage-temporal-v1",
        "graph_directed": True,
        "edge_direction": "follower_to_followed",
        "node_id_type": "string_decimal",
        "id_map_policy": "append_only_across_snapshots",
        "feature_dim": EMBEDDING_DIM,
        "feature_scale": "raw_not_normalized",
        "class_map": "legacy_placeholder_all_zero_not_ground_truth",
        "time_semantics": "first_visible_in_snapshot_not_actual_follow_time",
        "embedding_manifest_sha256": manifest_hash,
        "encoder": embedding_manifest.get("encoder"),
        "snapshots": [],
        "transitions": [],
    }

    for source, fresh in zip(sources, additions):
        t = source["name"]
        new_ids = set(fresh["account_id"].astype(str)) - set(id_map)
        for uid in sorted(new_ids, key=int):
            id_map[uid] = len(ordered_ids)
            ordered_ids.append(uid)
        users = set(id_map)
        if len(users) != source["users"]:
            raise ConversionError(
                f"{t}: utenti nel mapping ({len(users)}) diversi dal cumulativo "
                f"({source['users']})"
            )
        edge_path = args.dataset_root / t / "social_network.edg"
        feature_path = args.embeddings_dir / f"user_features_{slug(t)}.pkl"
        source_hashes = {"edges": sha256(edge_path), "features": sha256(feature_path)}
        edges_info = read_edges(edge_path, users)
        current_edges = edges_info["edges"]
        if prior_edges - current_edges:
            raise ConversionError(f"{t}: trovati {len(prior_edges-current_edges)} archi scomparsi")
        X = vector_matrix(feature_path, ordered_ids)
        if source_hashes != {"edges": sha256(edge_path), "features": sha256(feature_path)}:
            raise ConversionError(f"{t}: input changed during conversion")
        if len(current_edges) != edges_info["edges_unique"]:
            raise AssertionError("Conteggio archi incoerente")

        snapshot_folder = args.output_dir / "snapshots" / slug(t)
        write_bundle(snapshot_folder, "graph", ordered_ids, id_map, current_edges, X, set(),
                     dry_run=args.dry_run)
        summary["snapshots"].append({
            "name": t, "nodes": len(ordered_ids), "edges": len(current_edges),
            "new_users": len(new_ids), "raw_edges": edges_info["raw_rows"],
            "duplicates": edges_info["duplicates"],
            "self_loop_rows": edges_info["self_loop_rows"],
            "graph_prefix": str((snapshot_folder / "graph").relative_to(args.output_dir)),
            "input_sha256": source_hashes,
            "output_sha256": bundle_hashes(snapshot_folder, "graph") if not args.dry_run else {},
        })
        print(f"[OK] GRAFO {t}: {len(ordered_ids):,} nodi, {len(current_edges):,} archi, "
              f"feats={X.shape}, nuovi={len(new_ids):,}")

        if prior_snapshot is not None:
            # Keep only historical edges in the arrival-time inference context.
            positive_edges = current_edges - prior_edges
            num_old_old = sum((a not in new_ids) and (b not in new_ids)
                              for a, b in positive_edges)
            if num_old_old:
                print(f"[ATTENZIONE] {t}: {num_old_old} archi old->old nel delta; "
                      "il protocollo cold-start dovra' gestirli separatamente")
            transition_folder = (args.output_dir / "transitions" /
                                 f"{slug(prior_snapshot)}__to__{slug(t)}")
            write_bundle(transition_folder, "inference", ordered_ids, id_map,
                         prior_edges, X, new_ids, dry_run=args.dry_run)
            if not args.dry_run:
                write_edge_list(transition_folder / "positive_edges.edg", positive_edges, id_map)
            n_new, n_old = len(new_ids), len(ordered_ids) - len(new_ids)
            candidate_count = 2 * n_old * n_new + n_new * (n_new - 1)
            stats = Counter()
            for a, b in positive_edges:
                a_new = a in new_ids
                b_new = b in new_ids
                stats[(a_new, b_new)] += 1
            metadata = {
                "training_snapshot": prior_snapshot,
                "test_snapshot": t,
                "train_edges_known": len(prior_edges),
                "inference_graph_edges": len(prior_edges),
                "inference_graph_nodes": len(ordered_ids),
                "test_new_nodes": len(new_ids),
                "future_positive_edges_separate": len(positive_edges),
                "new_edges_old_to_old": stats[(False, False)],
                "new_edges_old_to_new": stats[(False, True)],
                "new_edges_new_to_old": stats[(True, False)],
                "new_edges_new_to_new": stats[(True, True)],
                "candidate_pairs_involving_new_nodes": candidate_count,
                "strict_no_future_edge_in_inference_graph": True,
                "test_features": "all current snapshot text features; no future snapshots",
                "ground_truth_file": "positive_edges.edg",
                "note": "Coppie candidate NON enumerate; negative sampling ancora da implementare.",
            }
            if not args.dry_run:
                write_json(transition_folder / "metadata.json", metadata)
            # Keep metadata.json unchanged; provenance belongs to the conversion manifest.
            summary["transitions"].append({
                **metadata,
                "output_sha256": bundle_hashes(transition_folder, "inference", transition=True)
                if not args.dry_run else {},
            })
            print(f"    [OK] CONTESTO {prior_snapshot} -> {t}: "
                  f"{len(prior_edges):,} archi storici; "
                  f"{len(positive_edges):,} archi FUTURI riservati alla ground truth")

        prior_edges = current_edges
        prior_snapshot = t

    if sha256(embedding_manifest_path) != manifest_hash:
        raise ConversionError("Embedding manifest changed during conversion")
    if not args.dry_run:
        write_json(args.output_dir / "conversion_manifest.json", summary)
        print(f"\n[SALVATO] {args.output_dir / 'conversion_manifest.json'}")
        print("[COMPLETATO] Bundle GraphSAGE e contesti induttivi creati.")
    else:
        print("\n[COMPLETATO] DRY RUN: controllo riuscito; nessun file generato.")
    print("Nota: class_map e' un placeholder legacy. walks.txt e negative sampling "
          "NON sono ancora generati.")


def get_args() -> argparse.Namespace:
    """Parse conversion inputs, output location and overwrite policy."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", type=Path, default=ROOT / "dataset")
    p.add_argument("--embeddings-dir", type=Path, default=ROOT / "embeddings")
    p.add_argument("--audit-report", type=Path,
                   default=None, help="Optional audit report from the current dataset")
    p.add_argument("--output-dir", type=Path,
                   default=ROOT / "processed" / "graphsage_temporal")
    p.add_argument("--through", choices=SNAPSHOTS, default=SNAPSHOTS[-1])
    p.add_argument("--dry-run", action="store_true", help="Verifica senza scrivere output")
    p.add_argument("--overwrite", action="store_true",
                   help="Consente sovrascrittura dei soli output della conversione")
    return p.parse_args()


if __name__ == "__main__":
    try:
        execute(get_args())
    except (OSError, ValueError, TypeError, KeyError, pickle.UnpicklingError) as exc:
        print(f"\n[ERRORE CONVERSIONE] {exc}", file=sys.stderr)
        sys.exit(1)
