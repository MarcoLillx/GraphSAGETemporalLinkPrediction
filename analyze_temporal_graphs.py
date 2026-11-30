#!/usr/bin/env python3
"""Audit NON distruttivo dei sei grafi reali per GraphSAGE Temporal Link Prediction.

Input (root del progetto):
  dataset/<snapshot>/posts_current_snapshot.csv
  dataset/<snapshot>/posts_incremental.csv
  dataset/<snapshot>/social_network.edg   (source follower -> target followed)
  embeddings/manifest.json
  embeddings/user_features_<snapshot>.pkl

Output:
  reports/graph_audit/summary.csv
  reports/graph_audit/details.json

Non genera grafi per il training, non modifica .edg, CSV o embedding.
Richiede bert_encoding_temporal.py nella stessa cartella, per riutilizzare
ESATTAMENTE la validazione dei CSV usata nella generazione degli embedding.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from bert_encoding_temporal import ROOT, SNAPSHOTS, collect_snapshots


class AuditError(ValueError):
    """Errore dei dati che rende inaffidabile la costruzione del grafo."""


def first_examples(items: set[Any], limit: int = 5) -> list[Any]:
    """Esempi riproducibili, ordinati per ID numerici ove possibile."""
    def sort_key(x: Any) -> Any:
        if isinstance(x, tuple):
            return tuple(int(y) for y in x)
        return int(x)
    return sorted(items, key=sort_key)[:limit]


def read_edges(path: Path, users: set[str]) -> dict[str, Any]:
    """Legge una edge list orientata e calcola statistiche SENZA alterare i dati.

    Sono accettati spazi/tab come separatori. Ogni riga non vuota deve avere
    ESATTAMENTE due ID decimali canonici, senza intestazione o pesi.
    Gli archi duplicati e i self-loop vengono riportati e rimossi soltanto
    dalla rappresentazione in memoria usata per l'audit.
    """
    if not path.is_file():
        raise AuditError(f"File .edg mancante: {path}")

    pairs: set[tuple[str, str]] = set()
    n_raw = 0
    duplicates = 0
    self_loop_rows = 0
    first_unknown: list[tuple[str, str]] = []
    unknown_edge_rows = 0

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for lineno, line in enumerate(handle, 1):
            fields = line.strip().split()
            if not fields:
                continue
            if len(fields) != 2:
                raise AuditError(
                    f"{path}, riga {lineno}: attesi 2 ID, trovati {len(fields)}: "
                    f"{line.strip()[:120]!r}"
                )
            source, target = fields
            for endpoint in fields:
                if not endpoint.isascii() or not endpoint.isdecimal() or str(int(endpoint)) != endpoint:
                    raise AuditError(
                        f"{path}, riga {lineno}: ID non decimale canonico: {endpoint!r}"
                    )

            n_raw += 1
            if source not in users or target not in users:
                unknown_edge_rows += 1
                if len(first_unknown) < 5:
                    first_unknown.append((source, target))
            if source == target:
                self_loop_rows += 1
            if (source, target) in pairs:
                duplicates += 1
            pairs.add((source, target))

    if unknown_edge_rows:
        raise AuditError(
            f"{path}: {unknown_edge_rows:,} righe .edg hanno almeno un ID "
            f"assente da posts_incremental.csv. Esempi: {first_unknown}. "
            "Non aggiungo né elimino nodi automaticamente."
        )

    unique_loops = sum(a == b for a, b in pairs)
    clean_edges = {(a, b) for a, b in pairs if a != b}
    active = {node for pair in clean_edges for node in pair}
    in_degrees = Counter(target for _, target in clean_edges)
    out_degrees = Counter(source for source, _ in clean_edges)
    reciprocated_pairs = sum((b, a) in clean_edges for a, b in clean_edges) // 2

    return {
        "edges": clean_edges,
        "raw_rows": n_raw,
        "duplicates": duplicates,
        "self_loop_rows": self_loop_rows,
        "unique_self_loops": unique_loops,
        "unique_pairs_including_loops": len(pairs),
        "edges_unique": len(clean_edges),
        "users_in_edges": len(active),
        "isolated_users": len(users - active),
        "max_in_degree": max(in_degrees.values(), default=0),
        "max_out_degree": max(out_degrees.values(), default=0),
        "reciprocated_pairs": reciprocated_pairs,
    }


def check_features(embeddings_root: Path, name: str, users: set[str]) -> None:
    """Confronta tutti gli ID utente del grafo con le chiavi del .pkl.

    Formato/dimensioni/medie degli embedding sono già coperti da
    verify_embeddings.py; questo audit controlla la compatibilità della rete.
    """
    path = embeddings_root / f"user_features_{name.replace(' ', '_')}.pkl"
    if not path.is_file():
        raise AuditError(f"Dizionario delle feature mancante: {path}")
    # Caricare file pickle soltanto se creati localmente e attendibili.
    with path.open("rb") as handle:
        dictionary = pickle.load(handle)
    if not isinstance(dictionary, dict):
        raise AuditError(f"{path}: atteso dizionario Python, trovato {type(dictionary)}")
    if any(type(key) is not int for key in dictionary):
        raise AuditError(f"{path}: le chiavi devono essere ID utente interi Python")
    expected = {int(u) for u in users}
    actual = set(dictionary)
    if expected != actual:
        raise AuditError(
            f"{path}: chiavi utente non corrispondenti al CSV. "
            f"Mancanti: {len(expected-actual):,} "
            f"(es. {first_examples(expected-actual)}); "
            f"in eccesso: {len(actual-expected):,} "
            f"(es. {first_examples(actual-expected)})"
        )
    print(f"    [OK] Feature: {len(actual):,} ID utente corrispondenti")


def audit(args: argparse.Namespace) -> int:
    # Riusa gli stessi controlli su ID, post cumulativi e fingerprint della
    # pipeline che ha generato i dizionari; non carica alcun modello BERT.
    sources, combined_posts, additions = collect_snapshots(args.dataset_root, args.through)
    del combined_posts  # Non serve ricodificare o mantenere il testo dei post.

    if not args.skip_feature_check:
        manifest_path = args.embeddings_dir / "manifest.json"
        if not manifest_path.is_file():
            raise AuditError(f"Manifest degli embedding mancante: {manifest_path}")
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        # Il manifest è stato generato dopo l'ultimo snapshot completo.
        original_sources = manifest.get("snapshots")
        if not isinstance(original_sources, list) or original_sources[:len(sources)] != sources:
            raise AuditError(
                "manifest.json non corrisponde ai CSV selezionati: "
                "possibile mismatch tra versione del dataset e dizionari."
            )
        print("[OK] Fingerprint e manifest degli embedding coerenti con i CSV")

    previous_nodes: set[str] = set()
    previous_edges: set[tuple[str, str]] = set()
    cumulative_nodes: set[str] = set()
    summaries: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    violations: list[str] = []

    for source_meta, new_posts in zip(sources, additions):
        name = source_meta["name"]
        new_poster_ids = set(new_posts["account_id"].astype(str))
        cumulative_nodes.update(new_poster_ids)
        nodes = cumulative_nodes.copy()
        edg_path = args.dataset_root / name / "social_network.edg"
        stats = read_edges(edg_path, nodes)
        edges = stats.pop("edges")

        introduced_nodes = nodes - previous_nodes
        missing_nodes = previous_nodes - nodes
        new_edges = edges - previous_edges
        missing_edges = previous_edges - edges
        categories = Counter()
        for a, b in new_edges:
            if a in introduced_nodes and b in introduced_nodes:
                categories["new_to_new"] += 1
            elif a in introduced_nodes:
                categories["new_to_old"] += 1
            elif b in introduced_nodes:
                categories["old_to_new"] += 1
            else:
                categories["old_to_old"] += 1

        total_nodes = len(nodes)
        n_old = len(previous_nodes)
        n_new = len(introduced_nodes)
        # Coppie ordinate senza self-loop con ALMENO un nodo nuovo.
        candidates_involving_new = 2 * n_old * n_new + n_new * (n_new - 1)
        known_positive_involving_new = (
            categories["new_to_new"] + categories["new_to_old"] + categories["old_to_new"]
        )
        report_row: dict[str, Any] = {
            "snapshot": name,
            "new_posts": source_meta["current_rows"],
            "cumulative_posts": source_meta["incremental_rows"],
            "users": total_nodes,
            "new_users": n_new,
            "missing_users": len(missing_nodes),
            "edge_rows_raw": stats["raw_rows"],
            "duplicate_rows": stats["duplicates"],
            "self_loop_rows": stats["self_loop_rows"],
            "self_loop_unique": stats["unique_self_loops"],
            "edges_unique_directed_no_loops": stats["edges_unique"],
            "new_edges": len(new_edges),
            "disappeared_edges": len(missing_edges),
            "new_edges_old_to_old": categories["old_to_old"],
            "new_edges_old_to_new": categories["old_to_new"],
            "new_edges_new_to_old": categories["new_to_old"],
            "new_edges_new_to_new": categories["new_to_new"],
            "users_in_edges": stats["users_in_edges"],
            "isolated_users": stats["isolated_users"],
            "mean_in_degree": round(len(edges) / total_nodes, 6),
            "mean_out_degree": round(len(edges) / total_nodes, 6),
            "max_in_degree": stats["max_in_degree"],
            "max_out_degree": stats["max_out_degree"],
            "reciprocated_pairs": stats["reciprocated_pairs"],
            "candidate_pairs_involving_new_users": candidates_involving_new,
            "positive_pairs_involving_new_users": known_positive_involving_new,
        }
        summaries.append(report_row)
        details.append({
            "snapshot": name,
            "edg_file": str(edg_path),
            "summary": report_row,
            "examples_of_disappeared_nodes": first_examples(missing_nodes),
            "examples_of_disappeared_edges": [list(pair) for pair in first_examples(missing_edges)],
            "examples_of_new_edges_old_to_old": [
                list(pair) for pair in first_examples(
                    {(a, b) for a, b in new_edges if a not in introduced_nodes and b not in introduced_nodes}
                )
            ],
        })

        print(f"\n[{name}] {total_nodes:,} utenti; {len(edges):,} archi diretti unici senza self-loop")
        print(f"    Righe EDG={stats['raw_rows']:,}, duplicati={stats['duplicates']:,}, "
              f"self-loop (righe)={stats['self_loop_rows']:,}, isolati={stats['isolated_users']:,}")
        print(f"    Nuovi utenti={n_new:,}; nuovi archi={len(new_edges):,}; "
              f"archi scomparsi={len(missing_edges):,}")
        if previous_nodes:
            print("    Nuovi archi: "
                  f"vecchio→vecchio={categories['old_to_old']:,}, "
                  f"vecchio→nuovo={categories['old_to_new']:,}, "
                  f"nuovo→vecchio={categories['new_to_old']:,}, "
                  f"nuovo→nuovo={categories['new_to_new']:,}")
        if stats["duplicates"] or stats["self_loop_rows"]:
            print("    [INFO] Duplicati/self-loop rilevati: "
                  "non modificati nei file originali")

        if missing_nodes:
            violations.append(f"{name}: {len(missing_nodes):,} utenti precedenti scomparsi")
        if missing_edges:
            violations.append(
                f"{name}: {len(missing_edges):,} archi precedenti scomparsi "
                f"(es. {first_examples(missing_edges)})"
            )
        if categories["old_to_old"] and previous_nodes:
            # Non è vietato in assoluto, ma il target prevede solo nuovi nodi.
            print(f"    [ATTENZIONE] {categories['old_to_old']:,} archi nuovi tra utenti già presenti: "
                  "la policy di test sui soli nodi nuovi non li valuterà")

        if not args.skip_feature_check:
            check_features(args.embeddings_dir, name, nodes)

        previous_nodes = nodes
        previous_edges = edges

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.csv"
    details_path = args.output_dir / "details.json"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    with details_path.open("w", encoding="utf-8") as handle:
        json.dump({
            "directed": True,
            "edge_semantics": "follower -> followed",
            "time_semantics": "first observation in a snapshot, NOT actual follow timestamp",
            "edge_policy": "No disappearance is expected; duplicates and self loops excluded only in audit",
            "feature_check": not args.skip_feature_check,
            "snapshots": details,
            "violations": violations,
        }, handle, indent=2, ensure_ascii=False)

    print(f"\n[SALVATO] {summary_path}")
    print(f"[SALVATO] {details_path}")
    if violations:
        print("\n[ERRORE] Rilevate violazioni della natura cumulativa:", file=sys.stderr)
        for violation in violations:
            print(f"  - {violation}", file=sys.stderr)
        print("L'audit non ha modificato gli input; controllare i dati prima della conversione.")
        return 2
    print("\n[COMPLETATO] Audit dei grafi riuscito. Nessun input originale modificato.")
    print("IMPORTANTE: l'audit non costruisce i grafi di training/test e non usa archi futuri.")
    return 0


def cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analizza gli snapshot reali .edg e controlla la coerenza con CSV e feature."
    )
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset")
    parser.add_argument("--embeddings-dir", type=Path, default=ROOT / "embeddings")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "graph_audit")
    parser.add_argument("--through", choices=SNAPSHOTS, default=SNAPSHOTS[-1])
    parser.add_argument("--skip-feature-check", action="store_true",
                        help="Non carica manifest e dizionari; controlla soltanto CSV e reti")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        sys.exit(audit(cli_args()))
    except (OSError, AuditError, ValueError, KeyError, TypeError, pickle.UnpicklingError) as exc:
        print(f"\n[ERRORE AUDIT] {exc}", file=sys.stderr)
        sys.exit(1)
