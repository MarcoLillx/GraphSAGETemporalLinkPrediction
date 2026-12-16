#!/usr/bin/env python3
"""Independently verify real temporal embedding dictionaries and manifests.

Check IDs, shape, dtype, finite values and cumulative user means against the
original CSV files. An optional spot-check recomputes a small sample of post
vectors using the recorded encoder identity when available.

This verifier reads artifacts without modifying or regenerating them.
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np

from bert_encoding_temporal import (
    EMBEDDING_DIM,
    POOLING,
    ROOT,
    SNAPSHOTS,
    collect_snapshots,
)


def require(condition: bool, message: str) -> None:
    """Raise a validation error when an embedding invariant fails."""
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict:
    """Load a JSON object and reject unexpected top-level types."""
    require(path.is_file(), f"File mancante: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    require(isinstance(data, dict), f"Formato JSON inatteso: {path}")
    return data


def read_pickle(path: Path) -> dict:
    """Load a trusted embedding dictionary."""
    require(path.is_file(), f"File mancante: {path}")
    # Only unpickle trusted, locally generated artifacts.
    with path.open("rb") as handle:
        obj = pickle.load(handle)
    require(isinstance(obj, dict), f"{path.name}: atteso dizionario Python")
    return obj


def check_keys(dct: dict, expected: set[int], label: str) -> None:
    """Require exact correspondence between integer IDs and CSV records."""
    require(all(type(key) is int for key in dct),
            f"{label}: tutte le chiavi devono essere interi Python (non stringhe)")
    actual = set(dct)
    if actual != expected:
        missing = sorted(expected - actual)[:5]
        excess = sorted(actual - expected)[:5]
        raise ValueError(
            f"{label}: chiavi non corrispondenti ai CSV. "
            f"Mancanti: {len(expected-actual)} (es. {missing}); "
            f"in eccesso: {len(actual-expected)} (es. {excess})"
        )


def vector_as_numpy(value: object, key: int, label: str) -> np.ndarray:
    """Validate one CPU embedding and expose its float32 NumPy values."""
    import torch

    if isinstance(value, torch.Tensor):
        require(value.device.type == "cpu",
                f"{label}: vettore {key} memorizzato su {value.device}, attesa CPU")
        require(not value.requires_grad,
                f"{label}: vettore {key} ha requires_grad=True")
        arr = value.detach().numpy()
    elif isinstance(value, np.ndarray):
        arr = value
    else:
        raise ValueError(f"{label}: tipo non valido per {key}: {type(value).__name__}")

    require(arr.shape == (EMBEDDING_DIM,),
            f"{label}: dimensione di {key} = {arr.shape}, attesa ({EMBEDDING_DIM},)")
    require(arr.dtype == np.float32,
            f"{label}: dtype di {key} = {arr.dtype}, atteso float32")
    require(bool(np.isfinite(arr).all()),
            f"{label}: NaN o infinito nell'embedding di {key}")
    return arr


def check_vectors(dct: dict, label: str) -> None:
    """Validate every embedding in a dictionary."""
    for key, value in dct.items():
        vector_as_numpy(value, key, label)


def verify_manifest(manifest: dict, sources: list[dict], output_dir: Path,
                    through: str) -> None:
    """Verify the dataset fingerprint and encoder metadata for the selected prefix."""
    require(manifest.get("snapshots") == sources,
            "manifest.json: fingerprint/metadata dei CSV diversi da quelli "
            "usati nella generazione. Verificare che il dataset non sia cambiato.")
    require(isinstance(manifest.get("model"), str) and bool(manifest["model"]),
            "manifest.json: missing model identifier")
    require(manifest.get("embedding_dim") == EMBEDDING_DIM,
            "manifest.json: dimensione embedding diversa da 768")
    require(manifest.get("pooling") == POOLING,
            "manifest.json: metodo di aggregazione token inatteso")
    require(isinstance(manifest.get("max_length"), int) and 1 <= manifest["max_length"] <= 512,
            "manifest.json: invalid max_length")
    require(manifest.get("post_embeddings") == "post_embeddings.pkl",
            "manifest.json: post_embeddings non corrisponde al file atteso")
    require(isinstance(manifest.get("user_features"), list),
            "manifest.json: manca l'elenco user_features")
    expected_entries = [
        {
            "snapshot": src["name"],
            "users": src["users"],
            "file": f"user_features_{src['name'].replace(' ', '_')}.pkl",
        }
        for src in sources
    ]
    require(manifest["user_features"] == expected_entries,
            "manifest.json: elenco dei file per snapshot non coerente")
    require(manifest.get("checkpoint_directory") == "checkpoints",
            "manifest.json: cartella checkpoint inattesa")
    cp_meta = read_json(output_dir / "checkpoints" / "metadata.json")
    require(cp_meta.get("snapshots") == sources,
            "checkpoints/metadata.json: fingerprint CSV non coerenti")
    for field in ("model", "embedding_dim", "pooling", "max_length", "script_version"):
        require(cp_meta.get(field) == manifest.get(field),
                f"Metadati incompatibili tra manifest e checkpoint: {field}")
    if manifest.get("script_version", 0) >= 3:
        from bert_encoding_temporal import validate_encoder_identity
        for field in ("batch_size", "encoder", "encoder_source_sha256", "checkpoint_every"):
            require(field in manifest and cp_meta.get(field) == manifest[field],
                    f"Encoder metadata mismatch: {field}")
        validate_encoder_identity(manifest["encoder"])
        for field in ("model", "max_length", "pooling", "embedding_dim"):
            require(manifest["encoder"].get(field) == manifest[field],
                    f"Encoder metadata mismatch: {field}")
    print(f"[OK] Manifest e fingerprint verificati ({through})")


def verify_user_averages(
    additions: list,
    posts: dict[int, object],
    sources: list[dict],
    output_dir: Path,
) -> None:
    """Independently reconstruct prefix-only user means for comparison."""
    # Recompute the same cumulative mean independently of the generator.
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    for src, new_posts in zip(sources, additions):
        name = src["name"]
        for post_id_text, account_id_text in new_posts[["id", "account_id"]].itertuples(
            index=False, name=None
        ):
            uid = int(account_id_text)
            pid = int(post_id_text)
            if uid not in sums:
                sums[uid] = np.zeros(EMBEDDING_DIM, dtype=np.float64)
                counts[uid] = 0
            # Post shape, dtype and finite values have already been checked.
            sums[uid] += vector_as_numpy(posts[pid], pid, "post_embeddings")
            counts[uid] += 1

        path = output_dir / f"user_features_{name.replace(' ', '_')}.pkl"
        users = read_pickle(path)
        check_keys(users, set(sums), path.name)
        require(len(users) == src["users"],
                f"{path.name}: numero utenti inatteso: {len(users)}")
        check_vectors(users, path.name)

        n_wrong = 0
        examples: list[str] = []
        for uid, total in sums.items():
            actual = vector_as_numpy(users[uid], uid, path.name)
            expected = (total / counts[uid]).astype(np.float32)
            if not np.allclose(actual, expected, rtol=1e-5, atol=1e-6):
                n_wrong += 1
                if len(examples) < 3:
                    max_diff = float(np.max(np.abs(actual - expected)))
                    examples.append(f"utente {uid}, max_diff={max_diff:.6g}")

        require(n_wrong == 0,
                f"{path.name}: {n_wrong} medie non corrispondono ai post dello "
                f"snapshot. Esempi: {'; '.join(examples)}")
        print(f"[OK] {name}: {len(users):,} utenti, 768 dimensioni, "
              f"valori finiti, medie corrette")
        del users
        gc.collect()


def spot_check_post_content(post_df, posts: dict, n: int, device: str,
                            manifest: dict, local_files_only: bool = False) -> None:
    """Re-encode a deterministic post sample and compare numerical values."""
    from bert_encoding_temporal import (encode_chunk, load_encoder, encoder_identity,
                                        check_encoder_compatibility)

    indices = sorted(random.Random(123).sample(range(len(post_df)), k=min(n, len(post_df))))
    texts = post_df.iloc[indices]["content"].astype(str).tolist()
    ids = [int(x) for x in post_df.iloc[indices]["id"]]
    recorded = manifest.get("encoder")
    model_name = manifest["model"]
    revision = (recorded.get("resolved_revision") or recorded.get("revision")) if recorded else None
    tokenizer, model, selected_device = load_encoder(
        model_name, device, revision=revision, local_files_only=local_files_only)
    actual = encoder_identity(tokenizer, model, selected_device, model_name,
                              revision, manifest["max_length"])
    if recorded:
        check_encoder_compatibility(actual, recorded)
    else:
        print("[NOTE] Historical manifest has no encoder identity; this is a numerical spot-check only.")
    calculated = encode_chunk(texts, tokenizer, model, selected_device,
                              batch_size=min(8, n), max_length=manifest["max_length"])
    mismatches = []
    for pid, candidate in zip(ids, calculated):
        cached = vector_as_numpy(posts[pid], pid, "post_embeddings")
        if not np.allclose(candidate, cached, rtol=1e-3, atol=5e-4):
            mismatches.append((pid, float(np.max(np.abs(candidate - cached)))))
    require(not mismatches,
            f"Spot-check DistilBERT: embedding non riproducibili: {mismatches[:5]}")
    print(f"[OK] Spot-check DistilBERT: {len(ids)} post ricodificati e confrontati")


def main(args: argparse.Namespace) -> None:
    """Validate saved post and user embeddings without writing files."""
    sources, post_df, additions = collect_snapshots(args.dataset_root, args.through)
    out = args.output_dir
    manifest = read_json(out / "manifest.json")
    verify_manifest(manifest, sources, out, args.through)

    expected_post_ids = {int(pid) for pid in post_df["id"]}
    require(manifest.get("post_count") == len(expected_post_ids),
            "manifest.json: numero di post non coerente")
    posts = read_pickle(out / "post_embeddings.pkl")
    check_keys(posts, expected_post_ids, "post_embeddings.pkl")
    check_vectors(posts, "post_embeddings.pkl")
    print(f"[OK] post_embeddings.pkl: {len(posts):,} post, "
          f"768 dimensioni, float32, nessun NaN/Inf")

    verify_user_averages(additions, posts, sources, out)
    if args.spot_check:
        spot_check_post_content(post_df, posts, args.spot_check, args.device, manifest, args.local_files_only)
    print("\n[VERIFICA COMPLETATA] I dizionari corrispondono ai CSV e alle medie temporali.")
    if not args.spot_check:
        print("Nota: non e' stata ricontrollata l'inferenza DistilBERT sui testi. "
              "Per farlo: --spot-check 8 --device cuda")
    print("Nessun file originale e' stato modificato.")


def cli_args() -> argparse.Namespace:
    """Parse artifact paths and optional inference spot-check settings."""
    parser = argparse.ArgumentParser(description="Verifica gli embedding del progetto GraphSAGE temporale")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "embeddings")
    parser.add_argument("--through", choices=SNAPSHOTS, default=SNAPSHOTS[-1])
    parser.add_argument("--spot-check", type=int, default=0,
                        help="Numero di post da ricodificare con DistilBERT (opzionale)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--local-files-only", action="store_true", help="Use the local model cache only")
    args = parser.parse_args()
    if args.spot_check < 0:
        parser.error("--spot-check deve essere >= 0")
    return args


if __name__ == "__main__":
    try:
        main(cli_args())
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"\n[ERRORE DI VERIFICA] {exc}", file=sys.stderr)
        sys.exit(1)
