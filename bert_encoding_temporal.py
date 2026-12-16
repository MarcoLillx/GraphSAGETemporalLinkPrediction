#!/usr/bin/env python3
"""Generate cumulative text embeddings for the real temporal snapshots.

Each unique post is encoded once with frozen DistilBERT. Attention-mask mean
pooling yields 768-dimensional post vectors. User features are the mean of
all posts available up to the current snapshot, accumulated in float64 and
stored as float32. Future posts never contribute to earlier snapshots.

Input: dataset/<snapshot>/posts_current_snapshot.csv and posts_incremental.csv.
Output: embeddings/ with post/user dictionaries, resumable checkpoints and
an encoder provenance manifest. Original CSV files are never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SNAPSHOTS = ("2016-2021", "2022", "2023", "2024", "Jan-Jul 25", "Jul 25")
MODEL_NAME = "distilbert-base-cased"
EMBEDDING_DIM = 768
MAX_LENGTH = 512
POOLING = "last_hidden_state_attention_mask_mean"
SCRIPT_VERSION = 3
REQUIRED_COLUMNS = ("id", "content", "account_id", "timestamp")
ROOT = Path(__file__).resolve().parent


def atomic_pickle(path: Path, data: Any) -> None:
    """Write in the destination directory and replace only after a full flush."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".pkl", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_json(path: Path, data: dict) -> None:
    """Write a JSON manifest atomically in the destination directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_posts(path: Path) -> pd.DataFrame:
    """Read and validate canonical IDs, text and timestamps without losing precision."""
    if not path.is_file():
        raise FileNotFoundError(f"File mancante: {path}")
    # str prevents 18-digit post IDs from being silently converted to floats.
    df = pd.read_csv(path, dtype="string", usecols=list(REQUIRED_COLUMNS), low_memory=False)
    if df.empty:
        raise ValueError(f"CSV vuoto: {path}")
    for col in REQUIRED_COLUMNS:
        if df[col].isna().any():
            raise ValueError(f"{path}: valori mancanti in {col!r}")
        if df[col].str.strip().eq("").any():
            raise ValueError(f"{path}: valori vuoti in {col!r}")
    for col in ("id", "account_id"):
        if not df[col].str.fullmatch(r"[0-9]+").all():
            raise ValueError(f"{path}: {col!r} contiene ID non numerici")
        # Original professor's dict uses int keys. Canonical decimal text guards
        # against collision between, for example, '01' and '1'.
        if df[col].str.startswith("0").any():
            raise ValueError(f"{path}: {col!r} contiene ID con zeri iniziali; verificare prima")
    if not df["id"].is_unique:
        raise ValueError(f"{path}: ID dei post duplicati")
    try:
        pd.to_datetime(df["timestamp"], utc=True, errors="raise", format="mixed")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{path}: timestamp non validi") from exc
    return df


def data_fingerprint(df: pd.DataFrame) -> str:
    """SHA256 of the four fields that actually determine each embedding/owner.

    CSV order is deliberately retained: changing order also changes shard order.
    Metadata such as reactions or Unnamed: 0 is intentionally ignored.
    """
    digest = hashlib.sha256()
    for start in range(0, len(df), 3000):
        payload = df.iloc[start:start + 3000][list(REQUIRED_COLUMNS)].to_csv(
            index=False, header=False, lineterminator="\n"
        )
        digest.update(payload.encode("utf-8"))
    return digest.hexdigest()


def ensure_same(existing: pd.DataFrame, observed: pd.DataFrame, title: str) -> None:
    """Check that all existing IDs carry identical author/text/timestamp."""
    old = existing.set_index("id")
    new = observed.set_index("id")
    missing = old.index.difference(new.index)
    if len(missing):
        raise ValueError(f"{title}: {len(missing)} ID già esistenti sono scomparsi")
    common = new.loc[old.index, ["account_id", "content", "timestamp"]]
    changed = (common != old[["account_id", "content", "timestamp"]]).any(axis=1)
    if changed.any():
        examples = list(changed[changed].index[:3])
        raise ValueError(f"{title}: post esistenti modificati; ID di esempio: {examples}")


def collect_snapshots(dataset_root: Path, through: str) -> tuple[list[dict], pd.DataFrame, list[pd.DataFrame]]:
    """Validate a cumulative snapshot prefix and return each post exactly once."""
    selected = SNAPSHOTS[: SNAPSHOTS.index(through) + 1]
    metadata: list[dict] = []
    additions: list[pd.DataFrame] = []
    previous: pd.DataFrame | None = None

    for name in selected:
        folder = dataset_root / name
        current = read_posts(folder / "posts_current_snapshot.csv")
        incremental = read_posts(folder / "posts_incremental.csv")
        if previous is None:
            if set(current["id"]) != set(incremental["id"]):
                raise ValueError(f"{name}: nel primo snapshot i due CSV devono avere gli stessi post")
            ensure_same(current, incremental, f"{name}, CSV iniziali")
        else:
            ensure_same(previous, incremental, f"{name}, cumulativo")
            previous_ids = set(previous["id"])
            added = incremental.loc[~incremental["id"].isin(previous_ids)]
            if set(added["id"]) != set(current["id"]):
                raise ValueError(f"{name}: current_snapshot diverso dai nuovi post del cumulativo")
            ensure_same(current, added, f"{name}, nuovi post")

        metadata.append({
            "name": name,
            "current_rows": len(current),
            "incremental_rows": len(incremental),
            "users": int(incremental["account_id"].nunique()),
            "current_sha256": data_fingerprint(current),
            "incremental_sha256": data_fingerprint(incremental),
        })
        additions.append(current)
        previous = incremental
        print(f"[OK] {name}: {len(current):,} nuovi post, "
              f"{len(incremental):,} cumulativi, "
              f"{incremental['account_id'].nunique():,} utenti")

    assert previous is not None
    unique_new_posts = pd.concat(additions, ignore_index=True)
    if not unique_new_posts["id"].is_unique:
        raise ValueError("Post duplicati tra snapshot: controllare i CSV")
    if len(unique_new_posts) != len(previous):
        raise ValueError("Il conteggio dei post nuovi non coincide con il cumulativo finale")
    print(f"Totale post da codificare una sola volta: {len(unique_new_posts):,}")
    return metadata, unique_new_posts, additions


def check_metadata(path: Path, sources: list[dict], save_every: int, model_name: str,
                   max_length: int, batch_size: int, encoder: dict) -> dict:
    """Reject incompatible resume inputs before writing any new checkpoint."""
    target = {
        "script_version": SCRIPT_VERSION,
        "model": model_name,
        "embedding_dim": EMBEDDING_DIM,
        "max_length": max_length,
        "pooling": POOLING,
        "checkpoint_every": save_every,
        "batch_size": batch_size,
        "encoder": encoder,
        "encoder_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            old = json.load(f)
        for k, v in target.items():
            if old.get(k) != v:
                raise ValueError(
                    f"Checkpoint incompatibili: {k} differisce "
                    f"({old.get(k)!r} != {v!r}). Usa un'altra --output-dir."
                )
        old_sources = old.get("snapshots", [])
        if len(old_sources) > len(sources) or old_sources != sources[:len(old_sources)]:
            raise ValueError(
                "I CSV già associati ai checkpoint sono cambiati, oppure "
                "--through è stato ridotto. Non riutilizzare i checkpoint: "
                "usa una nuova --output-dir, senza mescolare dataset diversi."
            )
    else:
        output_dir = path.parent.parent
        if (output_dir / "post_embeddings.pkl").exists() or (output_dir / "manifest.json").exists() \
                or any(path.parent.glob("part_*.pkl")) \
                or any(output_dir.glob("user_features_*.pkl")):
            raise ValueError(
                "Output preesistente senza metadati dei checkpoint: "
                "scegli una nuova --output-dir per evitare mismatch."
            )
    result = {**target, "snapshots": sources}
    atomic_json(path, result)
    return result


def find_completed(checkpoint_dir: Path, expected_ids: list[int]) -> int:
    """Return the length of the contiguous, validated checkpoint prefix."""
    files = sorted(checkpoint_dir.glob("part_*.pkl"))
    position = 0
    for file in files:
        try:
            with file.open("rb") as f:
                obj = pickle.load(f)
            ids = obj["ids"]
            vectors = obj["vectors"]
            start = obj["start"]
        except (OSError, EOFError, KeyError, pickle.UnpicklingError) as exc:
            raise ValueError(f"Checkpoint non valido: {file}") from exc
        if not isinstance(start, int) or start != position:
            raise ValueError(f"Checkpoint con intervallo non contiguo: {file}")
        if not isinstance(ids, list) or not ids or ids != expected_ids[start:start + len(ids)]:
            raise ValueError(f"Checkpoint con ID diversi dal dataset: {file}")
        if not isinstance(vectors, np.ndarray) or vectors.shape != (len(ids), EMBEDDING_DIM) \
                or vectors.dtype != np.float32 or not np.isfinite(vectors).all():
            raise ValueError(f"Embedding incompleti o non validi in {file}")
        position += len(ids)
    return position


def resolve_revision(model_name: str, revision: str | None = None, *,
                     local_files_only: bool = False) -> str | None:
    """Resolve an optional Hub branch/tag to the commit used for both loaders.

    Local model directories have no Hub revision; their loaded weights and
    vocabulary are fingerprinted instead. No historical commit is required.
    """
    if Path(model_name).is_dir():
        if revision is not None:
            raise ValueError("--revision applies to Hub model IDs, not local directories")
        return None
    if revision is not None and re.fullmatch(r"[0-9a-f]{40}", revision):
        return revision

    from huggingface_hub import hf_hub_download

    config_path = Path(hf_hub_download(
        repo_id=model_name, filename="config.json", revision=revision,
        local_files_only=local_files_only,
    ))
    # Do not resolve symlinks: the snapshot directory identifies the commit.
    commit = config_path.parent.name
    if config_path.parent.parent.name != "snapshots" or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Cannot determine the Hub snapshot revision; provide a commit or local directory")
    return commit


def encoder_identity(tokenizer, model, device: str, model_name: str, revision: str | None,
                     max_length: int = MAX_LENGTH) -> dict:
    """Fingerprint loaded tensor values and tokenizer vocabulary, not model files.

    Keep the historical synthetic encoder's hash serialization unchanged.
    """
    import torch
    import transformers

    weights = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        weights.update(name.encode() + b"\0")
        array = tensor.detach().cpu().contiguous().numpy()
        weights.update(str((array.shape, array.dtype)).encode() + b"\0")
        weights.update(memoryview(array).cast("B"))
    vocabulary = (json.dumps(tokenizer.get_vocab(), indent=2, sort_keys=True,
                             ensure_ascii=False) + "\n").encode("utf-8")
    return {
        "model": model_name,
        "revision": revision,
        "resolved_revision": model._graphsage_resolved_revision,
        "weights_sha256": weights.hexdigest(),
        "tokenizer_vocab_sha256": hashlib.sha256(vocabulary).hexdigest(),
        "tokenizer_class": type(tokenizer).__name__,
        "special_tokens": tokenizer.special_tokens_map,
        "do_lower_case": getattr(tokenizer, "do_lower_case", None),
        "pooling": POOLING,
        "max_length": max_length,
        "embedding_dim": EMBEDDING_DIM,
        "device": device,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
    }


ENCODER_COMPATIBILITY_FIELDS = (
    "weights_sha256", "tokenizer_vocab_sha256", "tokenizer_class",
    "special_tokens", "do_lower_case", "pooling", "max_length", "embedding_dim",
)


def validate_encoder_identity(identity: dict) -> None:
    """Validate provenance metadata without requiring historical fingerprints."""
    if not isinstance(identity, dict):
        raise ValueError("Encoder metadata must be a JSON object")
    for key in ("weights_sha256", "tokenizer_vocab_sha256"):
        if not isinstance(identity.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", identity[key]):
            raise ValueError(f"Invalid encoder fingerprint: {key}")
    if any(key not in identity for key in ENCODER_COMPATIBILITY_FIELDS):
        raise ValueError("Incomplete encoder metadata")
    if (identity["embedding_dim"] != EMBEDDING_DIM or identity["pooling"] != POOLING
            or not isinstance(identity["max_length"], int)
            or not 1 <= identity["max_length"] <= MAX_LENGTH):
        raise ValueError("Unsupported encoder configuration")


def check_encoder_compatibility(actual: dict, expected: dict) -> None:
    """Compare loaded encoders, independently of aliases or execution devices."""
    validate_encoder_identity(actual)
    validate_encoder_identity(expected)
    for key in ENCODER_COMPATIBILITY_FIELDS:
        if actual[key] != expected[key]:
            raise ValueError(f"Encoder identity mismatch: {key}")


def read_encoder_identity(path: Path) -> dict:
    """Accept an encoder manifest or a real embedding manifest containing it."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Encoder manifest must be a JSON object")
    identity = data.get("encoder", data)
    validate_encoder_identity(identity)
    return identity


def load_encoder(model_name: str, device: str, *, revision: str | None = None,
                 local_files_only: bool = False):
    """Load the tokenizer and frozen encoder from the same model revision."""
    try:
        import torch
        from transformers import DistilBertModel, DistilBertTokenizer
    except ImportError as exc:
        raise RuntimeError("Installa: python -m pip install torch transformers") from exc
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA non disponibile in PyTorch: verifica l'ambiente attivo")
    print(f"Caricamento {model_name} su {device} (float32, eval mode)")
    resolved_revision = resolve_revision(model_name, revision, local_files_only=local_files_only)
    tokenizer = DistilBertTokenizer.from_pretrained(
        model_name, revision=resolved_revision, local_files_only=local_files_only)
    model = DistilBertModel.from_pretrained(
        model_name, revision=resolved_revision, local_files_only=local_files_only)
    if model.config.dim != EMBEDDING_DIM:
        raise ValueError(f"Dimensione modello inattesa: {model.config.dim}")
    actual_revision = getattr(model.config, "_commit_hash", None)
    if resolved_revision is not None and actual_revision not in (None, resolved_revision):
        raise ValueError("Loaded model revision differs from the resolved revision")
    model._graphsage_resolved_revision = resolved_revision
    model = model.to(device).eval()
    return tokenizer, model, device


def encode_chunk(texts: list[str], tokenizer, model, device: str,
                 batch_size: int, max_length: int) -> np.ndarray:
    """Encode text batches using attention-mask mean pooling in inference mode."""
    import torch
    vectors = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            sub = texts[i:i + batch_size]
            tok = tokenizer(sub, padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt")
            tok = {k: v.to(device) for k, v in tok.items()}
            output = model(**tok).last_hidden_state
            # Padding tokens must not contribute to the mean.
            mask = tok["attention_mask"].unsqueeze(-1).to(output.dtype)
            pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            vectors.append(pooled.cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(vectors, axis=0)


def write_post_embeddings(checkpoint_dir: Path, target: Path,
                          expected_ids: list[int]) -> dict[int, Any]:
    """Assemble validated shards into the legacy-compatible post dictionary."""
    import torch
    result: dict[int, Any] = {}
    count = 0
    for file in sorted(checkpoint_dir.glob("part_*.pkl")):
        with file.open("rb") as f:
            part = pickle.load(f)
        if part["start"] != count or part["ids"] != expected_ids[count:count + len(part["ids"])]:
            raise ValueError(f"Checkpoint non coerente durante l'assemblaggio: {file}")
        for post_id, vec in zip(part["ids"], part["vectors"]):
            # Store CPU torch tensors, compatible with the professor's output.
            result[post_id] = torch.from_numpy(vec.copy())
        count += len(part["ids"])
    if count != len(expected_ids):
        raise ValueError(f"Embedding mancanti: {count} di {len(expected_ids)}")
    atomic_pickle(target, result)
    print(f"[SALVATO] {target} ({len(result):,} embedding post)")
    return result


def write_user_features(additions: list[pd.DataFrame], post_embs: dict,
                        output_dir: Path) -> list[dict]:
    """Export cumulative user means without accessing later posts."""
    import torch
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    report = []
    for name, current in zip(SNAPSHOTS, additions):
        # Each post contributes once, in its own snapshot. No future texts.
        for row in current.itertuples(index=False):
            uid = int(row.account_id)
            post_id = int(row.id)
            vec = post_embs[post_id].numpy()
            if uid not in sums:
                sums[uid] = np.zeros(EMBEDDING_DIM, dtype=np.float64)
                counts[uid] = 0
            sums[uid] += vec
            counts[uid] += 1

        user_embs = {
            uid: torch.from_numpy((total / counts[uid]).astype(np.float32))
            for uid, total in sums.items()
        }
        safe_name = name.replace(" ", "_")
        path = output_dir / f"user_features_{safe_name}.pkl"
        atomic_pickle(path, user_embs)
        print(f"[SALVATO] {path} ({len(user_embs):,} utenti)")
        report.append({"snapshot": name, "users": len(user_embs), "file": path.name})
    return report


def run(args: argparse.Namespace) -> None:
    """Validate inputs or execute the resumable real-data encoding pipeline."""
    if args.batch_size < 1 or args.save_every < 1:
        raise ValueError("--batch-size e --save-every devono essere maggiori di zero")
    if not 1 <= args.max_length <= 512:
        raise ValueError("--max-length deve essere compreso tra 1 e 512 per DistilBERT")

    revision = args.revision
    if args.encoder_check:
        tokenizer, model, device = load_encoder(
            args.model_name, args.device, revision=revision,
            local_files_only=args.local_files_only)
        identity = encoder_identity(tokenizer, model, device, args.model_name,
                                    revision, args.max_length)
        print(json.dumps(identity, indent=2, ensure_ascii=False))
        validate_encoder_identity(identity)
        if args.reference_encoder_manifest is not None:
            check_encoder_compatibility(identity, read_encoder_identity(args.reference_encoder_manifest))
            print("[ENCODER MATCH] Compatible with the supplied reference manifest.")
        print("[ENCODER VERIFIED] Encoder identity recorded on stdout. "
              "No embeddings generated or project files written.")
        return

    sources, post_df, additions = collect_snapshots(args.dataset_root, args.through)
    if args.validate_only:
        print("Validazione completata; nessun embedding o file generato.")
        return

    output_dir: Path = args.output_dir
    checkpoint_dir = output_dir / "checkpoints"
    metadata_file = checkpoint_dir / "metadata.json"
    if metadata_file.exists():
        old = json.loads(metadata_file.read_text(encoding="utf-8"))
        if old.get("script_version") != SCRIPT_VERSION:
            raise ValueError("Historical checkpoints cannot be resumed with this encoder. "
                             "Use a fresh --output-dir; keep the original embeddings intact.")
    tokenizer, model, device = load_encoder(
        args.model_name, args.device, revision=revision,
        local_files_only=args.local_files_only)
    identity = encoder_identity(tokenizer, model, device, args.model_name,
                                revision, args.max_length)
    validate_encoder_identity(identity)
    if args.reference_encoder_manifest is not None:
        check_encoder_compatibility(identity, read_encoder_identity(args.reference_encoder_manifest))
    metadata = check_metadata(metadata_file, sources, args.save_every,
                              args.model_name, args.max_length, args.batch_size, identity)
    expected_ids = [int(x) for x in post_df["id"]]
    done = find_completed(checkpoint_dir, expected_ids)
    print(f"Ripresa: {done:,} / {len(expected_ids):,} post già codificati")

    if done < len(expected_ids):
        try:
            from tqdm.auto import tqdm
        except ImportError:
            tqdm = None
        iterator = range(done, len(expected_ids), args.save_every)
        if tqdm is not None:
            iterator = tqdm(iterator, desc="Checkpoint", unit="blocco")
        for start in iterator:
            end = min(start + args.save_every, len(expected_ids))
            texts = post_df["content"].iloc[start:end].astype(str).tolist()
            arr = encode_chunk(texts, tokenizer, model, device,
                               args.batch_size, args.max_length)
            if arr.shape != (end - start, EMBEDDING_DIM) or not np.isfinite(arr).all():
                raise ValueError(f"Embedding non validi nel blocco {start}:{end}")
            part = {"start": start, "ids": expected_ids[start:end], "vectors": arr}
            path = checkpoint_dir / f"part_{start:09d}_{end:09d}.pkl"
            atomic_pickle(path, part)
            print(f"[CHECKPOINT] {end:,} / {len(expected_ids):,}")
    else:
        print("Tutti i checkpoint sono già presenti: inferenza DistilBERT non necessaria")
    del model

    if find_completed(checkpoint_dir, expected_ids) != len(expected_ids):
        raise ValueError("Checkpoint incompleti: impossibile generare gli output finali")
    post_target = output_dir / "post_embeddings.pkl"
    post_embs = write_post_embeddings(checkpoint_dir, post_target, expected_ids)
    report = write_user_features(additions, post_embs, output_dir)
    atomic_json(output_dir / "manifest.json", {
        **metadata,
        "post_count": len(post_embs),
        "post_embeddings": post_target.name,
        "user_features": report,
        "checkpoint_directory": "checkpoints",
        "note": "Modello DistilBERT congelato; nessun dato sintetico incluso.",
    })
    print("\n[COMPLETATO] Tutti i dizionari generati correttamente.")
    print("I checkpoint vengono mantenuti per consentire eventuali riprese future.")


def parse_args(argv=None) -> argparse.Namespace:
    """Parse the encoding configuration and optional validation modes."""
    parser = argparse.ArgumentParser(description="Embedding temporali DistilBERT con checkpoint ripristinabili")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "embeddings")
    parser.add_argument("--through", choices=SNAPSHOTS, default=SNAPSHOTS[-1])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true", help="Non produce file e non carica il modello")
    mode.add_argument("--encoder-check", action="store_true",
                      help="Inspect encoder identity without reading datasets or writing outputs")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=1024, help="Post per checkpoint atomico")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--revision", default=None, help="Optional Hub branch, tag or commit")
    parser.add_argument("--reference-encoder-manifest", type=Path,
                        help="Optional encoder identity to compare with the loaded encoder")
    parser.add_argument("--local-files-only", action="store_true", help="Use the local model cache only")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        run(parse_args())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"\n[ERRORE] {exc}", file=sys.stderr)
        sys.exit(1)
