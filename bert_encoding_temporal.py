"""DistilBERT per il dataset reale incrementale (adattato da bert_encoding.py).

Eseguire dalla radice del progetto oppure specificare --dataset-dir.
Non usa né modifica i dati sintetici o i CSV originali.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
SNAPSHOTS = ("2016-2021", "2022", "2023", "2024", "Jan-Jul 25", "Jul 25")
MODEL_NAME = "distilbert-base-cased"
DIM = 768
MAX_LENGTH = 512
COLUMNS = ["id", "account_id", "content", "timestamp"]
COMPARE = ["account_id", "content", "timestamp"]


def read_posts(path: Path) -> pd.DataFrame:
    """Legge gli ID senza conversioni floating point e preserva il testo."""
    if not path.is_file():
        raise ValueError(f"File mancante: {path}")
    df = pd.read_csv(path, usecols=COLUMNS, dtype="string", keep_default_na=False)
    for col in ("id", "account_id"):
        # I CSV reali hanno ID numerici canonici. Non correggerli silenziosamente.
        valid = df[col].str.fullmatch(r"0|[1-9][0-9]*", na=False)
        if not valid.all():
            raise ValueError(f"{path}: {(~valid).sum()} ID non validi in {col}")
    if df["id"].duplicated().any():
        raise ValueError(f"{path}: ID post duplicati")
    if df["content"].str.strip().eq("").any():
        raise ValueError(f"{path}: contenuti vuoti; correggere prima di generare le feature")
    # pandas >= 2.0: gestisce timestamp ISO anche con precisioni frazionarie diverse.
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed", utc=True, errors="raise")
    if df["timestamp"].isna().any():
        raise ValueError(f"{path}: timestamp mancanti")
    return df.set_index("id")


def assert_same_posts(reference: pd.DataFrame, subset: pd.DataFrame, label: str) -> None:
    missing = subset.index.difference(reference.index)
    if len(missing):
        raise ValueError(f"{label}: {len(missing)} ID non presenti nel cumulativo; esempio {missing[0]}")
    equal = reference.loc[subset.index, COMPARE].eq(subset[COMPARE]).all(axis=1)
    if not equal.all():
        raise ValueError(f"{label}: contenuto, autore o timestamp discordante per {(~equal).sum()} post; esempio {equal.index[~equal][0]}")


def load_snapshots(dataset_dir: Path, names: tuple[str, ...]):
    """Controlla l'incrementalità e conserva soltanto le associazioni post/utente per snapshot."""
    previous = None
    memberships = {}
    stats = []
    for name in names:
        folder = dataset_dir / name
        inc = read_posts(folder / "posts_incremental.csv")
        current = read_posts(folder / "posts_current_snapshot.csv")
        if inc.empty:
            raise ValueError(f"{name}: snapshot cumulativo vuoto")
        assert_same_posts(inc, current, f"{name}: current vs incremental")
        if previous is None:
            expected = inc.index
        else:
            assert_same_posts(inc, previous, f"{name}: preservazione dello storico")
            expected = inc.index.difference(previous.index)
            if not current.empty and current["timestamp"].min() < previous["timestamp"].max():
                raise ValueError(f"{name}: i timestamp dei nuovi post precedono la fine dello snapshot precedente")
        missing = expected.difference(current.index)
        extra = current.index.difference(expected)
        if len(missing) or len(extra):
            raise ValueError(f"{name}: current non coincide con i nuovi post del cumulativo (mancanti={len(missing)}, extra={len(extra)})")
        memberships[name] = inc["account_id"].copy()
        info = {"snapshot": name, "posts_current": len(current), "posts_incremental": len(inc),
                "users_incremental": int(inc["account_id"].nunique()),
                "timestamp_min": inc["timestamp"].min().isoformat(),
                "timestamp_max": inc["timestamp"].max().isoformat(),
                "dataset_sha256": dataset_fingerprint(inc)}
        stats.append(info)
        print(f"[OK] {name}: {len(current):,} nuovi post, {len(inc):,} cumulativi, {info['users_incremental']:,} utenti", flush=True)
        previous = inc
    return previous, memberships, stats


def dataset_fingerprint(posts: pd.DataFrame) -> str:
    """Impronta dei dati effettivamente usati, indipendente dall'ordine delle righe."""
    digest = hashlib.sha256()
    ordered = posts.sort_index()
    for pid, row in zip(ordered.index, ordered.itertuples(index=False)):
        record = [pid, row.account_id, row.content, row.timestamp.isoformat()]
        digest.update(json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")
    return digest.hexdigest()


def main(posts: pd.DataFrame, batch_size: int, device_name: str, revision: str | None = None):
    """Una sola inferenza per post; restituisce {int(post_id): CPU Tensor(768)}."""
    import torch
    import transformers
    from transformers import DistilBertTokenizer, DistilBertModel
    from tqdm import tqdm

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_name == "auto" else device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA richiesta ma non disponibile")
    kwargs = {"revision": revision} if revision else {}
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME, **kwargs)
    model = DistilBertModel.from_pretrained(MODEL_NAME, **kwargs).to(device)
    model.eval()
    if model.config.dim != DIM:
        raise ValueError(f"Dimensione inattesa del modello: {model.config.dim}")
    post_ids = [int(pid) for pid in posts.index]
    content = posts["content"].tolist()
    result = {}
    print(f"DistilBERT su {device}; batch_size={batch_size}", flush=True)
    with torch.inference_mode():
        for start in tqdm(range(0, len(post_ids), batch_size), desc="Embedding post"):
            encoded = tokenizer(content[start:start + batch_size], return_tensors="pt",
                                padding=True, truncation=True, max_length=MAX_LENGTH)
            encoded = {key: val.to(device) for key, val in encoded.items()}
            hidden = model(**encoded).last_hidden_state
            # Stessa media del professore: include i token speciali, esclude solo il padding.
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = ((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).to(device="cpu", dtype=torch.float32)
            if pooled.shape != (len(post_ids[start:start + batch_size]), DIM) or not torch.isfinite(pooled).all().item():
                raise ValueError(f"Embedding non validi nel batch che inizia alla riga {start}")
            for pid, vector in zip(post_ids[start:start + batch_size], pooled):
                result[pid] = vector.clone()  # storage indipendente per ogni tensore
    if set(result) != set(post_ids):
        raise ValueError("Copertura del dizionario post non esatta")
    return result, {"model": MODEL_NAME, "revision_requested": revision,
                    "revision_resolved": getattr(model.config, "_commit_hash", None),
                    "dimension": DIM, "max_length": MAX_LENGTH, "pooling": "mean_without_padding",
                    "normalized": False, "device": str(device), "batch_size": batch_size,
                    "torch_version": str(torch.__version__), "transformers_version": transformers.__version__,
                    "pandas_version": pd.__version__}


def aggregate_embeddings(embs_dict, membership: pd.Series):
    """Media dei soli post cumulativi dello snapshot: {int(user_id): Tensor(768)}."""
    import torch
    from tqdm import tqdm

    grouped = membership.groupby(membership, sort=False)
    result = {}
    for user_id, user_posts in tqdm(grouped, total=membership.nunique(), desc="Embedding utenti"):
        # Non usare mai tutti i post del dizionario: solo gli ID nello snapshot corrente.
        vectors = [embs_dict[int(pid)] for pid in user_posts.index]
        vector = torch.stack(vectors).mean(dim=0)
        if vector.shape != (DIM,) or not torch.isfinite(vector).all().item():
            raise ValueError(f"Feature non valida per utente {user_id}")
        result[int(user_id)] = vector
    if set(result) != {int(uid) for uid in membership.unique()}:
        raise ValueError("Copertura del dizionario utenti non esatta")
    return result


def save_pickle(data, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(path)


def run(args):
    names = SNAPSHOTS[:SNAPSHOTS.index(args.through) + 1]
    posts, memberships, stats = load_snapshots(args.dataset_dir.resolve(), names)
    print(f"Totale post da codificare una sola volta: {len(posts):,}", flush=True)
    if args.validate_only:
        print("Validazione completata; nessun embedding o file generato.")
        return
    output = args.output_dir.resolve()
    # Evita di mescolare output di dataset/versioni diverse, anche dopo run interrotte.
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Cartella output non vuota: {output}. Scegli una nuova --output-dir (o archivia i risultati precedenti).")
    post_embeddings, model_info = main(posts, args.batch_size, args.device, args.revision)
    output.mkdir(parents=True, exist_ok=True)
    save_pickle(post_embeddings, output / "post_embeddings.pkl")
    for info in stats:
        name = info["snapshot"]
        print(f"Aggregazione {name}", flush=True)
        user_features = aggregate_embeddings(post_embeddings, memberships[name])
        filename = f"user_features_{name.replace(' ', '_')}.pkl"
        save_pickle(user_features, output / filename)
        info["user_features_file"] = filename
        info["users_encoded"] = len(user_features)
        del user_features
    manifest = {"dataset_dir": str(args.dataset_dir.resolve()), "through": args.through,
                "post_count": len(post_embeddings), "post_embeddings_file": "post_embeddings.pkl",
                "dataset_sha256": stats[-1]["dataset_sha256"], "encoder": model_info, "snapshots": stats}
    # Il manifest viene scritto per ultimo: indica che tutti gli output sono stati completati.
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Completato. Output: {output}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "embeddings")
    parser.add_argument("--through", choices=SNAPSHOTS, default=SNAPSHOTS[-1], help="Ultimo snapshot da includere (partendo dal primo).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--revision", default=None, help="Revision del modello Hugging Face, opzionale per riproducibilità.")
    parser.add_argument("--validate-only", action="store_true", help="Controlla i CSV senza caricare DistilBERT o scrivere output.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size deve essere positivo")
    return args


if __name__ == "__main__":
    try:
        run(parse_args())
    except (ValueError, KeyError, OSError) as exc:
        print(f"ERRORE: {exc}", file=sys.stderr)
        sys.exit(1)
