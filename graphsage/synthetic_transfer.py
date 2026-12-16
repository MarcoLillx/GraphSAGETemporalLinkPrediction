"""Train a new, real-only T6 GraphSAGE model for synthetic network generation.

Reuses the exact snapshot_batch.train_snapshot objective. No evaluation on T6,
no synthetic features in training, no pseudo-labels and no generated links.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
from dataclasses import fields
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import snapshot_batch as sb
from .models import GraphBundle, DirectedGraphSAGELinkPredictor, PROJECT_ROOT, load_bundle
from .supervised_train import resolve_device, _model_fingerprint, _atomic_save, _atomic_json, _atomic_csv
from .utils import sha256

PROTOCOL = "real_T6_snapshot_transfer_v1"
TRAINING_PROTOCOL = "snapshot_only_batch_node_masking_v1"
SNAPSHOT = "Jul_25"
DEFAULT_DATA = PROJECT_ROOT / "processed" / "graphsage_temporal"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "synthetic_transfer" / "real_T6" / "training"
DEFAULT_FEATURES = PROJECT_ROOT / "embeddings" / "synthetic_snapshots"
DEFAULT_SYNTHETIC_DATA = PROJECT_ROOT / "dataset" / "synthetic_snapshots"
CHECKPOINT = "graphsage_synthetic_transfer.pt"


def read_json(path):
    """Read UTF-8 JSON, accepting a byte-order mark."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_code():
    """Record current source fingerprints; no historical version is required."""
    actual = sb.code_hashes()
    return {**actual, Path(__file__).name: sha256(Path(__file__))}


def verify_features(folder, raw_root, *, real_encoder_manifest=None):
    """Read-only check. No language-model inference or training."""
    import prepare_synthetic_features as prep
    manifest_path = folder / "manifest.json"
    manifest_hash = sha256(manifest_path)
    manifest = read_json(manifest_path)
    plan_path, assignment_path, encoder_path = (folder / f for f in
        ("admission_plan.json", "user_assignment.csv", "encoder_manifest.json"))
    plan, enc = read_json(plan_path), read_json(encoder_path)
    for key, path in (("assignment_sha256", assignment_path), ("plan_sha256", plan_path)):
        require(sha256(path) == manifest[key] == enc[key], f"{key} mismatch")
    require(sha256(encoder_path) == manifest["encoder_manifest_sha256"], "Encoder manifest mismatch")
    import bert_encoding_temporal as encoder
    encoder.validate_encoder_identity(enc)
    for key in ("script_sha256", "helper_sha256"):
        require(isinstance(enc.get(key), str) and len(enc[key]) == 64
                and all(c in "0123456789abcdef" for c in enc[key]),
                f"Invalid recorded source fingerprint: {key}")
    require(manifest.get("real_encoder_manifest_sha256") == enc.get("real_encoder_manifest_sha256"),
            "Real encoder provenance differs between feature manifests")
    if real_encoder_manifest is not None:
        reference_hash = sha256(real_encoder_manifest)
        encoder.check_encoder_compatibility(enc, encoder.read_encoder_identity(real_encoder_manifest))
        for metadata in (enc, manifest):
            recorded = metadata.get("real_encoder_manifest_sha256")
            require(recorded is None or recorded == reference_hash,
                    "Features refer to a different real encoder manifest")
        require(sha256(real_encoder_manifest) == reference_hash, "Real encoder manifest changed")
    require(manifest["protocol"] == plan["protocol"] == "synthetic_user_admission_v1"
            and manifest["features_standardized"] is False
            and manifest["graph_generated"] is False
            and manifest["encoded_posts"] == plan["total_posts"], "Unexpected feature protocol")
    batches, sources, users = prep.read_inputs(raw_root)
    indices, size = prep.assign(users)
    require(prep.make_plan(batches, sources, indices, size) == plan, "Raw TSVs or admission plan differ")
    require(prep.assignment_bytes(indices, size) == assignment_path.read_bytes(), "User assignment differs")
    cumulative_counts = np.zeros(len(users), dtype=np.int64)
    require(len(manifest["snapshots"]) == len(plan["snapshots"]) == 3, "Expected three snapshots")
    for i, batch in enumerate(batches):
        n = (i + 1) * size
        item = manifest["snapshots"][i]
        require({k: v for k, v in item.items() if k not in ("file", "sha256", "shape")} ==
                plan["snapshots"][i], "Snapshot metadata differs")
        name = f"synthetic_features_S{i+1}.npz"
        require(item["file"] == name and item["shape"] == [n, 768], "Unexpected snapshot file or dimensions")
        path = folder / name
        require(sha256(path) == item["sha256"], f"Feature hash mismatch: {name}")
        for uid, _, _ in batch:
            cumulative_counts[indices[uid]] += 1
        with np.load(path, allow_pickle=False) as data:
            require(set(data.files) == {"node_ids", "features", "post_counts"}, "Unexpected NPZ schema")
            x, ids, counts = data["features"], data["node_ids"], data["post_counts"]
            require(x.shape == (n, 768) and x.dtype == np.float32 and np.isfinite(x).all(),
                    f"Invalid feature matrix: {name}")
            require(np.array_equal(ids, np.array([f"synthetic:{j:05d}" for j in range(n)])),
                    f"Node order mismatch: {name}")
            require(counts.dtype == np.int64 and np.array_equal(counts, cumulative_counts[:n]),
                    f"Per-user post counts mismatch: {name}")
            require(np.all(counts > 0) and int(counts.sum()) == item["contributing_posts"],
                    f"Post coverage mismatch: {name}")
        print(f"[FEATURES VERIFIED] S{i+1}: {n:,} users; {int(counts.sum()):,} posts; finite float32; hashes and ID order match", flush=True)
    require(sha256(manifest_path) == manifest_hash, "Feature manifest changed during verification")
    print("[FEATURE AUDIT OK] No encoding, normalization or graph generation performed.", flush=True)
    return manifest


def config(training: sb.TrainingConfig = sb.TrainingConfig()):
    return dict(protocol=PROTOCOL, training_protocol=TRAINING_PROTOCOL,
                training_snapshot=SNAPSHOT, model_type="graphsage",
                **training.metadata(), optimizer="AdamW", evaluation_performed=False, synthetic_data_read=False,
                generated_edges_used=False, prior_T6_evaluation_known=True,
                intended_use="common frozen starting model for both synthetic generation scenarios")


def validate_history(history, n, edges, epochs, *, training=None, smoke=False):
    """Check the recorded masking and label balance for every optimizer update."""
    training = training if training is not None else sb.TrainingConfig(epochs=epochs)
    require(epochs == (1 if smoke else training.epochs), "Training budget mismatch")
    require(len(history) == epochs, "Wrong epoch count")
    for j, r in enumerate(history, 1):
        require(r["epoch"] == j and r["mask_seed"] == training.seed + 999 + j, "Unexpected epoch or mask seed")
        require(r["pseudo_new_nodes"] == min(n-1, max(1, round(training.mask_fraction*n))),
                "Wrong masked user count")
        require(r["context_edges"] >= 0 and r["masked_positive_edges"] > 0
                and r["context_edges"] + r["masked_positive_edges"] == edges, "Edge partition mismatch")
        expected = min(128, r["masked_positive_edges"]) if smoke else r["masked_positive_edges"]
        require(r["sampled_positives"] == expected
                and r["sampled_negatives"] == expected * training.negative_ratio, "Training label balance mismatch")
        require(math.isfinite(r["training_loss"]) and r["training_loss"] >= 0, "Invalid training loss")


def payload(model, scaler, initial, history, n, edges, real_hashes, code_hashes,
            *, training=sb.TrainingConfig()):
    require(scaler.examples == n, "Normalizer must be fitted on the real training rows only")
    final = _model_fingerprint(model)
    require(final != initial, "Model weights did not change")
    require(all(torch.isfinite(t).all().item() for t in model.state_dict().values()), "Non-finite model weights")
    require(scaler.mean.shape == scaler.std.shape == (768,) and
            torch.isfinite(scaler.mean).all().item() and torch.isfinite(scaler.std).all().item() and
            (scaler.std > 0).all().item(), "Invalid normalizer")
    meta = dict(**config(training), optimizer_updates=len(history), training_nodes=n, training_edges=edges,
                normalizer_rows=scaler.examples, initial_weights_sha256=initial,
                final_weights_sha256=final, training_input_sha256=real_hashes,
                code_sha256=code_hashes,
                environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                                 numpy=np.__version__, device=str(next(model.parameters()).device)))
    return meta, dict(**meta, model_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                      normalizer_mean=scaler.mean, normalizer_std=scaler.std)


def write_training(out, meta, ck, history):
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}; choose a new output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Stage all three files together; publish only after successful writes.
    with tempfile.TemporaryDirectory(prefix=".transfer_", dir=out.parent) as tmp:
        stage = Path(tmp) / "training"
        stage.mkdir()
        _atomic_save(stage / CHECKPOINT, ck)
        _atomic_csv(stage / "history.csv", list(history[0]), history)
        _atomic_json(stage / "training_manifest.json",
                     dict(**meta, checkpoint_sha256=sha256(stage / CHECKPOINT),
                          history_sha256=sha256(stage / "history.csv")))
        if out.exists():
            raise FileExistsError(f"Output appeared during save: {out}")
        stage.rename(out)


def read_history(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{k: float(v) if k == "training_loss" else int(v) for k, v in r.items()}
                for r in csv.DictReader(f)]


def verify_saved(out, expected, epochs=None):
    """Validate a checkpoint and its associated metadata and history."""
    manifest = read_json(out / "training_manifest.json")
    training = sb.TrainingConfig.from_checkpoint(manifest)
    require(epochs is None or epochs == training.epochs, "Unexpected training budget")
    epochs = training.epochs
    require(all(manifest.get(k) == v for k, v in config(training).items()),
            "Unexpected transfer training protocol")
    require(all(manifest.get(k) == v for k, v in expected.items()), "Unexpected saved training metadata")
    require(sha256(out / CHECKPOINT) == manifest["checkpoint_sha256"], "Checkpoint file hash mismatch")
    require(sha256(out / "history.csv") == manifest["history_sha256"], "History hash mismatch")
    ck = torch.load(out / CHECKPOINT, map_location="cpu", weights_only=True)
    require(all(ck.get(k) == v for k, v in manifest.items() if k not in ("checkpoint_sha256", "history_sha256")),
            "Checkpoint metadata and manifest disagree")
    require(ck["optimizer_updates"] == epochs and ck["normalizer_rows"] == ck["training_nodes"],
            "Unexpected update or normalization count")
    validate_history(
        read_history(out / "history.csv"),
        ck["training_nodes"],
        ck["training_edges"],
        epochs,
        training=training
    )
    model = DirectedGraphSAGELinkPredictor(**training.model_config())
    model.load_state_dict(ck["model_state_dict"], strict=True)
    require(_model_fingerprint(model) == manifest["final_weights_sha256"] != manifest["initial_weights_sha256"],
            "Saved weight fingerprint mismatch")
    require(all(torch.isfinite(t).all().item() for t in model.state_dict().values()), "Non-finite saved weights")
    mu, std = ck["normalizer_mean"], ck["normalizer_std"]
    require(mu.shape == std.shape == (768,) and torch.isfinite(mu).all().item()
            and torch.isfinite(std).all().item() and (std > 0).all().item(), "Invalid saved normalizer")
    return manifest


def load_real_snapshot(root):
    """Load the cumulative T6 graph and check its conversion hashes, when present."""
    folder = root / "snapshots" / SNAPSHOT
    real_hashes = sb.input_hashes(folder, "graph")
    conversion_path = root / "conversion_manifest.json"
    if conversion_path.exists():
        conversion = read_json(conversion_path)
        entries = [item for item in conversion["snapshots"]
                   if item["name"].replace(" ", "_") == SNAPSHOT]
        require(len(entries) == 1, "Conversion manifest does not describe T6")
        recorded = entries[0].get("output_sha256")
        if recorded is not None:
            require(all(recorded.get(name) == digest for name, digest in real_hashes.items()),
                    "T6 conversion fingerprint mismatch")
    else:
        entries = []
    bundle = load_bundle(folder, prefix="graph")
    require(not bundle.new_node_mask.any().item(), "Expected cumulative graph, not inference adjacency")
    if entries:
        require((bundle.num_nodes, bundle.num_edges) == (entries[0]["nodes"], entries[0]["edges"]),
                "T6 conversion counts differ from graph")
    require(sb.input_hashes(folder, "graph") == real_hashes, "T6 bundle changed while loading")
    return bundle, real_hashes


def verify_training(root, out):
    """Verify a saved run against its own graph, checkpoint, and history."""
    bundle, real_hashes = load_real_snapshot(root)
    return verify_saved(out, dict(training_nodes=bundle.num_nodes,
                                  training_edges=bundle.num_edges,
                                  training_input_sha256=real_hashes))


def run_training(root, out, device, smoke, *, training=sb.TrainingConfig()):
    code_hashes = verify_code()
    if not smoke and out.exists():
        raise FileExistsError(f"Output already exists: {out}; choose a new output directory")
    bundle, real_hashes = load_real_snapshot(root)
    n, edges = bundle.num_nodes, bundle.num_edges
    print(f"[TRANSFER TRAIN ONLY] T6: {n:,} real users; {edges:,} observed directed edges; no synthetic inputs", flush=True)
    model, scaler, initial, history = sb.train_snapshot(bundle, device, smoke=smoke, config=training)
    validate_history(history, n, edges, 1 if smoke else training.epochs, training=training, smoke=smoke)
    require(sb.input_hashes(root / "snapshots" / SNAPSHOT, "graph") == real_hashes
            and verify_code() == code_hashes, "Training inputs or code changed during execution")
    if smoke:
        print("[SMOKE OK] One masked training update (up to 128 positives); no output saved.", flush=True)
        return
    meta, ck = payload(model, scaler, initial, history, n, edges, real_hashes, code_hashes,
                       training=training)
    write_training(out, meta, ck, history)
    verify_saved(out, meta, training.epochs)
    print(f"[TRANSFER SAVED] {out}; verified checkpoint; no evaluation or graph generation.", flush=True)


def self_test():
    verify_code()
    n = 40
    ids = [str(i) for i in range(n)]
    x = torch.from_numpy(np.random.default_rng(77).normal(size=(n, 768)).astype(np.float32))
    edges = torch.tensor([(i, (i+j)%n) for i in range(n) for j in range(1, 11)],
                         dtype=torch.long).t().contiguous()
    bundle = GraphBundle(ids, {s:i for i, s in enumerate(ids)}, x, edges,
                         torch.zeros(n, dtype=torch.bool), Path("."), "graph")
    training = sb.TrainingConfig(seed=123, epochs=1, mask_fraction=0.3,
                                 hidden_dim=32, embedding_dim=16, decoder_hidden_dim=24,
                                 dropout=0.2, direction="undirected", negative_ratio=2)
    model, scaler, initial, history = sb.train_snapshot(bundle, torch.device("cpu"), config=training)
    require(history[0]["sampled_positives"] > 128, "Full one-epoch training was unexpectedly capped")
    validate_history(history, n, bundle.num_edges, 1, training=training)
    _, _, _, smoke_history = sb.train_snapshot(bundle, torch.device("cpu"), smoke=True, config=training)
    validate_history(smoke_history, n, bundle.num_edges, 1, training=training, smoke=True)
    require(smoke_history[0]["sampled_positives"] == 128, "Smoke sample cap not respected")
    meta, ck = payload(model, scaler, initial, history, n, bundle.num_edges, {}, verify_code(), training=training)
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "training"
        write_training(out, meta, ck, history)
        verify_saved(out, meta, 1)
        try:
            write_training(out, meta, ck, history)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Overwrite protection failed")
        with (out / "history.csv").open("a", encoding="utf-8") as f:
            f.write("\n")
        try:
            verify_saved(out, meta, 1)
        except ValueError as ex:
            if "History hash mismatch" not in str(ex):
                raise
        else:
            raise AssertionError("Tampered history accepted")
    print("[SELF-TEST OK] Training update, checkpoint reload, history integrity, overwrite protection; no project data read.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for flag in ("self-test", "verify-features", "smoke-test", "train", "verify-checkpoint"):
        modes.add_argument("--"+flag, action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--feature-dir", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--synthetic-data-dir", type=Path, default=DEFAULT_SYNTHETIC_DATA)
    parser.add_argument("--real-encoder-manifest", type=Path, help="Optional real encoder manifest for feature verification")
    for field in fields(sb.TrainingConfig):
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=None)
    args = parser.parse_args()
    overrides = {field.name: getattr(args, field.name) for field in fields(sb.TrainingConfig)
                 if getattr(args, field.name) is not None}
    if overrides and not (args.train or args.smoke_test):
        parser.error("Training overrides require --train or --smoke-test")
    if args.real_encoder_manifest is not None and not args.verify_features:
        parser.error("--real-encoder-manifest requires --verify-features")
    try:
        training = sb.TrainingConfig(**overrides)
    except ValueError as exc:
        parser.error(str(exc))
    if args.self_test:
        self_test()
    elif args.verify_features:
        verify_features(args.feature_dir, args.synthetic_data_dir, real_encoder_manifest=args.real_encoder_manifest)
    elif args.verify_checkpoint:
        manifest = verify_training(args.data_root, args.output_dir)
        print(f"[CHECKPOINT VERIFIED] T6 input hashes, configuration, weights, scaler and {manifest['epochs']} epochs.")
    else:
        run_training(args.data_root, args.output_dir, resolve_device(args.device), args.smoke_test, training=training)


if __name__ == "__main__":
    main()
