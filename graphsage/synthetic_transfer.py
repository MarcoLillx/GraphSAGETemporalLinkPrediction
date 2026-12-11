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
NODES, EDGES = 27002, 820909
EXPECTED_REAL_HASHES = {'graph-G.json': 'd6a7fef0550f71493518bcc9e8e7d28546b45c7e748a38f45092ef70b6ef2ee7',
 'graph-feats.npy': 'a18c25bfd8ddc02b38f58e5e6cf098a471c36115c0470de2ff937a8f9a03cd02',
 'graph-id_map.json': '1125838563f99cff829fa7a1e9ff35ad1d47b7490caea018563273a3a8ee3037'}
EXPECTED_CODE_HASHES = {'aggregators.py': '626547fb36898d0fa4ea5a1afb52673966e80573a62b82a93d99cd706b383bb3',
 'metrics.py': 'c02e33ba0ea4e5bf84bce509e7523f4bd47305882a392cfa56454fc1c56e347c',
 'minibatch.py': '8a397448716c0290fee69cbc073533f04ca25a5cb6a62e214a084ca242644f94',
 'models.py': '07bda76c76cc1cccb8b2c13b3494536ad9c984277df4a15ce06d21597e44f5b2',
 'prediction.py': '4f60746d6303efd183ad124cfe88e9a7fe0a857232fb450e02370b106965fb5f',
 'snapshot_batch.py': '333cec7f924b7156c23222b8d76e2ad2c7208dfdf035e722f2d3b64f75c68b7d',
 'supervised_train.py': 'f2b1f2bc4aa65c8a8c0e413878810ab59e70bf95a161a91a50138ab68ee8ba59',
 'utils.py': 'd44c10fc2bb54a0f7040a3901c1066c175eec36ade16cd30f5195f46d12f1ec9'}
EXPECTED_FEATURE_MANIFEST = "5439382ce66bf61dcd5bc5b6ecd6cf066c51281bfc54651dca3ecb8456d6249a"
DEFAULT_DATA = PROJECT_ROOT / "processed" / "graphsage_temporal"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "synthetic_transfer" / "real_T6" / "training"
DEFAULT_FEATURES = PROJECT_ROOT / "embeddings" / "synthetic_snapshots"
DEFAULT_SYNTHETIC_DATA = PROJECT_ROOT / "dataset" / "synthetic_snapshots"
CHECKPOINT = "graphsage_synthetic_transfer.pt"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_code():
    actual = sb.code_hashes()
    require(actual == EXPECTED_CODE_HASHES, "Batch code fingerprints differ from the completed Stage 5 experiment; review before proceeding")
    return {**actual, Path(__file__).name: sha256(Path(__file__))}


def verify_features(folder, raw_root):
    """Read-only check. No language-model inference or training."""
    import prepare_synthetic_features as prep
    manifest_path = folder / "manifest.json"
    require(sha256(manifest_path) == EXPECTED_FEATURE_MANIFEST,
            "Feature manifest differs from the completed Step 21.1 run")
    manifest = read_json(manifest_path)
    plan_path, assignment_path, encoder_path = (folder / f for f in
        ("admission_plan.json", "user_assignment.csv", "encoder_manifest.json"))
    plan, enc = read_json(plan_path), read_json(encoder_path)
    for key, path in (("assignment_sha256", assignment_path), ("plan_sha256", plan_path)):
        require(sha256(path) == manifest[key] == enc[key], f"{key} mismatch")
    require(sha256(encoder_path) == manifest["encoder_manifest_sha256"], "Encoder manifest mismatch")
    require(sha256(Path(prep.__file__)) == enc["script_sha256"], "Feature preparation code changed")
    require(sha256(PROJECT_ROOT / "bert_encoding_temporal.py") == enc["helper_sha256"], "Text encoder helper changed")
    require(manifest["protocol"] == plan["protocol"] == "synthetic_user_admission_v1"
            and manifest["features_standardized"] is False
            and manifest["graph_generated"] is False
            and manifest["encoded_posts"] == 103531, "Unexpected feature protocol")
    require(enc["model"] == "distilbert-base-cased" and enc["embedding_dim"] == 768
            and enc["max_length"] == 512
            and enc["pooling"] == "last_hidden_state_attention_mask_mean", "Unexpected encoder configuration")
    batches, sources, users = prep.read_inputs(raw_root)
    indices, size = prep.assign(users)
    require(len(users) == 9900 and size == 3300, "Unexpected user assignment size")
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
    print("[FEATURE AUDIT OK] No encoding, normalization or graph generation performed.", flush=True)


def config():
    return dict(protocol=PROTOCOL, training_protocol=TRAINING_PROTOCOL,
                training_snapshot=SNAPSHOT, model_type="graphsage",
                model_config=dict(sb.CONFIG), seed=sb.SEED, epochs=sb.EPOCHS,
                mask_fraction=sb.MASK_FRACTION, optimizer="AdamW", lr=0.001,
                weight_decay=0.0001, clip_grad=1.0, training_chunk=sb.TRAIN_CHUNK,
                negative_ratio=1, evaluation_performed=False, synthetic_data_read=False,
                generated_edges_used=False, prior_T6_evaluation_known=True,
                intended_use="common frozen starting model for both synthetic generation scenarios")


def validate_history(history, n, edges, epochs):
    require(len(history) == epochs, "Wrong epoch count")
    for j, r in enumerate(history, 1):
        require(r["epoch"] == j and r["mask_seed"] == sb.SEED + 999 + j, "Unexpected epoch or mask seed")
        require(r["pseudo_new_nodes"] == min(n-1, max(1, round(sb.MASK_FRACTION*n))),
                "Wrong masked user count")
        require(r["context_edges"] + r["masked_positive_edges"] == edges, "Edge partition mismatch")
        expected = r["masked_positive_edges"] if epochs > 1 else min(128, r["masked_positive_edges"])
        require(r["sampled_positives"] == r["sampled_negatives"] == expected, "Training label balance mismatch")
        require(math.isfinite(r["training_loss"]) and r["training_loss"] >= 0, "Invalid training loss")


def payload(model, scaler, initial, history, n, edges, real_hashes, code_hashes):
    require(scaler.examples == n, "Normalizer must be fitted on the real training rows only")
    final = _model_fingerprint(model)
    require(final != initial, "Model weights did not change")
    require(all(torch.isfinite(t).all().item() for t in model.state_dict().values()), "Non-finite model weights")
    require(scaler.mean.shape == scaler.std.shape == (768,) and
            torch.isfinite(scaler.mean).all().item() and torch.isfinite(scaler.std).all().item() and
            (scaler.std > 0).all().item(), "Invalid normalizer")
    meta = dict(**config(), optimizer_updates=len(history), training_nodes=n, training_edges=edges,
                normalizer_rows=scaler.examples, initial_weights_sha256=initial,
                final_weights_sha256=final, training_input_sha256=real_hashes,
                code_sha256=code_hashes,
                environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                                 numpy=np.__version__, device=str(next(model.parameters()).device)))
    return meta, dict(**meta, model_state_dict={k: v.detach().cpu() for k,v in model.state_dict().items()},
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
        return [{k: float(v) if k == "training_loss" else int(v) for k,v in r.items()}
                for r in csv.DictReader(f)]


def verify_saved(out, expected, epochs):
    manifest = read_json(out / "training_manifest.json")
    require(all(manifest.get(k) == v for k,v in expected.items()), "Unexpected saved training metadata")
    require(sha256(out / CHECKPOINT) == manifest["checkpoint_sha256"], "Checkpoint file hash mismatch")
    require(sha256(out / "history.csv") == manifest["history_sha256"], "History hash mismatch")
    ck = torch.load(out / CHECKPOINT, map_location="cpu", weights_only=True)
    require(all(ck.get(k) == v for k,v in manifest.items() if k not in ("checkpoint_sha256", "history_sha256")),
            "Checkpoint metadata and manifest disagree")
    require(ck["optimizer_updates"] == epochs and ck["normalizer_rows"] == ck["training_nodes"],
            "Unexpected update or normalization count")
    validate_history(read_history(out / "history.csv"), ck["training_nodes"], ck["training_edges"], epochs)
    model = DirectedGraphSAGELinkPredictor(**sb.CONFIG)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    require(_model_fingerprint(model) == manifest["final_weights_sha256"] != manifest["initial_weights_sha256"],
            "Saved weight fingerprint mismatch")
    require(all(torch.isfinite(t).all().item() for t in model.state_dict().values()), "Non-finite saved weights")
    mu, std = ck["normalizer_mean"], ck["normalizer_std"]
    require(mu.shape == std.shape == (768,) and torch.isfinite(mu).all().item()
            and torch.isfinite(std).all().item() and (std > 0).all().item(), "Invalid saved normalizer")
    return manifest


def run_training(root, out, device, smoke):
    code_hashes = verify_code()
    if not smoke and out.exists():
        raise FileExistsError(f"Output already exists: {out}; choose a new output directory")
    folder = root / "snapshots" / SNAPSHOT
    real_hashes = sb.input_hashes(folder, "graph")
    require(real_hashes == EXPECTED_REAL_HASHES, "T6 inputs differ from the observed arrival graph of Stage 5")
    bundle = load_bundle(folder, prefix="graph")
    require((bundle.num_nodes, bundle.num_edges) == (NODES, EDGES), "Unexpected T6 graph size")
    require(not bundle.new_node_mask.any().item(), "Expected cumulative graph, not inference adjacency")
    print(f"[TRANSFER TRAIN ONLY] T6: {NODES:,} real users; {EDGES:,} observed directed edges; no synthetic inputs", flush=True)
    model, scaler, initial, history = sb.train_snapshot(bundle, device, smoke=smoke)
    validate_history(history, NODES, EDGES, 1 if smoke else sb.EPOCHS)
    meta, ck = payload(model, scaler, initial, history, NODES, EDGES, real_hashes, code_hashes)
    require(sb.input_hashes(folder, "graph") == real_hashes and verify_code() == code_hashes,
            "Training inputs or code changed during execution")
    if smoke:
        print("[SMOKE OK] One masked training update (up to 128 positives); no output saved.", flush=True)
        return
    write_training(out, meta, ck, history)
    verify_saved(out, meta, sb.EPOCHS)
    print(f"[TRANSFER SAVED] {out}; verified checkpoint; no evaluation or graph generation.", flush=True)


def self_test():
    verify_code()
    n = 24
    ids = [str(i) for i in range(n)]
    x = torch.from_numpy(np.random.default_rng(77).normal(size=(n, 768)).astype(np.float32))
    edges = torch.tensor([(i,(i+1)%n) for i in range(n)] + [(i,(i+5)%n) for i in range(n)],
                         dtype=torch.long).t().contiguous()
    bundle = GraphBundle(ids, {s:i for i,s in enumerate(ids)}, x, edges,
                         torch.zeros(n,dtype=torch.bool), Path("."), "graph")
    model, scaler, initial, history = sb.train_snapshot(bundle, torch.device("cpu"), smoke=True)
    validate_history(history,n,bundle.num_edges,1)
    meta, ck = payload(model,scaler,initial,history,n,bundle.num_edges,{},verify_code())
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "training"
        write_training(out,meta,ck,history)
        verify_saved(out,meta,1)
        try:
            write_training(out,meta,ck,history)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Overwrite protection failed")
        with (out / "history.csv").open("a",encoding="utf-8") as f:
            f.write("\n")
        try:
            verify_saved(out,meta,1)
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
    parser.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--feature-dir", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--synthetic-data-dir", type=Path, default=DEFAULT_SYNTHETIC_DATA)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.verify_features:
        verify_features(args.feature_dir,args.synthetic_data_dir)
    elif args.verify_checkpoint:
        real_hashes = sb.input_hashes(args.data_root / "snapshots" / SNAPSHOT,"graph")
        require(real_hashes == EXPECTED_REAL_HASHES,"T6 inputs differ")
        verify_saved(args.output_dir, dict(**config(), training_nodes=NODES, training_edges=EDGES,
                     training_input_sha256=real_hashes, code_sha256=verify_code()), sb.EPOCHS)
        print("[CHECKPOINT VERIFIED] T6 input hashes, configuration, weights, scaler and 40 epochs.")
    else:
        run_training(args.data_root,args.output_dir,resolve_device(args.device),args.smoke_test)


if __name__ == "__main__":
    main()
