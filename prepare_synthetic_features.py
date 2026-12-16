#!/usr/bin/env python3
"""Prepare cumulative DistilBERT features for three synthetic admission groups.

Each user belongs to one deterministic admission group. At each snapshot,
features use only posts available through that batch, including pre-admission
posts. No real or synthetic edges are generated here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from typing import BinaryIO, Callable

import numpy as np

from bert_encoding_temporal import EMBEDDING_DIM, MAX_LENGTH, MODEL_NAME
from graphsage.utils import sha256 as sha

ROOT = Path(__file__).resolve().parent
NAMES = tuple(f'batch_{i}_synthetic.tsv' for i in range(3))
SEED = 42
DIM = EMBEDDING_DIM
MODEL = MODEL_NAME
PROTOCOL = 'synthetic_user_admission_v1'

# Rows retain their original TSV order for deterministic encoding and summation.
PostRow = tuple[str, str, str]  # account ID, post ID, content


def json_bytes(obj: dict) -> bytes:
    """Serialize manifests with the stable, existing byte representation."""
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + '\n').encode('utf-8')


def atomic(path: Path, writer: Callable[[BinaryIO], object]) -> None:
    """Write and flush a temporary file before replacing the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.tmp_', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def immutable(path: Path, payload: bytes) -> None:
    """Reuse identical metadata, but never silently overwrite different inputs."""
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(
                f'Existing file differs from current inputs: {path}; use a fresh output directory'
            )
    else:
        atomic(path, lambda handle: handle.write(payload))


def read_inputs(root: Path) -> tuple[list[list[PostRow]], list[dict], set[str]]:
    """Validate the three TSVs, preserving row order and checking their hashes."""
    batches, sources, users, post_ids = [], [], [], set()
    for batch_index, name in enumerate(NAMES):
        path = root / name
        before = sha(path)
        rows = []
        with path.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle, delimiter='\t', strict=True)
            fields = reader.fieldnames or []
            required = {'account_id', 'id', 'content', 'snapshot'}
            if len(fields) != len(set(fields)) or not required.issubset(fields):
                raise ValueError(f'Invalid columns: {name}')
            for row_number, row in enumerate(reader, 1):
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f'Malformed row {row_number} in {name}')
                uid, pid, content = row['account_id'], row['id'], row['content']
                if (
                    not uid.strip() or uid != uid.strip()
                    or not pid.strip() or pid != pid.strip()
                    or not content.strip()
                ):
                    raise ValueError(f'Empty/noncanonical required field: {name} row {row_number}')
                if row['snapshot'] != str(batch_index) or pid in post_ids:
                    raise ValueError(f'Unexpected batch label or duplicate post ID: {name} row {row_number}')
                post_ids.add(pid)
                rows.append((uid, pid, content))
        if not rows or sha(path) != before:
            raise ValueError(f'Empty or changed input: {name}')
        batches.append(rows)
        users.append({row[0] for row in rows})
        sources.append(dict(file=name, sha256=before, posts=len(rows), users=len(users[-1])))
    if any(user_set != users[0] for user_set in users[1:]):
        raise ValueError('This protocol requires identical account sets in all three post batches')
    return batches, sources, users[0]


def assign(users) -> tuple[dict[str, int], int]:
    """Assign stable indices and split users into three equally sized groups."""
    if not users or len(users) % 3:
        raise ValueError('User count must be positive and divisible by three')
    # Seeded hash ordering is independent of TSV row order and NumPy RNG versions.
    order = sorted(
        users,
        key=lambda uid: (hashlib.sha256(f'{SEED}:{uid}'.encode()).digest(), uid),
    )
    size = len(order) // 3
    return {uid: j for j, uid in enumerate(order)}, size


def make_plan(batches, sources, indices, size) -> dict:
    """Count the posts available to admitted users at each snapshot."""
    counts = np.zeros(len(indices), dtype=np.int64)
    stages = []
    for i, rows in enumerate(batches):
        for uid, _, _ in rows:
            counts[indices[uid]] += 1
        n = (i + 1) * size
        stages.append(dict(
            snapshot=i + 1,
            new_users=size,
            cumulative_users=n,
            contributing_posts=int(counts[:n].sum()),
            min_posts_per_user=int(counts[:n].min()),
            max_posts_per_user=int(counts[:n].max()),
        ))
    return dict(
        protocol=PROTOCOL,
        assignment_seed=SEED,
        assignment_method='SHA256(seed:account_id) ascending; equal groups',
        inputs=sources,
        total_posts=sum(len(rows) for rows in batches),
        distinct_users=len(indices),
        identical_user_sets=True,
        ground_truth_edges_available=False,
        text_policy='For admitted users, all posts through the current batch, including pre-admission text; no later posts.',
        snapshots=stages,
    )


def assignment_bytes(indices: dict[str, int], size: int) -> bytes:
    """Serialize the mapping from original accounts to stable synthetic IDs."""
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer, lineterminator='\n')
    writer.writerow(['synthetic_id', 'original_account_id', 'admission_snapshot'])
    for uid, index in sorted(indices.items(), key=lambda pair: pair[1]):
        writer.writerow([f'synthetic:{index:05d}', uid, index // size + 1])
    return buffer.getvalue().encode('utf-8')


def checked_vectors(x: np.ndarray, n: int) -> np.ndarray:
    """Require finite float32 vectors of the expected shape."""
    if x.shape != (n, DIM) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError('Invalid embedding block: shape, dtype or finite-value check failed')
    return x


def aggregate(out, batches, indices, size, get_block, chunk_size, plan) -> list[dict]:
    """Accumulate posts in float64, then export admitted-user means in float32.

    All users accumulate past text before admission; only the admitted prefix
    is exported. Each post is added once in TSV order, even across chunks.
    """
    sums = np.zeros((len(indices), DIM), dtype=np.float64)
    counts = np.zeros(len(indices), dtype=np.int64)
    result = []
    for i, rows in enumerate(batches):
        for start in range(0, len(rows), chunk_size):
            part = rows[start:start + chunk_size]
            vectors = checked_vectors(get_block(i, start, part), len(part))
            user_indices = np.array([indices[row[0]] for row in part], dtype=np.int64)
            np.add.at(sums, user_indices, vectors)
            np.add.at(counts, user_indices, 1)
        n = (i + 1) * size
        if (
            np.any(counts[:n] <= 0)
            or int(counts[:n].sum()) != plan['snapshots'][i]['contributing_posts']
        ):
            raise ValueError('User/post coverage differs from admission plan')
        vectors = checked_vectors((sums[:n] / counts[:n, None]).astype(np.float32), n)
        ids = np.array([f'synthetic:{j:05d}' for j in range(n)])
        path = out / f'synthetic_features_S{i + 1}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as old:
                if not (
                    np.array_equal(old['node_ids'], ids)
                    and np.array_equal(old['features'], vectors)
                    and np.array_equal(old['post_counts'], counts[:n])
                ):
                    raise ValueError(f'Existing snapshot features differ: {path}')
        else:
            atomic(path, lambda handle: np.savez(
                handle, node_ids=ids, features=vectors, post_counts=counts[:n]
            ))
        result.append(dict(
            **plan['snapshots'][i], file=path.name,
            sha256=sha(path), shape=list(vectors.shape),
        ))
        print(
            f'[FEATURES] S{i + 1}: {n:,} users; {counts[:n].sum():,} contributing posts; {vectors.shape}',
            flush=True,
        )
    return result


def encoder_identity(tokenizer, model, device, helper, model_name, revision, max_length):
    """Use the same encoder fingerprint as the real-data pipeline."""
    identity = helper.encoder_identity(
        tokenizer, model, device, model_name, revision, max_length
    )
    helper.validate_encoder_identity(identity)
    identity.update(
        helper_sha256=sha(Path(helper.__file__)),
        script_sha256=sha(Path(__file__)),
    )
    return identity


def self_test() -> None:
    """Test admission, cumulative means, ID alignment and repeat-safe output."""
    users = {'a', 'b', 'c', 'd', 'e', 'f'}
    indices, size = assign(users)
    assert indices == assign(list(reversed(sorted(users))))[0]
    batches = [[(u, f'{i}-{u}', str(i + 1)) for u in sorted(users)] for i in range(3)]
    plan = make_plan(batches, [], indices, size)

    def fake(i, start, rows):
        return np.full((len(rows), DIM), i + 1, dtype=np.float32)

    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory)
        first = aggregate(out, batches, indices, size, fake, 2, plan)
        second = aggregate(out, batches, indices, size, fake, 2, plan)
        assert first == second
        for i in range(3):
            with np.load(out / f'synthetic_features_S{i + 1}.npz', allow_pickle=False) as saved:
                assert saved['features'].shape == ((i + 1) * 2, DIM)
                assert np.all(saved['features'] == (i + 2) / 2)
                assert np.all(saved['post_counts'] == i + 1)
                assert list(saved['node_ids']) == [f'synthetic:{j:05d}' for j in range((i + 1) * 2)]
        immutable(out / 'check', b'a')
        try:
            immutable(out / 'check', b'b')
        except ValueError:
            pass
        else:
            raise AssertionError('Overwrite protection failed')
    print('[SELF-TEST OK] Admission, prefix-only aggregation, stable IDs, repeat safety. No DistilBERT loaded.')


def main() -> None:
    """Audit, prepare or encode one synthetic dataset without generating links."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for option in ('audit-only', 'prepare', 'smoke', 'encode', 'self-test'):
        mode.add_argument('--' + option, action='store_true')
    parser.add_argument('--dataset-dir', type=Path, default=ROOT / 'dataset' / 'synthetic_snapshots')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'embeddings' / 'synthetic_snapshots')
    parser.add_argument('--device', choices=('cuda', 'cpu', 'auto'), default='auto')
    parser.add_argument('--model-name', default=None)
    parser.add_argument('--revision', default=None, help='Optional Hub branch, tag or commit')
    parser.add_argument('--max-length', type=int, default=None)
    parser.add_argument(
        '--real-encoder-manifest', type=Path,
        help='Optional real embedding manifest for encoder compatibility checks',
    )
    parser.add_argument('--local-files-only', action='store_true', help='Use the local model cache only')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--save-every', type=int, default=1024)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.batch_size < 1 or args.save_every < 1:
        parser.error('Positive batch and block sizes required')
    if args.max_length is not None and not 1 <= args.max_length <= MAX_LENGTH:
        parser.error('Invalid maximum sequence length')

    batches, sources, users = read_inputs(args.dataset_dir)
    # assign() enforces the protocol, not the historical dataset size.
    indices, size = assign(users)
    plan = make_plan(batches, sources, indices, size)
    print(json.dumps(plan, indent=2), flush=True)
    if args.audit_only:
        return
    out = args.output_dir.resolve()
    if out == args.dataset_dir.resolve() or out == (ROOT / 'embeddings').resolve():
        raise ValueError('Use a dedicated synthetic output directory')

    if args.smoke or args.encode:
        import bert_encoding_temporal as helper

        real_manifest_hash = None
        real_revision_verified = False
        real_identity = None
        if args.real_encoder_manifest is not None:
            real_manifest_hash = sha(args.real_encoder_manifest)
            real_identity = helper.read_encoder_identity(args.real_encoder_manifest)
            if sha(args.real_encoder_manifest) != real_manifest_hash:
                raise ValueError('Real encoder manifest changed while being read')
        # Inherit the resolved model and sequence length unless explicitly overridden.
        model_name = args.model_name or (real_identity['model'] if real_identity else MODEL_NAME)
        revision = args.revision
        if revision is None and real_identity and model_name == real_identity['model']:
            revision = real_identity.get('resolved_revision')
        args.max_length = (args.max_length if args.max_length is not None else
                           real_identity['max_length'] if real_identity else MAX_LENGTH)
        tokenizer, model, device = helper.load_encoder(
            model_name, args.device, revision=revision,
            local_files_only=args.local_files_only,
        )
        identity = encoder_identity(
            tokenizer, model, device, helper, model_name, revision, args.max_length
        )
        if real_identity is not None:
            helper.check_encoder_compatibility(identity, real_identity)
            real_revision_verified = (
                identity['resolved_revision'] is not None
                and identity['resolved_revision'] == real_identity.get('resolved_revision')
            )
            print('[ENCODER MATCH] Real and synthetic encoder identity fields match.')
        if args.smoke:
            for i, rows in enumerate(batches):
                part = rows[:16]
                vectors = helper.encode_chunk(
                    [row[2] for row in part], tokenizer, model, device,
                    args.batch_size, args.max_length,
                )
                checked_vectors(vectors, len(part))
                print(f'[SMOKE OK] Batch {i}: {vectors.shape}; no output saved', flush=True)
            return

    if out.exists() and any(out.iterdir()) and not (out / 'admission_plan.json').exists():
        raise ValueError('Nonempty output directory without admission plan; use a new dedicated directory')
    immutable(out / 'admission_plan.json', json_bytes(plan))
    immutable(out / 'user_assignment.csv', assignment_bytes(indices, size))
    if args.prepare:
        print(f'[PREPARED] {out}; no encoder or graph generation')
        return

    identity.update(
        batch_size=args.batch_size, save_every=args.save_every,
        plan_sha256=sha(out / 'admission_plan.json'),
        assignment_sha256=sha(out / 'user_assignment.csv'),
    )
    identity.update(real_encoder_manifest_sha256=real_manifest_hash)
    cache = out / 'post_cache'
    encoder_manifest = out / 'encoder_manifest.json'
    if not encoder_manifest.exists() and (
        any(cache.glob('*.npz')) or any(out.glob('synthetic_features_S*.npz'))
        or (out / 'manifest.json').exists()
    ):
        raise ValueError('Existing features/cache have no encoder identity; use a fresh output directory')
    immutable(encoder_manifest, json_bytes(identity))

    def get_block(i, start, rows):
        """Reuse a verified post block or encode and cache it atomically."""
        end = start + len(rows)
        path = cache / f'batch_{i}_{start:06d}_{end:06d}.npz'
        ids = np.array([row[1] for row in rows])
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if not np.array_equal(saved['post_ids'], ids):
                    raise ValueError(f'Cache ID mismatch: {path}')
                vectors = checked_vectors(saved['vectors'], len(rows))
            print(f'[CACHE] Batch {i}: {end:,}/{len(batches[i]):,}', flush=True)
        else:
            vectors = checked_vectors(
                helper.encode_chunk(
                    [row[2] for row in rows], tokenizer, model, device,
                    args.batch_size, args.max_length,
                ), len(rows),
            )
            atomic(path, lambda handle: np.savez(handle, post_ids=ids, vectors=vectors))
            print(f'[ENCODED] Batch {i}: {end:,}/{len(batches[i]):,}', flush=True)
        return vectors

    snapshots = aggregate(out, batches, indices, size, get_block, args.save_every, plan)
    if any(sha(args.dataset_dir / source['file']) != source['sha256'] for source in sources):
        raise RuntimeError('Input changed during feature generation; do not use outputs')
    if args.real_encoder_manifest and sha(args.real_encoder_manifest) != real_manifest_hash:
        raise ValueError('Real encoder manifest changed during feature generation')
    immutable(out / 'manifest.json', json_bytes(dict(
        protocol=PROTOCOL,
        plan_sha256=identity['plan_sha256'],
        assignment_sha256=identity['assignment_sha256'],
        encoder_manifest_sha256=sha(out / 'encoder_manifest.json'),
        encoded_posts=plan['total_posts'],
        snapshots=snapshots,
        features_standardized=False,
        graph_generated=False,
        real_encoder_revision_verified=real_revision_verified,
        real_encoder_identity_verified=real_manifest_hash is not None,
        real_encoder_manifest_sha256=real_manifest_hash,
    )))
    print(f'[COMPLETE] {out}; raw synthetic features only; no links generated', flush=True)


if __name__ == '__main__':
    main()
