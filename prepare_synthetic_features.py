#!/usr/bin/env python3
"""Synthetic user admission and cumulative DistilBERT features; no graph generation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

from bert_encoding_temporal import MODEL_NAME, MAX_LENGTH, EMBEDDING_DIM

import numpy as np

ROOT = Path(__file__).resolve().parent
NAMES = tuple(f'batch_{i}_synthetic.tsv' for i in range(3))
SEED = 42
DIM = EMBEDDING_DIM
MODEL = MODEL_NAME
PROTOCOL = 'synthetic_user_admission_v1'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def json_bytes(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + '\n').encode('utf-8')


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.tmp_', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def immutable(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'Existing file differs from current inputs: {path}; use a fresh output directory')
    else:
        atomic(path, lambda f: f.write(payload))


def read_inputs(root):
    batches, sources, users, post_ids = [], [], [], set()
    for i, name in enumerate(NAMES):
        path = root / name
        before = sha(path)
        rows = []
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f, delimiter='\t', strict=True)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)) or not {'account_id','id','content','snapshot'}.issubset(fields):
                raise ValueError(f'Invalid columns: {name}')
            for j, r in enumerate(reader, 1):
                if None in r or any(v is None for v in r.values()):
                    raise ValueError(f'Malformed row {j} in {name}')
                uid, pid, content = r['account_id'], r['id'], r['content']
                if not uid.strip() or uid != uid.strip() or not pid.strip() or pid != pid.strip() or not content.strip():
                    raise ValueError(f'Empty/noncanonical required field: {name} row {j}')
                if r['snapshot'] != str(i) or pid in post_ids:
                    raise ValueError(f'Unexpected batch label or duplicate post ID: {name} row {j}')
                post_ids.add(pid)
                rows.append((uid, pid, content))
        if not rows or sha(path) != before:
            raise ValueError(f'Empty or changed input: {name}')
        batches.append(rows)
        users.append({r[0] for r in rows})
        sources.append(dict(file=name, sha256=before, posts=len(rows), users=len(users[-1])))
    if any(u != users[0] for u in users[1:]):
        raise ValueError('This protocol requires identical account sets in all three post batches')
    return batches, sources, users[0]


def assign(users):
    if not users or len(users) % 3:
        raise ValueError('User count must be positive and divisible by three')
    # Seeded hash ordering is independent of TSV row order and NumPy RNG versions.
    order = sorted(users, key=lambda uid: (hashlib.sha256(f'{SEED}:{uid}'.encode()).digest(), uid))
    size = len(order)//3
    return {uid: j for j, uid in enumerate(order)}, size


def make_plan(batches, sources, indices, size):
    counts = np.zeros(len(indices), dtype=np.int64)
    stages = []
    for i, rows in enumerate(batches):
        for uid, _, _ in rows:
            counts[indices[uid]] += 1
        n = (i+1)*size
        stages.append(dict(snapshot=i+1, new_users=size, cumulative_users=n,
                           contributing_posts=int(counts[:n].sum()),
                           min_posts_per_user=int(counts[:n].min()),
                           max_posts_per_user=int(counts[:n].max())))
    return dict(protocol=PROTOCOL, assignment_seed=SEED, assignment_method='SHA256(seed:account_id) ascending; equal groups',
                inputs=sources, total_posts=sum(len(r) for r in batches), distinct_users=len(indices),
                identical_user_sets=True, ground_truth_edges_available=False,
                text_policy='For admitted users, all posts through the current batch, including pre-admission text; no later posts.',
                snapshots=stages)


def assignment_bytes(indices, size):
    s = io.StringIO(newline='')
    w = csv.writer(s, lineterminator='\n')
    w.writerow(['synthetic_id','original_account_id','admission_snapshot'])
    for uid,j in sorted(indices.items(), key=lambda p:p[1]):
        w.writerow([f'synthetic:{j:05d}',uid,j//size+1])
    return s.getvalue().encode('utf-8')


def checked_vectors(x, n):
    if x.shape != (n,DIM) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError('Invalid embedding block: shape, dtype or finite-value check failed')
    return x


def aggregate(out, batches, indices, size, get_block, chunk_size, plan):
    sums = np.zeros((len(indices),DIM), dtype=np.float64)
    counts = np.zeros(len(indices), dtype=np.int64)
    result = []
    for i, rows in enumerate(batches):
        for start in range(0,len(rows),chunk_size):
            part = rows[start:start+chunk_size]
            x = checked_vectors(get_block(i,start,part),len(part))
            ix = np.array([indices[r[0]] for r in part], dtype=np.int64)
            np.add.at(sums, ix, x)
            np.add.at(counts, ix, 1)
        n = (i+1)*size
        if np.any(counts[:n] <= 0) or int(counts[:n].sum()) != plan['snapshots'][i]['contributing_posts']:
            raise ValueError('User/post coverage differs from admission plan')
        vectors = checked_vectors((sums[:n]/counts[:n,None]).astype(np.float32),n)
        ids = np.array([f'synthetic:{j:05d}' for j in range(n)])
        path = out / f'synthetic_features_S{i+1}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as old:
                if not (np.array_equal(old['node_ids'],ids) and np.array_equal(old['features'],vectors) and np.array_equal(old['post_counts'],counts[:n])):
                    raise ValueError(f'Existing snapshot features differ: {path}')
        else:
            atomic(path,lambda f: np.savez(f,node_ids=ids,features=vectors,post_counts=counts[:n]))
        result.append(dict(**plan['snapshots'][i],file=path.name,sha256=sha(path),shape=list(vectors.shape)))
        print(f'[FEATURES] S{i+1}: {n:,} users; {counts[:n].sum():,} contributing posts; {vectors.shape}',flush=True)
    return result


def encoder_identity(tokenizer, model, device, helper, model_name, revision, max_length):
    """Use the same encoder fingerprint as the real-data pipeline."""
    identity = helper.encoder_identity(tokenizer, model, device, model_name,
                                       revision, max_length)
    helper.validate_encoder_identity(identity)
    identity.update(helper_sha256=sha(Path(helper.__file__)),
                    script_sha256=sha(Path(__file__)))
    return identity


def self_test():
    # Test admission, cumulative means, no future text, ID alignment, repeat-safe output.
    users = {'a','b','c','d','e','f'}
    ix,size=assign(users)
    assert ix==assign(list(reversed(sorted(users))))[0]
    batches=[[(u,f'{i}-{u}',str(i+1)) for u in sorted(users)] for i in range(3)]
    plan=make_plan(batches,[],ix,size)
    def fake(i,start,rows):
        return np.full((len(rows),DIM),i+1,dtype=np.float32)
    with tempfile.TemporaryDirectory() as d:
        out=Path(d)
        a=aggregate(out,batches,ix,size,fake,2,plan)
        b=aggregate(out,batches,ix,size,fake,2,plan)
        assert a==b
        for i in range(3):
            with np.load(out/f'synthetic_features_S{i+1}.npz',allow_pickle=False) as f:
                assert f['features'].shape==((i+1)*2,DIM)
                assert np.all(f['features']==(i+2)/2)
                assert np.all(f['post_counts']==i+1)
                assert list(f['node_ids'])==[f'synthetic:{j:05d}' for j in range((i+1)*2)]
        immutable(out/'check',b'a')
        try: immutable(out/'check',b'b')
        except ValueError: pass
        else: raise AssertionError('Overwrite protection failed')
    print('[SELF-TEST OK] Admission, prefix-only aggregation, stable IDs, repeat safety. No DistilBERT loaded.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    for option in ('audit-only','prepare','smoke','encode','self-test'):
        mode.add_argument('--'+option,action='store_true')
    p.add_argument('--dataset-dir',type=Path,default=ROOT/'dataset'/'synthetic_snapshots')
    p.add_argument('--output-dir',type=Path,default=ROOT/'embeddings'/'synthetic_snapshots')
    p.add_argument('--device',choices=('cuda','cpu','auto'),default='auto')
    p.add_argument('--model-name', default=MODEL_NAME)
    p.add_argument('--revision', default=None, help='Optional Hub branch, tag or commit')
    p.add_argument('--max-length', type=int, default=MAX_LENGTH)
    p.add_argument('--real-encoder-manifest', type=Path, help='Optional real embedding manifest for encoder compatibility checks')
    p.add_argument('--local-files-only', action='store_true', help='Use the local model cache only')
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--save-every',type=int,default=1024)
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    if args.batch_size<1 or args.save_every<1: p.error('Positive batch and block sizes required')
    if not 1 <= args.max_length <= MAX_LENGTH: p.error('Invalid maximum sequence length')
    batches,sources,users=read_inputs(args.dataset_dir)
    if len(users)!=9900 or [len(b) for b in batches]!=[34902,34372,34257]:
        raise ValueError('Counts differ from the audited supplied dataset; review input version')
    indices,size=assign(users)
    plan=make_plan(batches,sources,indices,size)
    print(json.dumps(plan,indent=2),flush=True)
    if args.audit_only: return
    out=args.output_dir.resolve()
    if out==args.dataset_dir.resolve() or out== (ROOT/'embeddings').resolve():
        raise ValueError('Use a dedicated synthetic output directory')
    if args.smoke or args.encode:
        import bert_encoding_temporal as helper
        tokenizer, model, device = helper.load_encoder(
            args.model_name, args.device, revision=args.revision,
            local_files_only=args.local_files_only)
        identity = encoder_identity(tokenizer, model, device, helper, args.model_name,
                                    args.revision, args.max_length)
        real_manifest_hash = None
        real_revision_verified = False
        if args.real_encoder_manifest is not None:
            real_manifest_hash = sha(args.real_encoder_manifest)
            real_identity = helper.read_encoder_identity(args.real_encoder_manifest)
            if sha(args.real_encoder_manifest) != real_manifest_hash:
                raise ValueError('Real encoder manifest changed while being read')
            helper.check_encoder_compatibility(identity, real_identity)
            real_revision_verified = (identity['resolved_revision'] is not None and
                                      identity['resolved_revision'] == real_identity.get('resolved_revision'))
            print('[ENCODER MATCH] Real and synthetic encoder identity fields match.')
        if args.smoke:
            for i,rows in enumerate(batches):
                part=rows[:16]
                x=helper.encode_chunk([r[2] for r in part],tokenizer,model,device,args.batch_size,args.max_length)
                checked_vectors(x,len(part))
                print(f'[SMOKE OK] Batch {i}: {x.shape}; no output saved',flush=True)
            return
    if out.exists() and any(out.iterdir()) and not (out/'admission_plan.json').exists():
        raise ValueError('Nonempty output directory without admission plan; use a new dedicated directory')
    immutable(out/'admission_plan.json',json_bytes(plan))
    immutable(out/'user_assignment.csv',assignment_bytes(indices,size))
    if args.prepare:
        print(f'[PREPARED] {out}; no encoder or graph generation'); return
    identity.update(batch_size=args.batch_size,save_every=args.save_every,plan_sha256=sha(out/'admission_plan.json'),assignment_sha256=sha(out/'user_assignment.csv'))
    identity.update(real_encoder_manifest_sha256=real_manifest_hash)
    cache=out/'post_cache'
    encoder_manifest=out/'encoder_manifest.json'
    if not encoder_manifest.exists() and (any(cache.glob('*.npz')) or any(out.glob('synthetic_features_S*.npz')) or (out/'manifest.json').exists()):
        raise ValueError('Existing features/cache have no encoder identity; use a fresh output directory')
    immutable(encoder_manifest,json_bytes(identity))
    def get_block(i,start,rows):
        end=start+len(rows)
        path=cache/f'batch_{i}_{start:06d}_{end:06d}.npz'
        ids=np.array([r[1] for r in rows])
        if path.exists():
            with np.load(path,allow_pickle=False) as f:
                if not np.array_equal(f['post_ids'],ids): raise ValueError(f'Cache ID mismatch: {path}')
                x=checked_vectors(f['vectors'],len(rows))
            print(f'[CACHE] Batch {i}: {end:,}/{len(batches[i]):,}',flush=True)
        else:
            x=checked_vectors(helper.encode_chunk([r[2] for r in rows],tokenizer,model,device,args.batch_size,args.max_length),len(rows))
            atomic(path,lambda f: np.savez(f,post_ids=ids,vectors=x))
            print(f'[ENCODED] Batch {i}: {end:,}/{len(batches[i]):,}',flush=True)
        return x
    snapshots=aggregate(out,batches,indices,size,get_block,args.save_every,plan)
    if any(sha(args.dataset_dir/s['file'])!=s['sha256'] for s in sources):
        raise RuntimeError('Input changed during feature generation; do not use outputs')
    if args.real_encoder_manifest and sha(args.real_encoder_manifest) != real_manifest_hash:
        raise ValueError('Real encoder manifest changed during feature generation')
    immutable(out/'manifest.json',json_bytes(dict(protocol=PROTOCOL,plan_sha256=identity['plan_sha256'],
              assignment_sha256=identity['assignment_sha256'],encoder_manifest_sha256=sha(out/'encoder_manifest.json'),
              encoded_posts=plan['total_posts'],snapshots=snapshots,features_standardized=False,
              graph_generated=False,real_encoder_revision_verified=real_revision_verified,
              real_encoder_identity_verified=real_manifest_hash is not None,
              real_encoder_manifest_sha256=real_manifest_hash)))
    print(f'[COMPLETE] {out}; raw synthetic features only; no links generated',flush=True)


if __name__=='__main__':
    main()
