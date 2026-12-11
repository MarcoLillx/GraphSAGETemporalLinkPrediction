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

import numpy as np

ROOT = Path(__file__).resolve().parent
NAMES = tuple(f'batch_{i}_synthetic.tsv' for i in range(3))
SEED = 42
DIM = 768
MODEL = 'distilbert-base-cased'
MAX_LENGTH = 512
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


def encoder_identity(tokenizer, model, device, helper):
    import torch, transformers
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode()+b'\0')
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(str((a.shape,a.dtype)).encode()+b'\0')
        h.update(memoryview(a).cast('B'))
    return dict(model=MODEL, revision=getattr(model.config,'_commit_hash',None), weights_sha256=h.hexdigest(),
                tokenizer_vocab_sha256=hashlib.sha256(json_bytes(tokenizer.get_vocab())).hexdigest(),
                tokenizer_class=type(tokenizer).__name__, special_tokens=tokenizer.special_tokens_map,
                do_lower_case=getattr(tokenizer,'do_lower_case',None),
                pooling='last_hidden_state_attention_mask_mean', max_length=MAX_LENGTH, embedding_dim=DIM,
                device=device, torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
                helper_sha256=sha(Path(helper.__file__)), script_sha256=sha(Path(__file__)))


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
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--save-every',type=int,default=1024)
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    if args.batch_size<1 or args.save_every<1: p.error('Positive batch and block sizes required')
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
        tokenizer,model,device=helper.load_encoder(MODEL,args.device)
        if args.smoke:
            for i,rows in enumerate(batches):
                part=rows[:16]
                x=helper.encode_chunk([r[2] for r in part],tokenizer,model,device,args.batch_size,MAX_LENGTH)
                checked_vectors(x,len(part))
                print(f'[SMOKE OK] Batch {i}: {x.shape}; no output saved',flush=True)
            return
    if out.exists() and any(out.iterdir()) and not (out/'admission_plan.json').exists():
        raise ValueError('Nonempty output directory without admission plan; use a new dedicated directory')
    immutable(out/'admission_plan.json',json_bytes(plan))
    immutable(out/'user_assignment.csv',assignment_bytes(indices,size))
    if args.prepare:
        print(f'[PREPARED] {out}; no encoder or graph generation'); return
    identity=encoder_identity(tokenizer,model,device,helper)
    identity.update(batch_size=args.batch_size,save_every=args.save_every,plan_sha256=sha(out/'admission_plan.json'),assignment_sha256=sha(out/'user_assignment.csv'))
    immutable(out/'encoder_manifest.json',json_bytes(identity))
    cache=out/'post_cache'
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
            x=checked_vectors(helper.encode_chunk([r[2] for r in rows],tokenizer,model,device,args.batch_size,MAX_LENGTH),len(rows))
            atomic(path,lambda f: np.savez(f,post_ids=ids,vectors=x))
            print(f'[ENCODED] Batch {i}: {end:,}/{len(batches[i]):,}',flush=True)
        return x
    snapshots=aggregate(out,batches,indices,size,get_block,args.save_every,plan)
    if any(sha(args.dataset_dir/s['file'])!=s['sha256'] for s in sources):
        raise RuntimeError('Input changed during feature generation; do not use outputs')
    immutable(out/'manifest.json',json_bytes(dict(protocol=PROTOCOL,plan_sha256=identity['plan_sha256'],
              assignment_sha256=identity['assignment_sha256'],encoder_manifest_sha256=sha(out/'encoder_manifest.json'),
              encoded_posts=plan['total_posts'],snapshots=snapshots,features_standardized=False,
              graph_generated=False,real_encoder_revision_verified=False)))
    print(f'[COMPLETE] {out}; raw synthetic features only; no links generated',flush=True)


if __name__=='__main__':
    main()
