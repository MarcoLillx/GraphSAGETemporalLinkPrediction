"""Frozen T5/T6 control experiments: progressive versus simultaneous admission.

Read-only inputs, exact category Top-K, separate immutable stage outputs.
Single-block B reuses A's synthetic selection; progressive B reuses A S1 only.
No training, text encoding, or changes to the original generation directories.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from . import snapshot_batch as sb, synthetic_transfer as st, synthetic_generation as gen
from .models import PROJECT_ROOT, DirectedGraphSAGELinkPredictor, load_bundle
from .supervised_train import FeatureScaler, resolve_device, _model_fingerprint
from .utils import sha256

PROTOCOL = 'synthetic_control_generation_v1'
OUTPUT = PROJECT_ROOT / 'reports' / 'synthetic_control_experiments'
T5_TRAINING = PROJECT_ROOT / 'reports' / 'snapshot_batch_alignment' / 'stage_05_T5_to_T6' / 'training'
T5_CHECKPOINT = 'graphsage_snapshot_batch.pt'
T5_FILES = {
    T5_CHECKPOINT: '19517733308c2797c004964e256995125fa62a96934646a464f4cd52e71d0c93',
    'training_manifest.json': '26e0f8593b59b1e306d3e92915d21988bf0509d19266f992c884ce646331f8fb',
    'history.csv': '224d0d5edc19065e5c618de2350990329b21215f9ee0cc2d9e96ea4422bb6960',
}
PINNED_GENERATION = 'a80137c941c46774a2c360e6031ccbe652976dd6c604a5db228772721656acfa'
PINNED_TRANSFER = '1236e1a3cb017c9927ec094d7457e4c6085fe3aa7419e679ac7e83f275ab7d4d'
REFERENCE_EDGES, REFERENCE_NODES = 820909, 27002
GROUP, STAGES = 3300, 3
require = gen.require


def rounded_budget(count):
    den = REFERENCE_NODES * (REFERENCE_NODES - 1)
    return (2 * count * REFERENCE_EDGES + den) // (2 * den)


def design(real, mode, stage, group=GROUP, stages=STAGES, budget_fn=rounded_budget):
    if mode == 'progressive':
        require(1 <= stage <= stages, 'Invalid progressive stage')
        width, logical = group, stage
        budgets = [budget_fn(gen.candidate_count(s)) for s in gen.spans(real, width, logical)]
    else:
        require(mode == 'single-block' and stage == stages, 'Single block uses final feature snapshot')
        width, logical = group * stages, 1
        totals = np.sum([[budget_fn(gen.candidate_count(s)) for s in gen.spans(real, group, j)]
                         for j in range(1, stages + 1)], axis=0).tolist()
        budgets = [0, 0, sum(totals[:3]), totals[3], totals[4]]
    spans = gen.spans(real, width, logical)
    require(all(0 <= k <= gen.candidate_count(s) for s,k in zip(spans,budgets)), 'Budget infeasible')
    return width, logical, spans, budgets


def load_inputs(args):
    require(sha256(Path(gen.__file__)) == PINNED_GENERATION, 'Original generation source differs; restore verified version')
    require(sha256(Path(st.__file__)) == PINNED_TRANSFER, 'Original transfer source differs; restore verified version')
    if args.model == 'T6':
        proxy = SimpleNamespace(training_dir=args.t6_training_dir, feature_dir=args.feature_dir,
                                data_root=args.data_root, synthetic_data_dir=args.synthetic_data_dir)
        plan,real,model,scaler,original = gen.load_inputs(proxy)
        files = {st.CHECKPOINT: plan['shared_artifacts']['checkpoint_sha256'],
                 'training_manifest.json': plan['shared_artifacts']['training_manifest_sha256']}
        training = args.t6_training_dir
        tm = st.read_json(training/'training_manifest.json')
        files['history.csv'] = tm['history_sha256']
        hashes = original['real_input_sha256']
        code = original['code_sha256']
        folder = args.data_root/'snapshots'/st.SNAPSHOT
    else:
        training = args.t5_training_dir
        files = dict(T5_FILES)
        for f,h in files.items():
            require(sha256(training/f)==h, f'T5 training artifact differs: {f}')
        tm = st.read_json(training/'training_manifest.json')
        folder = args.data_root/'snapshots'/sb.SNAPSHOTS[4]
        hashes = sb.input_hashes(folder,'graph')
        code = st.verify_code()
        require(hashes==tm['training_input_sha256'] and sb.code_hashes()==tm['code_sha256'], 'T5 graph or original code mismatch')
        require(tm['stage']==5 and tm['protocol']==sb.PROTOCOL and tm['model_config']==sb.CONFIG
                and tm['next_snapshot_read'] is False and tm['training_snapshot']==sb.SNAPSHOTS[4]
                and tm['training_nodes']==23512 and tm['training_edges']==704282
                and tm['epochs']==sb.EPOCHS and tm['optimizer_updates']==sb.EPOCHS, 'T5 metadata mismatch')
        st.validate_history(st.read_history(training/'history.csv'),23512,704282,sb.EPOCHS)
        ck = torch.load(training/T5_CHECKPOINT,map_location='cpu',weights_only=True)
        require(all(ck.get(k)==v for k,v in tm.items() if k!='checkpoint_sha256'), 'T5 checkpoint metadata mismatch')
        model=DirectedGraphSAGELinkPredictor(**sb.CONFIG)
        model.load_state_dict(ck['model_state_dict'],strict=True)
        require(_model_fingerprint(model)==tm['final_weights_sha256'], 'T5 weights mismatch')
        require(all(torch.isfinite(t).all().item() for t in model.state_dict().values()), 'Nonfinite T5 parameters')
        scaler=FeatureScaler(ck['normalizer_mean'],ck['normalizer_std'],ck['normalizer_rows'])
        require(scaler.examples==23512 and scaler.mean.shape==scaler.std.shape==(768,)
                and torch.isfinite(scaler.mean).all().item() and torch.isfinite(scaler.std).all().item()
                and (scaler.std>0).all().item(), 'Invalid T5 normalizer')
        real=load_bundle(folder,prefix='graph')
        require((real.num_nodes,real.num_edges)==(23512,704282) and not real.new_node_mask.any().item(),'Invalid T5 graph')
        st.verify_features(args.feature_dir,args.synthetic_data_dir)
        plan=gen.build_plan()
        code={**code,Path(gen.__file__).name:sha256(Path(gen.__file__))}
    model.requires_grad_(False).eval()
    provenance=dict(training_snapshot=tm['training_snapshot'],training_files_sha256=files,
                    real_input_sha256=hashes,weights_sha256=_model_fingerprint(model),
                    shared_feature_sha256={k:v for k,v in plan['shared_artifacts'].items() if k in ('feature_manifest_sha256','admission_plan_sha256','assignment_sha256')},
                    original_reference_plan_sha256=gen.PLAN_SHA,
                    code_sha256={**code,Path(__file__).name:sha256(Path(__file__))})
    # Use the verified bytes, never fit a new normalizer.
    require(torch.isfinite(real.x).all().item(),'Nonfinite real features')
    print(f'[MODEL VERIFIED] {args.model}: {real.num_nodes:,} real users; {real.num_edges:,} observed edges; frozen weights',flush=True)
    return real,model,scaler,provenance,training,folder


def stage_path(root,model,mode,scenario,stage,stages=STAGES):
    return root/model/mode.replace('-','_')/f'scenario_{scenario}'/('Block' if mode=='single-block' else f'S{stage}')


def category_summary(p,s,c,spans,budgets,scenario,reused):
    rows=[]
    for i,span in enumerate(spans):
        a,b=p[c==i],s[c==i]
        allowed=scenario=='B' or i<3
        rows.append(dict(category=gen.CATS[i],candidates=gen.candidate_count(span) if allowed else 0,
                         selected=len(a),selection_source='reused_A' if reused and i<3 and len(a) else ('scored' if len(a) else 'none'),
                         min_logit=float(b[-1]) if len(b) else None,max_logit=float(b[0]) if len(b) else None,
                         distinct_sources=len(np.unique(a[:,0])),distinct_targets=len(np.unique(a[:,1]))))
    return rows


def read_stage(root,model,mode,scenario,stage,ids,real,provenance,device,previous,*,group=GROUP,stages=STAGES,budget_fn=rounded_budget):
    path=stage_path(root,model,mode,scenario,stage,stages)
    m=st.read_json(path/'manifest.json')
    width,logical,spans,budgets=design(real,mode,stage,group,stages,budget_fn)
    expected=dict(protocol=PROTOCOL,model=model,mode=mode,scenario=scenario,stage=stage,
                  provenance=provenance,device=device,environment=gen.runtime_environment(),
                  previous_manifest_sha256=previous,score_chunk=gen.CHUNK,score_window=gen.WINDOW,
                  real_users=real,synthetic_users=group*stage)
    require(all(m.get(k)==v for k,v in expected.items()),f'Stage metadata mismatch: {path}')
    require(sha256(path/'selected_edges.npz')==m['selected_edges_sha256'],'Selection archive hash mismatch')
    with np.load(path/'selected_edges.npz',allow_pickle=False) as d:
        require(set(d.files)=={'node_ids','pairs','logits','category_index'},'Invalid selection schema')
        require(np.array_equal(d['node_ids'],np.asarray(ids[:real+group*stage])),'Selection node IDs mismatch')
        p,s,c=d['pairs'],d['logits'],d['category_index']
    gen.validate_selection(p,s,c,scenario,logical,real,width,budgets)
    require(m['categories']==category_summary(p,s,c,spans,budgets,scenario,m['reused_A_manifest_sha256'] is not None),'Category summary mismatch')
    return p,s,c,sha256(path/'manifest.json'),m


@torch.inference_mode()
def generate_stage(args,real,model,scaler,provenance,ids,syn_x,*,group=GROUP,stages=STAGES,budget_fn=rounded_budget,smoke=False,prepublish=None):
    stage,mode,scenario=args.stage,args.mode,args.scenario
    n=real.num_nodes
    width,logical,spans,budgets=design(n,mode,stage,group,stages,budget_fn)
    device=resolve_device(args.device); model=model.to(device).eval()
    dev=str(next(model.parameters()).device)
    path=stage_path(args.output_dir,args.model,mode,scenario,stage,stages)
    require(smoke or not path.exists(),f'Output already exists: {path}; never overwrite')
    require(len(ids)==n+group*stage and len(set(ids))==len(ids),'Invalid or colliding node IDs')
    real_edges=real.edge_index.T.contiguous().numpy()
    previous=None; prior=[]; shared=None; shared_hash=None
    if not smoke:
        if mode=='progressive':
            for j in range(1,stage):
                p,_,_,previous,m=read_stage(args.output_dir,args.model,mode,scenario,j,ids,n,provenance,dev,previous,group=group,stages=stages,budget_fn=budget_fn)
                prior.append(p)
        if scenario=='B' and (mode=='single-block' or stage==1):
            p,s,c,shared_hash,_=read_stage(args.output_dir,args.model,mode,'A',stage,ids,n,provenance,dev,None,group=group,stages=stages,budget_fn=budget_fn)
            shared=(p,s,c)
    context=np.concatenate([real_edges,*prior],axis=0)
    require(np.all(context<n+width*(logical-1)),'New synthetic users not isolated')
    require(len(np.unique(gen.edge_keys(context,len(ids))))==len(context),'Duplicate retained edges')
    print(f'[CONTEXT] {args.model} {mode} {scenario} S{stage}: {len(ids):,} users; {len(context):,} retained edges',flush=True)
    z=gen.encode(model,scaler,real.x,syn_x,context,device)
    if smoke:
        for i,span in enumerate(spans):
            count=gen.candidate_count(span)
            if count:
                sample=gen.decode_ordinals(span,np.arange(min(count,128),dtype=np.int64))
                v=model.score_logits(z,torch.from_numpy(sample).to(device))
                require(torch.isfinite(v).all().item(),'Nonfinite smoke logits')
                print(f'[SMOKE] {gen.CATS[i]}: {len(v)} finite logits',flush=True)
        require(_model_fingerprint(model)==provenance['weights_sha256'],'Weights changed')
        print('[SMOKE OK] No output saved.',flush=True); return
    ps=[]; ss=[]; cs=[]
    for i,span in enumerate(spans):
        allowed=scenario=='B' or i<3
        k=budgets[i] if allowed else 0
        print(f'[CATEGORY] {gen.CATS[i]}: {gen.candidate_count(span) if allowed else 0:,} eligible; budget={k:,}',flush=True)
        if not k:
            p,s=np.empty((0,2),np.int64),np.empty(0,np.float32)
        elif shared is not None and i<3:
            p,s=shared[0][shared[2]==i],shared[1][shared[2]==i]
            # Spot-check reused raw scores against this exact pre-addition context.
            sample=np.linspace(0,len(p)-1,min(128,len(p)),dtype=int)
            check=model.score_logits(z,torch.from_numpy(p[sample]).to(device)).cpu().numpy()
            require(np.max(np.abs(check-s[sample]))<=0.001,'Reused A score mismatch')
            print(f'[REUSED A] {len(p):,} edges; baseline spot-check passed',flush=True)
        else:
            p,s=gen.select_category(model,z,span,k,progress=True)
        ps.append(p); ss.append(s); cs.append(np.full(len(p),i,np.int8))
    p,s,c=np.concatenate(ps),np.concatenate(ss),np.concatenate(cs)
    gen.validate_selection(p,s,c,scenario,logical,n,width,budgets)
    all_edges=np.concatenate((context,p))
    require(len(np.unique(gen.edge_keys(all_edges,len(ids))))==len(all_edges),'Duplicate cumulative edges')
    require(np.array_equal(all_edges[:len(real_edges)],real_edges),'Observed adjacency changed')
    synth=int(np.all(all_edges>=n,axis=1).sum()); mixed=int(np.logical_xor(all_edges[:,0]<n,all_edges[:,1]<n).sum())
    expected=np.sum([design(n,'progressive',j,group,stages,budget_fn)[3] for j in range(1,stage+1)],axis=0)
    require(synth==sum(expected[:3]) and mixed==(sum(expected[3:]) if scenario=='B' else 0),'Cumulative budget mismatch')
    require(_model_fingerprint(model)==provenance['weights_sha256'],'Frozen weights changed')
    if prepublish: prepublish()
    m=dict(protocol=PROTOCOL,model=args.model,mode=mode,scenario=scenario,stage=stage,provenance=provenance,
           device=dev,environment=gen.runtime_environment(),score_chunk=gen.CHUNK,score_window=gen.WINDOW,
           previous_manifest_sha256=previous,reused_A_manifest_sha256=shared_hash,weights_frozen=True,
           ground_truth_available=False,real_users=n,real_edges=len(real_edges),synthetic_users=group*stage,
           context_edges=len(context),new_edges=len(p),cumulative_synthetic_edges=synth,cumulative_mixed_edges=mixed,
           total_edges=len(all_edges),categories=category_summary(p,s,c,spans,budgets,scenario,shared is not None))
    gen.publish(path,ids,p,s,c,m)
    read_stage(args.output_dir,args.model,mode,scenario,stage,ids,n,provenance,dev,previous,group=group,stages=stages,budget_fn=budget_fn)
    print(f'[GENERATED] {args.model} {mode} {scenario} S{stage}: {len(p):,} new; {synth:,} cumulative synthetic; {mixed:,} cumulative mixed; {len(all_edges):,} total edges; {path}',flush=True)


def run(args,smoke=False):
    real,model,scaler,prov,training,folder=load_inputs(args)
    if smoke and args.mode=='progressive':
        require(args.stage==1,'Progressive smoke test uses S1')
    syn_ids,syn_x=gen.load_syn(args,args.stage)
    def prepublish():
        for f,h in prov['training_files_sha256'].items(): require(sha256(training/f)==h,f'Changed training artifact: {f}')
        require(sb.input_hashes(folder,'graph')==prov['real_input_sha256'],'Real graph changed during scoring')
        fm=args.feature_dir/'manifest.json'
        require(sha256(fm)==prov['shared_feature_sha256']['feature_manifest_sha256'],'Feature manifest changed')
        require(sha256(args.feature_dir/f'synthetic_features_S{args.stage}.npz')==st.read_json(fm)['snapshots'][args.stage-1]['sha256'],'Feature matrix changed')
        require(all(sha256(Path(__file__).parent/f)==h for f,h in prov['code_sha256'].items()),'Source changed during scoring')
    generate_stage(args,real,model,scaler,prov,real.node_ids+syn_ids,syn_x,smoke=smoke,prepublish=prepublish)


def self_test():
    for n,mixed in [(23512,524172),(27002,601980)]:
        _,_,sp,b=design(n,'single-block',3)
        require(b==[0,0,110344,mixed//2,mixed//2],'Production budget mismatch')
        require(sum(gen.candidate_count(x) for x in sp)==9900*9899+2*n*9900,'Candidate count mismatch')
    gen.self_test()
    torch.manual_seed(42); rng=np.random.default_rng(42)
    model=DirectedGraphSAGELinkPredictor(**sb.CONFIG).requires_grad_(False).eval()
    real=SimpleNamespace(num_nodes=5,x=torch.from_numpy(rng.normal(size=(5,768)).astype(np.float32)),edge_index=torch.tensor([[0,1,2,3,4],[1,2,3,4,0]]))
    sx=torch.from_numpy(rng.normal(size=(9,768)).astype(np.float32)); ids=[str(i) for i in range(14)]
    scaler=FeatureScaler(torch.zeros(768),torch.ones(768),5)
    prov={'weights_sha256':_model_fingerprint(model)}
    budget=lambda count:min(3,count)
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ('progressive','single-block'):
            for scenario in ('A','B'):
                for j in (range(1,4) if mode=='progressive' else [3]):
                    a=SimpleNamespace(stage=j,mode=mode,scenario=scenario,model='T5',device='cpu',output_dir=Path(tmp))
                    generate_stage(a,real,model,scaler,prov,ids[:5+3*j],sx[:3*j],group=3,budget_fn=budget)
        pa=stage_path(Path(tmp),'T5','single-block','A',3); pb=stage_path(Path(tmp),'T5','single-block','B',3)
        with np.load(pa/'selected_edges.npz',allow_pickle=False) as a,np.load(pb/'selected_edges.npz',allow_pickle=False) as b:
            mask=b['category_index']<3
            require(np.array_equal(a['pairs'],b['pairs'][mask]) and np.array_equal(a['logits'],b['logits'][mask]),'Single-block A/B mismatch')
        try: generate_stage(SimpleNamespace(stage=3,mode='single-block',scenario='A',model='T5',device='cpu',output_dir=Path(tmp)),real,model,scaler,prov,ids,sx,group=3,budget_fn=budget)
        except ValueError as exc: require('already exists' in str(exc),'Unexpected overwrite error')
        else: raise AssertionError('Overwrite protection failed')
    print('[CONTROL SELF-TEST OK] Fixed budgets, progressive and single-block generation, A/B reuse, archive validation and overwrite protection. No project data read.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group(required=True)
    for f in ('self-test','verify-inputs','smoke-test','generate'): flags.add_argument('--'+f,action='store_true')
    parser.add_argument('--model',choices=('T5','T6'))
    parser.add_argument('--mode',choices=('progressive','single-block'))
    parser.add_argument('--scenario',choices=('A','B'),default='A')
    parser.add_argument('--stage',type=int,choices=(1,2,3))
    parser.add_argument('--device',choices=('cpu','cuda','auto'),default='auto')
    parser.add_argument('--data-root',type=Path,default=st.DEFAULT_DATA)
    parser.add_argument('--t5-training-dir',type=Path,default=T5_TRAINING)
    parser.add_argument('--t6-training-dir',type=Path,default=st.DEFAULT_OUTPUT)
    parser.add_argument('--feature-dir',type=Path,default=st.DEFAULT_FEATURES)
    parser.add_argument('--synthetic-data-dir',type=Path,default=st.DEFAULT_SYNTHETIC_DATA)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    args=parser.parse_args()
    if args.self_test: self_test(); return
    if not args.model: parser.error('--model required')
    if args.verify_inputs: load_inputs(args); print('[CONTROL INPUTS OK] No outputs written.'); return
    if not args.mode: parser.error('--mode required')
    if args.model=='T6' and args.mode=='progressive': parser.error('T6 progressive is already complete; use original results')
    if args.mode=='single-block':
        if args.stage not in (None,3): parser.error('Single-block uses S3 features')
        args.stage=3
    elif args.stage is None: parser.error('Progressive requires --stage')
    run(args,smoke=args.smoke_test)


if __name__=='__main__': main()
