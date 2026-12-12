"""Read-only comparative analysis of the completed T5/T6 control experiments.

Pinned manifests identify the exact completed experiments, not local source bytes.
No model training, scoring, or graph generation. Outputs are published atomically.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, platform, tempfile
from pathlib import Path
from itertools import combinations
import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SEED, PATH_SOURCES, GROUP, SYN = 42, 32, 3300, 9900
PINS = {'T6/progressive/scenario_A/S1': '243c3c9b42ed3bf15d3afe89b20ef298f3da14d4f9a5735034d43682152de739',
 'T6/progressive/scenario_A/S2': '1ce37a37eb27fca9838209d480355629556bb0f3c9721bdb465e84eb7c636dbf',
 'T6/progressive/scenario_A/S3': '36ff4bf38d3bf930e680d519b31a3ebe0ce3fbae152a769cfbe5425e234fad92',
 'T6/progressive/scenario_B/S1': '52bcffe7af1c27c5ed91e15923341191bb68bb7f107ad5a0c56ec44627aad11f',
 'T6/progressive/scenario_B/S2': 'edc24ffd1a6d59fdd3771a27cbf3e1d98ca8cb105439ec8119cbe4f61aef6846',
 'T6/progressive/scenario_B/S3': '4d69bd22560ea489eac8ec370edacad977cd40695bae6f6dab096c36b02600cb',
 'T6/single_block/scenario_A/Block': '9ff0c69c4d352a03773a4b2bd62120c8ac87d66b2e35bbaffa493aee6a07a2ef',
 'T6/single_block/scenario_B/Block': 'd5a48ea06e07de7219c6c468dfa321d8bbc1655f92a7c1c2e1c93a67ad63762b',
 'T5/progressive/scenario_A/S1': '36a6f7c8fb18054e701a988afc51eb1b29facd35dd5346b7e98fcb5050cac9f0',
 'T5/progressive/scenario_A/S2': '6055f332cbb35d851253fc12d716bc4befa46c7aceb2041ffa02f9cb079244e0',
 'T5/progressive/scenario_A/S3': 'ac996f105bf0b2c4003e59e2338447e1e7a351608598174ea721e71f022896d3',
 'T5/progressive/scenario_B/S1': 'd1396068d68f5492e85241565137fa0dd4685d03ed9d9ca0a66a6b1c30e80e6e',
 'T5/progressive/scenario_B/S2': 'bd57cecd9e0e9adb851f41a59de6a27614608eb11ecc86ff220b750152ab8e7a',
 'T5/progressive/scenario_B/S3': '31baa64661d50e88e3255c28eec07ec0b0582ec40c689fe781edb2d858aa86ac',
 'T5/single_block/scenario_A/Block': 'ebde6642daedccfc5bb8450219ba7c3d768eeae0aaa1d5ba89330c25f5130e9c',
 'T5/single_block/scenario_B/Block': '4ba55c63a2b77bd6001c71d0ac893f7519e6edda907cc0f83d22dcc6a20ecf0e'}
MODELS = {'T5': ('Jan-Jul_25', 23512, 704282), 'T6': ('Jul_25', 27002, 820909)}
MODES = ('progressive','single_block')
CATS = ('previous_synthetic_to_new_synthetic','new_synthetic_to_previous_synthetic',
        'new_synthetic_to_new_synthetic','real_to_new_synthetic','new_synthetic_to_real')


def require(ok, msg):
    if not ok: raise ValueError(msg)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def keys(p,n):
    return p[:,0].astype(np.int64)*n+p[:,1]


def budget(c):
    den=27002*27001
    return (2*c*820909+den)//(2*den)


def stage_design(n,mode,j,scenario):
    if mode=='progressive':
        prev=GROUP*(j-1); new=GROUP
        counts=[prev*new,new*prev,new*(new-1),n*new,n*new]
        ks=[budget(c) for c in counts]
    else:
        prev=0; new=SYN; counts=[0,0,SYN*(SYN-1),n*SYN,n*SYN]
        ks=[0,0,110344,3*budget(n*GROUP),3*budget(n*GROUP)]
    if scenario=='A': counts[3:]=ks[3:]=[0,0]
    return n+prev,n+prev+new,counts,ks


def label(model,mode,scenario):
    return f'{model} '+('Prog.' if mode=='progressive' else 'Block')+f' {scenario}'


def real_bundle(root,model,prov):
    snapshot,n,e=MODELS[model]; folder=root/'processed/graphsage_temporal/snapshots'/snapshot
    for name,h in prov['real_input_sha256'].items(): require(sha(folder/name)==h,f'Real input hash mismatch: {folder/name}')
    g=read_json(folder/'graph-G.json'); mapping=read_json(folder/'graph-id_map.json')
    require(g['directed'] and not g['multigraph'] and len(mapping)==len(g['nodes'])==n,'Invalid real bundle')
    ids=np.empty(n,dtype='U64'); require(sorted(mapping.values())==list(range(n)),'Invalid real node indices')
    for u,i in mapping.items(): ids[i]=u
    require(set(ids)=={str(x['id']) for x in g['nodes']},'Real graph IDs differ')
    p=np.asarray([(mapping[str(a['source'])],mapping[str(a['target'])]) for a in g['links']],dtype=np.int64)
    require(p.shape==(e,2) and np.all(p[:,0]!=p[:,1]) and len(np.unique(keys(p,n)))==e,'Invalid observed edges')
    return ids,p


def train_verify(root,model,prov):
    folder=root/'reports'/('snapshot_batch_alignment/stage_05_T5_to_T6/training' if model=='T5' else 'synthetic_transfer/real_T6/training')
    for f,h in prov['training_files_sha256'].items(): require(sha(folder/f)==h,f'Training artifact mismatch: {folder/f}')
    t=read_json(folder/'training_manifest.json')
    require(t['final_weights_sha256']==prov['weights_sha256'] and t['training_input_sha256']==prov['real_input_sha256'],'Training provenance mismatch')


def audit(root):
    root=Path(root); real={}; configs={}; stage_rows=[]; score_rows=[]; manifest_hashes={}
    for model in MODELS:
        n,e=MODELS[model][1:]; common=None; original=None
        for mode in MODES:
            stages=(1,2,3) if mode=='progressive' else (3,)
            for sc in 'AB':
                prior=np.empty((0,2),np.int64); previous=None; first=None
                for j in stages:
                    stage=f'S{j}' if mode=='progressive' else 'Block'; key=f'{model}/{mode}/scenario_{sc}/{stage}'
                    folder=root/'reports'/('synthetic_generation' if model=='T6' and mode=='progressive' else f'synthetic_control_experiments/{model}/{mode}')/f'scenario_{sc}'/stage
                    mpath=folder/'manifest.json'; h=sha(mpath); require(h==PINS[key],f'Completed experiment manifest differs: {key}')
                    m=read_json(mpath); manifest_hashes[key]=h; prov=m['provenance']; old=model=='T6' and mode=='progressive'
                    if old:
                        require(m['protocol']=='synthetic_dual_scenario_generation_v1','Unexpected original protocol')
                        original=prov if original is None else original; require(original==prov,'Original provenance differs')
                    else:
                        require(m['protocol']=='synthetic_control_generation_v1' and m['model']==model and m['mode']==mode.replace('_','-'),'Unexpected control protocol')
                        if common is None:
                            common=prov; train_verify(root,model,prov); real[model]=real_bundle(root,model,prov)
                        require(prov==common,'Control provenance differs within model')
                    require(m['scenario']==sc and m['stage']==j and m['weights_frozen'] is True and m['ground_truth_available'] is False,'Stage identity mismatch')
                    require(m['previous_manifest_sha256']==previous,'Broken stage chain')
                    require(m['real_users']==n and m['real_edges']==e and m['synthetic_users']==GROUP*j,'Population mismatch')
                    require(m['context_edges']==e+len(prior),'Context count mismatch')
                    path=folder/'selected_edges.npz'; require(sha(path)==m['selected_edges_sha256'],'Edge archive hash mismatch')
                    with np.load(path,allow_pickle=False) as d:
                        require(set(d.files)=={'node_ids','pairs','logits','category_index'},'Invalid archive fields')
                        ids,p,l,c=[d[k] for k in ('node_ids','pairs','logits','category_index')]
                    if model not in real: real[model]=real_bundle(root,model,prov)
                    boundary,N,counts,ks=stage_design(n,mode,j,sc)
                    expected_ids=np.concatenate([real[model][0],np.asarray([f'synthetic:{i:05d}' for i in range(GROUP*j)])])
                    require(np.array_equal(ids,expected_ids) and len(set(ids))==N,'Node ID mapping mismatch')
                    require(p.dtype==np.int64 and p.shape==(sum(ks),2) and l.dtype==np.float32 and l.shape==c.shape==(len(p),) and np.isfinite(l).all(),'Invalid edge arrays')
                    require(np.all((p>=0)&(p<N)) and np.all(p[:,0]!=p[:,1]) and len(np.unique(keys(p,N)))==len(p),'Invalid edges')
                    u,v=p.T; un=u>=boundary; vn=v>=boundary
                    require(np.all(un|vn),'Non-new endpoints')
                    expected_cat=np.where(un & vn,2,np.where(un,np.where(v<n,4,1),np.where(u<n,3,0)))
                    require(np.array_equal(c,expected_cat) and np.array_equal(np.bincount(c,minlength=5),ks),'Category budget mismatch')
                    with (folder/'category_summary.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
                    require(len(rows)==len(m['categories'])==5,'Category summary length mismatch')
                    for i,(r,q) in enumerate(zip(rows,m['categories'])):
                        pp=p[c==i]; ll=l[c==i]; kk=keys(pp,N); require(q['category']==r['category']==CATS[i] and q['candidates']==counts[i] and q['selected']==ks[i],'Category summary mismatch')
                        require(q['distinct_sources']==len(np.unique(pp[:,0])) and q['distinct_targets']==len(np.unique(pp[:,1])),'Distinct endpoint counts mismatch')
                        require(np.all(ll[:-1]>=ll[1:]) and np.all(kk[:-1][ll[:-1]==ll[1:]]<kk[1:][ll[:-1]==ll[1:]]),'Ranking/tie order invalid')
                        for k in ['candidates','selected','distinct_sources','distinct_targets']: require(int(r[k])==q[k],'CSV counts mismatch')
                        if 'selection_source' in q: require(r['selection_source']==q['selection_source'],'CSV selection source mismatch')
                        if len(ll):
                            require(float(r['min_logit'])==q['min_logit']==float(ll.min()) and float(r['max_logit'])==q['max_logit']==float(ll.max()),'Logit range mismatch')
                            score_rows.append(dict(model=model,mode=mode,scenario=sc,stage=stage,category=CATS[i],candidates=counts[i],selected=len(ll),min_logit=float(ll.min()),median_logit=float(np.median(ll)),mean_logit=float(ll.astype(float).mean()),max_logit=float(ll.max())))
                    prior=np.concatenate([prior,p]); require(len(np.unique(keys(prior,N)))==len(prior),'Repeated cumulative edges')
                    syn=prior[np.all(prior>=n,axis=1)]-n; mixed=prior[np.logical_xor(prior[:,0]<n,prior[:,1]<n)]
                    require(len(syn)==[12258,49040,110344][j-1] and len(mixed)==(2*budget(n*GROUP)*j if sc=='B' else 0),'Cumulative budget mismatch')
                    require(m['new_edges']==len(p) and m['cumulative_synthetic_edges']==len(syn) and m['cumulative_mixed_edges']==len(mixed) and m['total_edges']==e+len(prior),'Manifest count mismatch')
                    if sc=='B' and (j==1 or mode=='single_block'):
                        a=configs[(model,mode,'A')]['first']
                        require(np.array_equal(p[c<3],a[0]) and np.array_equal(l[c<3],a[1]),'A/B initial selection differs')
                        if not old: require(m['reused_A_manifest_sha256']==a[2],'Reused A provenance mismatch')
                    elif not old: require(m['reused_A_manifest_sha256'] is None,'Unexpected reuse')
                    if first is None: first=(p[c<3].copy(),l[c<3].copy(),h)
                    cov=coverage(n,GROUP*j,syn,mixed,real[model][1]); stage_rows.append(dict(model=model,mode=mode,scenario=sc,stage=stage,synthetic_users=GROUP*j,synthetic_edges=len(syn),mixed_edges=len(mixed),total_context_edges=e+len(prior),**cov))
                    previous=h; print(f'[AUDIT OK] {key}: {len(syn):,} synthetic; {len(mixed):,} mixed',flush=True)
                configs[(model,mode,sc)]=dict(syn=syn,mixed=mixed,first=first,coverage=cov)
        if original is not None:
            require(common['real_input_sha256']==original['real_input_sha256'] and common['weights_sha256']==original['weights_sha256'] and common['original_reference_plan_sha256']==original['plan_sha256'],'T6 reference mismatch')
            for k,v in common['shared_feature_sha256'].items(): require(original['shared_artifacts'][k]==v,'Feature provenance mismatch')
            require(original['shared_artifacts']['checkpoint_sha256']==common['training_files_sha256']['graphsage_synthetic_transfer.pt'],'Original checkpoint mismatch')
        if model=='T5': features=common['shared_feature_sha256']
        else: require(features==common['shared_feature_sha256'],'T5/T6 feature provenance differs')
    require(manifest_hashes==PINS,'Incomplete experiment audit')
    ids5,p5=real['T5']; ids6,p6=real['T6']; require(np.array_equal(ids5,ids6[:len(ids5)]) and np.all(np.isin(keys(p5,len(ids6)),keys(p6,len(ids6)))),'Real snapshots not cumulative')
    return real,configs,stage_rows,score_rows


def coverage(n,s,syn,mixed,real):
    a=np.bincount(syn.ravel(),minlength=s)>0
    b=np.bincount(mixed[mixed>=n]-n,minlength=s)>0
    r=np.bincount(real.ravel(),minlength=n)>0; rm=np.bincount(mixed[mixed<n],minlength=n)>0
    return dict(synthetic_with_synthetic_links=int(a.sum()),synthetic_with_mixed_links=int(b.sum()),
                synthetic_only=int((a&~b).sum()),mixed_only=int((b&~a).sum()),both=int((a&b).sum()),
                synthetic_isolated=int((~(a|b)).sum()),synthetic_with_any_links=int((a|b).sum()),
                synthetic_coverage=float(a.mean()),any_coverage=float((a|b).mean()),real_with_mixed_links=int(rm.sum()),
                previously_isolated_real_connected=int((rm&~r).sum()))


def degree_metrics(n,p):
    ind=np.bincount(p[:,1],minlength=n); out=np.bincount(p[:,0],minlength=n); d=ind+out; sd=np.sort(d); e=len(p); k=math.ceil(n*.01); nz=int(np.count_nonzero(d))
    return d,dict(nodes=n,directed_edges=e,density=e/(n*(n-1)) if n>1 else 0,mean_total_degree=float(d.mean()),median_total_degree=float(np.median(d)),max_in_degree=int(ind.max()),max_out_degree=int(out.max()),max_total_degree=int(d.max()),nonisolated_nodes=nz,isolated_nodes=n-nz,user_coverage=nz/n,top_one_percent_users=k,top_one_percent_degree_share=float(sd[-k:].sum()/d.sum()) if e else 0,total_degree_gini=float(2*np.dot(np.arange(1,n+1,dtype=float),sd)/(n*d.sum())-(n+1)/n) if e else 0)


def clustering_exact(adj):
    # Orient by (undirected degree, node index), count each triangle once.
    degree=np.diff(adj.indptr); i,j=adj.nonzero(); mask=(degree[i]<degree[j])|((degree[i]==degree[j])&(i<j)); i,j=i[mask],j[mask]
    U=csr_matrix((np.ones(len(i),dtype=np.int64),(i,j)),shape=adj.shape)
    # Bound peak memory: the two-hop sparse products may be much denser than U.
    UT=U.T.tocsr(); tri=np.zeros(len(degree),dtype=np.int64); triangles=0
    for start in range(0,len(degree),256):
        stop=min(start+256,len(degree)); block=U[start:stop]
        if not block.nnz: continue
        T=(block@U).multiply(block); M=(UT[start:stop]@U).multiply(block)
        tri[start:stop]+=np.asarray(T.sum(axis=1)).ravel()+np.asarray(M.sum(axis=1)).ravel()
        tri+=np.asarray(T.sum(axis=0)).ravel(); triangles+=int(T.sum())
    require(int(tri.sum())==3*triangles,'Triangle count inconsistency')
    denom=degree.astype(float)*(degree-1); vals=np.divide(2*tri,denom,out=np.zeros(len(degree)),where=denom>0)
    require(np.all((vals>=0)&(vals<=1+1e-12)),'Invalid clustering')
    return float(vals.mean())


def topology(n,p):
    d,r=degree_metrics(n,p); a=csr_matrix((np.ones(len(p),dtype=np.int8),(p[:,0],p[:,1])),shape=(n,n)); adj=a.maximum(a.T)
    nc,lab=connected_components(adj,directed=False); sizes=np.bincount(lab); largest=int(sizes.argmax()); lcc=np.flatnonzero(lab==largest)
    sources=np.sort(np.random.default_rng(SEED).choice(lcc,size=min(PATH_SOURCES,len(lcc)),replace=False)); dist=shortest_path(adj,directed=False,unweighted=True,indices=sources,method='D')[:,lcc]
    means=dist.sum(axis=1)/max(1,len(lcc)-1)
    cl=clustering_exact(adj)
    # Canonical edge insertion order ensures deterministic Louvain for a fixed library version.
    g=nx.Graph(); g.add_nodes_from(range(n)); u,v=adj.nonzero(); g.add_edges_from(zip(u[u<v].tolist(),v[u<v].tolist()))
    communities=nx.community.louvain_communities(g,seed=SEED,resolution=1) if g.number_of_edges() else [{i} for i in range(n)]
    mod=nx.community.modularity(g,communities,resolution=1) if g.number_of_edges() else 0.
    reciprocal=a.multiply(a.T).nnz
    r.update(undirected_edges=adj.nnz//2,weak_components=nc,largest_weak_component_nodes=len(lcc),largest_weak_component_fraction=len(lcc)/n,reciprocal_directed_edges=reciprocal,edge_reciprocity=reciprocal/len(p) if len(p) else 0,average_clustering_undirected=cl,modularity_louvain_undirected=mod,louvain_communities=len(communities),avg_shortest_path_estimate_on_undirected_lcc=float(means.mean()),shortest_path_source_mean_std=float(means.std(ddof=1)) if len(means)>1 else 0.,shortest_path_sampled_sources=len(sources))
    return r,d


def csv_out(path,rows):
    require(bool(rows),'Empty CSV')
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def analyze(root,out,verified):
    real,configs,stages,scores=verified; out=Path(out); require(not out.exists(),f'Output already exists: {out}')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.control_analysis_',dir=out.parent) as tmp:
        tmp=Path(tmp); tables=[]; degrees={}; syn_results={}; labels=[]; overlaps=[]; sets={}; mixed_overlap=[]; cache={}
        def add(model,mode,sc,scope,p,n):
            tag=f'Real {model}' if scope=='real' else label(model,mode,sc)+(' mixed' if scope=='mixed' else '')
            cachekey=(n,hashlib.sha256(np.sort(keys(p,n)).tobytes()).hexdigest())
            if cachekey not in cache:
                print(f'[METRICS] {tag}: {n:,} nodes, {len(p):,} directed edges (CPU)',flush=True)
                cache[cachekey]=topology(n,p)
            else: print(f'[METRICS REUSED] {tag}: identical directed edge set',flush=True)
            r,d=cache[cachekey]; tables.append(dict(model=model,mode=mode,scenario=sc,scope=scope,network=tag,**r)); degrees[tag]=d
            print(f'[METRICS OK] {tag}: {r["nonisolated_nodes"]:,}/{n:,} non-isolated; reciprocity={r["edge_reciprocity"]:.4f}; Gini={r["total_degree_gini"]:.4f}',flush=True)
            return r
        for model,(ids,p) in real.items(): add(model,'observed','-','real',p,len(ids))
        for (model,mode,sc),x in configs.items():
            name=label(model,mode,sc); labels.append(name); sets[name]=np.sort(keys(x['syn'],SYN)); syn_results[name]=add(model,mode,sc,'synthetic',x['syn'],SYN)
            if sc=='B':
                ids,p=real[model]; n=len(ids); add(model,mode,sc,'mixed',np.concatenate([p,x['syn']+n,x['mixed']]),n+SYN)
        for a in labels:
            for b in labels:
                c=int(np.intersect1d(sets[a],sets[b],assume_unique=True).size); union=len(sets[a])+len(sets[b])-c
                overlaps.append(dict(network_1=a,network_2=b,common_edges=c,union_edges=union,jaccard=c/union,shared_fraction_of_first=c/len(sets[a])))
        for model in MODELS:
            n=MODELS[model][1]; a=configs[model,'progressive','B']['mixed']; b=configs[model,'single_block','B']['mixed']; c=int(np.intersect1d(keys(a,n+SYN),keys(b,n+SYN),assume_unique=True).size); mixed_overlap.append(dict(model=model,common_edges=c,union_edges=len(a)+len(b)-c,jaccard=c/(len(a)+len(b)-c)))
        cov=[dict(model=m,mode=mode,scenario=sc,**x['coverage']) for (m,mode,sc),x in configs.items()]
        csv_out(tmp/'network_metrics.csv',tables); csv_out(tmp/'stage_coverage.csv',stages); csv_out(tmp/'synthetic_user_coverage.csv',cov); csv_out(tmp/'edge_overlap.csv',overlaps); csv_out(tmp/'mixed_edge_overlap.csv',mixed_overlap); csv_out(tmp/'score_summary.csv',scores)
        dist=[]
        for name,d in degrees.items():
            vals,cnt=np.unique(d,return_counts=True)
            dist.extend(dict(network=name,total_degree=int(v),nodes=int(c)) for v,c in zip(vals,cnt))
        csv_out(tmp/'degree_distribution.csv',dist)
        plot_all(tmp,tables,labels,overlaps,cov,degrees)
        manifest=dict(protocol='synthetic_control_analysis_v1',source_manifests=PINS,analysis_code_sha256=sha(__file__),environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,networkx=nx.__version__,matplotlib=matplotlib.__version__),seed=SEED,path_sources=PATH_SOURCES,projection='simple undirected, reciprocal arcs collapsed; clustering includes isolates; Louvain resolution 1, canonical edge insertion order',path_method='mean of uniform sampled source distances within largest weak component, self excluded',reciprocity='fraction of directed arcs with reverse arc present',top_one_percent='ceil(0.01*N) users; share of total directed degree (edge ends)',ground_truth_available=False,model_training_performed=False,scoring_performed=False,source_audit='pinned completed stage manifests, edge archive hashes, budgets, ranks, real bundles, training files; no local generator source hash gate',files={p.name:sha(p) for p in sorted(tmp.iterdir()) if p.is_file()})
        (tmp/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        require(not out.exists(),'Output appeared during analysis'); tmp.rename(out)
    print(f'[CONTROL ANALYSIS COMPLETE] {out}',flush=True)


def plot_all(out,rows,labels,overlaps,cov,degrees):
    unique=['T5 Prog. A','T5 Prog. B','T5 Block A','T6 Prog. A','T6 Prog. B','T6 Block A']
    refs=['Real T5','Real T6']; names=refs+unique
    by={r['network']:r for r in rows}
    shown=lambda s:s.replace('Block A','Block A/B')
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/name,dpi=180,bbox_inches='tight'); plt.close(fig)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def bar_metric(ax,metric,title,scale=1):
        values=[by[x][metric]*scale for x in names]; bars=ax.bar(range(len(names)),values); ax.set_xticks(range(len(names)),[shown(x) for x in names],rotation=35,ha='right'); ax.set_title(title); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True); ax.bar_label(bars,fmt='%.2f' if scale==100 else '%.3f',fontsize=8,padding=2); ax.set_ylim(0,max(values)*1.17 if max(values) else 1)
    fig,ax=plt.subplots(2,2,figsize=(13,9));
    for a,metric,title,scale in [(ax[0,0],'user_coverage','Non-isolated users (%)',100),(ax[0,1],'total_degree_gini','Total degree Gini',1),(ax[1,0],'edge_reciprocity','Reciprocal directed edges (%)',100),(ax[1,1],'top_one_percent_degree_share','Top 1% share of total degree (%)',100)]: bar_metric(a,metric,title,scale)
    fig.suptitle('Structural comparison — real and synthetic-only networks',fontsize=15); save(fig,'structural_comparison.png')
    fig,ax=plt.subplots(figsize=(8,7)); mat=np.array([r['jaccard'] for r in overlaps]).reshape(len(labels),len(labels)); im=ax.imshow(mat,vmin=0,vmax=1,cmap='Blues'); ax.set_xticks(range(len(labels)),labels,rotation=35,ha='right'); ax.set_yticks(range(len(labels)),labels); ax.set_title('Synthetic directed edge-set Jaccard similarity');
    for i in range(len(labels)):
        for j in range(len(labels)): ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',color='white' if mat[i,j]>.6 else 'black',fontsize=9)
    fig.colorbar(im,ax=ax,shrink=.82); save(fig,'edge_overlap.png')
    fig,ax=plt.subplots(figsize=(9,5)); cats=['synthetic_only','both','mixed_only','synthetic_isolated']; captions=['Synthetic links only','Both types','Mixed links only','Isolated']; vals=np.array([[r[k] for k in cats] for r in cov]); bottom=np.zeros(len(cov));
    for i,k in enumerate(cats): ax.bar(range(len(cov)),vals[:,i],bottom=bottom,label=captions[i]); bottom+=vals[:,i]
    ax.set_xticks(range(len(cov)),labels,rotation=30,ha='right'); ax.set_ylabel('Synthetic users'); ax.set_title('Connectivity of all 9,900 synthetic users'); ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.27)); save(fig,'synthetic_user_coverage.png')
    fig,ax=plt.subplots(figsize=(9,6));
    for name in names:
        d=degrees[name]; vals,cnts=np.unique(d,return_counts=True); ccdf=np.cumsum(cnts[::-1])[::-1]/len(d); mask=vals>0; ax.step(vals[mask],ccdf[mask],where='post',label=shown(name))
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Total directed degree'); ax.set_ylabel('Fraction of all nodes with degree ≥ x'); ax.set_title('Degree CCDF (isolates included in denominator)'); ax.legend(fontsize=8); ax.grid(alpha=.2); save(fig,'degree_ccdf.png')
    mixed_names=refs+[x for x in by if x.endswith('mixed')]; fig,ax=plt.subplots(2,2,figsize=(12,8));
    for a,metric,title,scale in [(ax[0,0],'user_coverage','Non-isolated users (%)',100),(ax[0,1],'edge_reciprocity','Reciprocal directed edges (%)',100),(ax[1,0],'average_clustering_undirected','Average clustering',1),(ax[1,1],'modularity_louvain_undirected','Louvain modularity',1)]:
        values=[by[x][metric]*scale for x in mixed_names]; bars=a.bar(range(len(values)),values); a.set_xticks(range(len(values)),[x.replace(' B mixed',' B') for x in mixed_names],rotation=30,ha='right'); a.set_title(title); a.bar_label(bars,fmt='%.2f' if scale==100 else '%.3f',fontsize=8,padding=2); a.set_ylim(0,max(values)*1.18 if max(values)>0 else 1); a.grid(axis='y',alpha=.2); a.set_axisbelow(True)
    fig.suptitle('Observed real graphs and complete mixed networks',fontsize=15); save(fig,'mixed_network_comparison.png')


def self_test():
    rng=np.random.default_rng(SEED)
    for n in (1,5,20,60):
        for density in (.03,.3,.85):
            mat=rng.random((n,n))<density; np.fill_diagonal(mat,False); p=np.column_stack(np.where(mat)).astype(np.int64); g=nx.DiGraph(); g.add_nodes_from(range(n)); g.add_edges_from(p.tolist()); und=g.to_undirected()
            r,d=topology(n,p); require(abs(r['average_clustering_undirected']-nx.average_clustering(und))<1e-12,'Clustering mismatch'); require(r['nonisolated_nodes']==n-len(list(nx.isolates(g))),'Coverage mismatch'); require(r['reciprocal_directed_edges']==sum(g.has_edge(v,u) for u,v in g.edges()),'Reciprocity mismatch'); require(r['largest_weak_component_nodes']==max(map(len,nx.weakly_connected_components(g))),'LCC mismatch')
            lcc=max(nx.connected_components(und),key=len); src=np.sort(np.random.default_rng(SEED).choice(sorted(lcc),size=min(PATH_SOURCES,len(lcc)),replace=False)); v=np.mean([sum(nx.single_source_shortest_path_length(und,int(s)).values())/max(1,len(lcc)-1) for s in src]); require(abs(v-r['avg_shortest_path_estimate_on_undirected_lcc'])<1e-12,'Path mismatch')
    for n in (23512,27002):
        for sc in 'AB':
            k=np.sum([stage_design(n,'progressive',j,sc)[3] for j in (1,2,3)],axis=0); b=stage_design(n,'single_block',3,sc)[3]; require(sum(k[:3])==b[2]==110344 and list(k[3:])==b[3:],'Budget mismatch')
    print('[CONTROL ANALYSIS SELF-TEST OK] Exact clustering, reciprocity, coverage, components, sampled paths and budgets. No project data read.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--self-test',action='store_true'); g.add_argument('--verify-only',action='store_true'); g.add_argument('--analyze',action='store_true'); p.add_argument('--project-root',type=Path,default=ROOT); p.add_argument('--output-dir',type=Path); a=p.parse_args()
    if a.self_test: self_test(); return
    out=a.output_dir or a.project_root/'reports/synthetic_control_analysis'
    if a.analyze: require(not out.exists(),f'Output already exists: {out}')
    verified=audit(a.project_root); print('[CONTROL INPUTS OK] All 16 completed stages verified. No scoring or training.',flush=True)
    if a.analyze: analyze(a.project_root,out,verified)


if __name__=='__main__': main()
