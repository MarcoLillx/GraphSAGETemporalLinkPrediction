"""Exact chance references for the frozen held-out evaluation.

Reads only aggregate reporting tables. No graph, original IDs, checkpoint,
individual test labels, model inference, or synthetic data is accessed.
"""
from pathlib import Path
import csv
import hashlib
import itertools
import json
import math

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, TABLES = ROOT / 'data', ROOT / 'figures', ROOT / 'tables'
MODELS = ('graphsage', 'graphsage_popularity')
CATS = ('old->new', 'new->old', 'new->new')
EXPECTED_HASHES = {
    'comparison.csv': 'cfec179b305019de6c994514b6b60735961d46334708ec799648c40091443191',
    'category_metrics.csv': 'b4085563fcea51badbd136c9116dac43d7b5cf4ff1e7bcb068a88b633396ae4c',
}

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def expected_ap(n, m):
    check(1 <= m <= n, 'Invalid candidate/positive count')
    if n == 1:
        return 1.0
    h = math.fsum(1/j for j in range(1, n+1))
    return h/n + (m-1)*(n-h)/(n*(n-1))

def self_test():
    # Enumerate every equiprobable set of positive ranks on tiny mathematical examples.
    for n in range(1, 9):
        for m in range(1, n+1):
            aps = [math.fsum(i/rank for i, rank in enumerate(ranks, 1))/m
                   for ranks in itertools.combinations(range(1, n+1), m)]
            check(math.isclose(expected_ap(n,m), math.fsum(aps)/len(aps), abs_tol=1e-14), 'AP expectation self-test failed')

def load(name):
    path = DATA / name
    check(hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED_HASHES[name], 'Frozen input hash mismatch: '+name)
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def main():
    self_test()
    r = {x['model']:x for x in load('comparison.csv')}
    c = {(x['model'],x['category']):x for x in load('category_metrics.csv')}
    check(set(r)==set(MODELS) and set(c)==set(itertools.product(MODELS,CATS)), 'Unexpected model/category set')
    keys = ('sources_evaluated','positive_sources','eligible_candidates','positives_observed')
    for cat in CATS:
        check(all(c[MODELS[0],cat][k]==c[MODELS[1],cat][k] for k in keys), 'Category populations differ')
    keys = ('sources_evaluated','positive_sources','candidate_pairs_scored','positives_cohort','global_top_links_returned')
    check(all(r[MODELS[0]][k]==r[MODELS[1]][k] for k in keys), 'Model populations differ')
    old,newold,newnew = [c[MODELS[0],cat] for cat in CATS]
    a,b = int(old['sources_evaluated']),int(newold['sources_evaluated'])
    u = int(r[MODELS[0]]['positive_sources'])
    uo = int(old['positive_sources']); un = u-uo
    po = int(old['positives_observed']); pn = int(newold['positives_observed'])+int(newnew['positives_observed'])
    n,p,l = [int(r[MODELS[0]][k]) for k in ('candidate_pairs_scored','positives_cohort','global_top_links_returned')]
    check((a,b,u,uo,un,po,pn,n,p,l)==(23512,3490,9307,6714,2593,50831,65796,176290370,116627,100000), 'Unexpected frozen test population')
    check(int(newnew['sources_evaluated'])==b and a+b==int(r[MODELS[0]]['sources_evaluated']), 'Source population mismatch')
    check([int(row['eligible_candidates']) for row in (old,newold,newnew)]==[a*b,a*b,b*(b-1)], 'Candidate counts mismatch')
    check(a*b+b*(a+b-1)==n and po+pn==p, 'Aggregate counts mismatch')
    check(max(int(newold['positive_sources']),int(newnew['positive_sources']))<=un<=min(b,int(newold['positive_sources'])+int(newnew['positive_sources'])), 'Inconsistent new-source union')
    groups=[]
    for name,nc,ns,np in [('historical',b,uo,po),('new',a+b-1,un,pn)]:
        check(ns<=np<=ns*nc and ns>0, 'Invalid group counts')
        # E[AP] is affine in the number of positives for a fixed candidate count.
        h=math.fsum(1/j for j in range(1,nc+1))
        group_map=h/nc+(np/ns-1)*(nc-h)/(nc*(nc-1))
        groups.append({'source_cohort':name,'candidates_per_source':nc,'positive_sources':ns,'positive_links':np,'expected_map':group_map})
    chance=math.fsum(g['positive_sources']*g['expected_map'] for g in groups)/u
    hits=l*p/n
    maps=[float(r[m]['map_full_destinations']) for m in MODELS]
    actual_hits=[int(r[m]['global_top_links_true_positives']) for m in MODELS]
    result={'method':'Exact expected AP under uniform random permutations per source; macro average over positive sources. Expected global hits under uniform sampling without replacement.', 'input_sha256':EXPECTED_HASHES,'groups':groups,'positive_sources':u,'random_expected_full_map':chance,'random_expected_global_hits':hits,'random_expected_global_precision':p/n,'model_results':{m:{'full_map':x,'map_over_chance':x/chance,'global_hits':y,'hits_over_chance':y/hits} for m,x,y in zip(MODELS,maps,actual_hits)}}
    (DATA/'random_reference.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    macros={'RandomFullMAP':f'{chance:.6f}','ReferenceMAPLift':f'{maps[0]/chance:.2f}','PopularityMAPLift':f'{maps[1]/chance:.2f}','RandomTopHits':f'{hits:.2f}'}
    (TABLES/'random_reference.tex').write_text(''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in macros.items()),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True})
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.15),layout='constrained')
    for ax,vals,title,fmt in [(axes[0],[chance,*maps],'(a) Full source-macro MAP','{:.6f}'),(axes[1],[hits,*actual_hits],'(b) Observed hits in global Top-100,000','{:,.0f}')]:
        bars=ax.bar(range(3),vals,color=['#8c969f','#245e7b','#bc733b'],width=.63)
        ax.set_xticks(range(3),['Random\n(expected)','GraphSAGE','GraphSAGE\n+ popularity'],fontsize=8.5)
        ax.set_ylim(0,max(vals)*1.24);ax.set_title(title,loc='left',fontweight='medium',fontsize=11);ax.grid(axis='x',visible=False)
        labels=[fmt.format(v) for v in vals]
        if ax is axes[1]: labels[0]='≈'+labels[0]
        ax.bar_label(bars,labels=labels,padding=4,fontsize=9)
    fig.suptitle('Held-out test: ranking quality',fontweight='bold',fontsize=13)
    fig.savefig(FIG/'heldout_ranking_overview.pdf',bbox_inches='tight',pad_inches=.08)
    fig.savefig(FIG/'heldout_ranking_overview.png',dpi=200,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
    print(f'[OK] Exact expectation verified by enumeration and frozen aggregate checks. Random MAP={chance:.9f}; random global hits={hits:.6f}.')

if __name__=='__main__':
    main()
