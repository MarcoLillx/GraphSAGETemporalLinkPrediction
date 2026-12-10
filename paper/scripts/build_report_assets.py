#!/usr/bin/env python3
"""Generate LaTeX-ready figures and tables from FROZEN held-out test reports.

Usage from project root:
    python paper/scripts/build_report_assets.py

Reads only paper/data/{comparison,category_metrics,sampled_binary_metrics,
network_properties}.csv + experiment.json; never accesses model files,
raw test edges, checkpoint weights, or the user's synthetic datasets.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
DATA, FIG, TABLE = PAPER/'data', PAPER/'figures', PAPER/'tables'
MODEL_ORDER=('graphsage','graphsage_popularity')
MODEL_NAMES={'graphsage':'GraphSAGE', 'graphsage_popularity':'GraphSAGE + popularity'}
COLORS={'graphsage':'#256187','graphsage_popularity':'#BD7138'}
CATS=['old->new','new->old','new->new']
CAT_NAMES=['Old → New','New → Old','New → New']


def read_csv(name):
    with (DATA/name).open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def getnum(r,k):
    return float(r[k])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def err(message):
    raise ValueError(f'Report integrity: {message}')


def save(fig, slug):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/(slug+'.pdf'),bbox_inches='tight',metadata={'Creator':'GraphSAGETemporalLinkPrediction frozen reporting'})
    fig.savefig(FIG/(slug+'.png'),dpi=200,bbox_inches='tight')
    plt.close(fig)


def barlabels(ax, patches, formatter):
    for p in patches:
        ax.annotate(formatter(p.get_height()),(p.get_x()+p.get_width()/2,p.get_height()),
                    xytext=(0,5),textcoords='offset points',ha='center',va='bottom',fontsize=10)


def draw_diagram():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig,ax=plt.subplots(figsize=(12,3.8))
    ax.set_xlim(0,12);ax.set_ylim(0,4);ax.axis('off')
    boxes=[
      (0.25,1.3,1.9,1.35,'User-post features\nDistilBERT\n768 dimensions','#E9F1F6'),
      (2.65,1.3,2.1,1.35,'Directed mean\nGraphSAGE (in/out)\n2 layers: 128, 128','#DCE9F4'),
      (5.25,1.3,2.2,1.35,'Ordered pair\n[zᵤ, zᵥ, |Δ|, zᵤ⊙zᵥ]\n512 dimensions','#E8F0E7'),
      (8.05,1.3,1.7,1.35,'MLP: 128 → 1\ndirected logit','#F2E9DC'),
      (10.35,1.3,1.45,1.35,'Global\nTop-K','#F2EBF4')
    ]
    for x,y,w,h,t,c in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.1,rounding_size=0.12',
                                    facecolor=c,edgecolor='#5C6973',linewidth=1.2))
        ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=10,linespacing=1.25)
    for x1,x2 in [(2.25,2.55),(4.85,5.15),(7.55,7.95),(9.85,10.25)]:
        ax.add_patch(FancyArrowPatch((x1,1.975),(x2,1.975),arrowstyle='-|>',mutation_scale=12,
                                     color='#4D5962',linewidth=1.35))
    ax.text(8.9,3.48,'Popularity variant only',fontsize=10,ha='center',color='#975329',weight='bold')
    ax.text(8.9,3.0,'log(1 + target historical in-degree)',fontsize=9.6,ha='center')
    ax.add_patch(FancyArrowPatch((8.9,2.85),(8.9,2.72),arrowstyle='-|>',mutation_scale=12,
                                 color='#975329',linewidth=1.4))
    ax.text(6.6,0.6,'Ordered input (u, v): score(u → v) may differ from score(v → u).',
            ha='center',fontsize=10,color='#34495E')
    save(fig,'architecture_graphsage_directed')


def draw_temporal_protocol():
    from matplotlib.patches import Rectangle,Patch
    fig,ax=plt.subplots(figsize=(11.8,3.55))
    stages=[
       ('Stage 1', ['T','V','—','—','R']),
       ('Stage 2', ['T','T','V','—','R']),
       ('Stage 3', ['T','T','T','V','R']),
       ('Final refit', ['T','T','T','T','TEST'])
    ]
    palette={'T':'#D4E5DC','V':'#F2DBBA','R':'#E3E7EA','—':'#F3F4F5','TEST':'#DDCCDA'}
    cols=['2016–21 → 2022','2022 → 2023','2023 → 2024','2024 → Jan–Jul 25','Jan–Jul 25 → Jul 25']
    ax.set_xlim(-.15,5.2);ax.set_ylim(-.35,4.55);ax.axis('off')
    for i,c in enumerate(cols):ax.text(i+.48,4.22,c,fontsize=9.6,ha='center',va='center')
    for j,(stage,modes) in enumerate(stages):
        y=3-j
        ax.text(-.09,y+.4,stage,fontsize=10,ha='right',va='center')
        for i,k in enumerate(modes):
            ax.add_patch(Rectangle((i,y),.95,.8,edgecolor='#A6B0B5',linewidth=.75,facecolor=palette[k]))
            ax.text(i+.47,y+.4,{'T':'Train','V':'Val.','R':'Reserved','—':'—','TEST':'Final test'}[k],
                    fontsize=9,ha='center',va='center')
    ax.text(2.5,-.24,'Every training stage restarts with new weights. Final test excluded from selection.',fontsize=9.6,ha='center')
    save(fig,'temporal_protocol_expanding_window')


def write_tables(cmp, cats, sampled, props):
    TABLE.mkdir(parents=True,exist_ok=True)
    lines=[r'\begin{table}[htbp]',r'\centering',r'\small',r'\caption{Held-out temporal test. MAP and MAP@K are macro-averaged over positive sources; global precision and recall refer to the Top-100,000 predictions.}',r'\label{tab:test-main}',r'\begin{tabular}{lrr}',r'\toprule',r'Metric & GraphSAGE & GraphSAGE + popularity \\',r'\midrule']
    records=[('Full MAP','map_full_destinations','%.6f'),('MAP@10','map_at_10','%.6f'),('MAP@100','map_at_100','%.6f'),('Observed links in global Top-100,000','global_top_links_true_positives','%d'),('Global Top-100,000 precision','global_precision_at_top_links','%.3f\\%%'),('Global Top-100,000 recall','global_recall_at_top_links_cohort','%.3f\\%%'),('Global Top-100,000 F1','global_f1_at_top_links','%.3f\\%%')]
    for label,key,fmt in records:
        vals=[]
        for model in MODEL_ORDER:
            val=float(cmp[model][key])
            if key=='global_top_links_true_positives': val=int(val)
            if '%%' in fmt: val*=100
            vals.append(fmt%val)
        lines.append(f'{label} & {vals[0]} & {vals[1]} '+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (TABLE/'test_ranking.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')

    lines=[r'\begin{table}[htbp]',r'\centering',r'\small',r'\caption{Category-restricted MAP, averaged over sources with at least one positive link within that category. These values are not interchangeable with full MAP.}',r'\label{tab:category-map}',r'\begin{tabular}{lrr}',r'\toprule',r'Category & GraphSAGE & GraphSAGE + popularity \\',r'\midrule']
    for key,label in zip(CATS,['Old $\\to$ new','New $\\to$ old','New $\\to$ new']):
        lines.append(f'{label} & {float(cats["graphsage",key]["map_on_positive_sources"]):.6f} & {float(cats["graphsage_popularity",key]["map_on_positive_sources"]):.6f} '+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (TABLE/'test_categories.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')

    keys=[('Historical','history'),('Observed','actual_test'),('GraphSAGE','predicted_graphsage'),('GraphSAGE + popularity','predicted_graphsage_popularity')]
    lines=[r'\begin{table}[htbp]',r'\centering',r'\scriptsize',r'\caption{Topology metrics use the undirected projection; mean path length is estimated from 32 BFS sources in the largest component. Each predicted graph adds 100,000 directed edges.}',r'\label{tab:topology}',r'\begin{tabular}{lrrrrr}',r'\toprule',r'Graph & Directed edges & Mean degree & Est. path & Modularity & Clustering \\',r'\midrule']
    for label,key in keys:
        row=props[key]
        clean_label=label
        lines.append(f'{clean_label} & {int(row["directed_edges"]):,} & {float(row["mean_total_degree"]):.3f} & {float(row["avg_shortest_path_estimate_on_undirected_lcc"]):.3f} & {float(row["modularity_louvain_undirected"]):.4f} & {float(row["avg_clustering_undirected"]):.4f} '+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (TABLE/'test_topology.tex').write_text('\n'.join(lines).replace('1,','1\\,')+'\n',encoding='utf-8')

    lines=[r'\begin{table}[htbp]',r'\centering',r'\small',r'\caption{Balanced 1:1 binary diagnostic with 10,000 positive and 10,000 negative pairs; F1 uses a fixed zero-logit threshold. This does not reflect population prevalence.}',r'\label{tab:sampled}',r'\begin{tabular}{lrr}',r'\toprule',r'Sampled metric & GraphSAGE & GraphSAGE + popularity \\',r'\midrule']
    for label,key in [('ROC-AUC','roc_auc_sampled'),('Average Precision','average_precision_sampled'),('Precision','precision_sampled'),('Recall','recall_sampled'),('F1','f1_sampled')]:
        lines.append(f'{label} & {float(sampled["graphsage"][key]):.4f} & {float(sampled["graphsage_popularity"][key]):.4f} '+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (TABLE/'sampled_binary.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    cmp={r['model']:r for r in read_csv('comparison.csv')}
    cats={(r['model'],r['category']):r for r in read_csv('category_metrics.csv')}
    sampled={r['model']:r for r in read_csv('sampled_binary_metrics.csv')}
    props={r['graph']:r for r in read_csv('network_properties.csv')}
    meta=json.loads((DATA/'experiment.json').read_text(encoding='utf-8'))
    lock=json.loads((DATA/'source_sha256.lock.json').read_text(encoding='utf-8'))
    for filename,expected in lock['files'].items():
        if sha(DATA/filename)!=expected:err(f'Source SHA-256 mismatch: {filename}')
    if set(cmp)!=set(MODEL_ORDER): err('Unexpected or missing model comparison rows')
    if meta['phase']!='FINAL HELD-OUT TEST, no training or tuning': err('Unexpected experimental phase')
    if meta['transition']!='Jan-Jul_25__to__Jul_25': err('Unexpected held-out test transition')
    if meta['selection_protocol']!='global directed logits top-L, no category quotas':err('Ranking policy differs from frozen selection')
    if meta['top_links_budget']!=100000 or meta['sources']!=27002:err('Unexpected budget/source count')
    for model in MODEL_ORDER:
        for k in ('map_full_destinations','global_top_links_true_positives'):
            if not np.isclose(float(cmp[model][k]),float(meta['models'][model]['ranking_metrics'][k]),rtol=0,atol=1e-12):err(f'Metric mismatch {model}/{k}')
        for cat in CATS:
            if not np.isclose(float(cats[model,cat]['map_on_positive_sources']),float(next(r['map_on_positive_sources'] for r in meta['category_metrics'] if r['model']==model and r['category']==cat)),rtol=0,atol=1e-12):err('Category MAP mismatch')
    for model in MODEL_ORDER:
        if sum(int(cats[model,c]['positives_observed']) for c in CATS)!=int(meta['positive_edges']):
            err(f'Positive-category totals mismatch: {model}')
        if sum(int(cats[model,c]['eligible_candidates']) for c in CATS)!=int(meta['candidates_scored_per_model']):
            err(f'Incomplete candidate space: {model}')
        if int(cmp[model]['global_top_links_returned'])!=meta['top_links_budget']:
            err(f'Incompatible global Top-K: {model}')
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.labelcolor':'#344455',
                         'text.color':'#263646','axes.titleweight':'bold',
                         'figure.facecolor':'white','savefig.facecolor':'white'})
    # MAP full-destinations.
    fig,ax=plt.subplots(figsize=(7.1,3.55))
    vals=[getnum(cmp[m],'map_full_destinations') for m in MODEL_ORDER]
    patches=ax.barh([1,0],vals,color=[COLORS[m] for m in MODEL_ORDER],height=.49)
    ax.set_yticks([1,0],[MODEL_NAMES[m] for m in MODEL_ORDER]);ax.set_xlim(0,max(vals)*1.24)
    for p,v in zip(patches,vals):ax.text(v+max(vals)*.015,p.get_y()+p.get_height()/2,f'{v:.6f}',va='center',fontsize=11)
    ax.set_xlabel('Full MAP (positive sources)')
    ax.set_title('Held-out test: ranking quality')
    ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout();save(fig,'test_map')
    # Hits.
    fig,ax=plt.subplots(figsize=(7.1,3.55))
    hits=[int(cmp[m]['global_top_links_true_positives']) for m in MODEL_ORDER]
    patches=ax.bar([0,1],hits,color=[COLORS[m] for m in MODEL_ORDER],width=.48)
    ax.set_xticks([0,1],[MODEL_NAMES[m] for m in MODEL_ORDER]);ax.set_ylabel('Observed positive links')
    ax.set_title('Held-out test: global Top-100,000 hits')
    ax.set_ylim(0,max(hits)*1.19);barlabels(ax,patches,lambda v:f'{v:,.0f}')
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout();save(fig,'test_top100k_hits')
    # category MAP.
    fig,ax=plt.subplots(figsize=(9.0,4.2))
    x=np.arange(3);w=.34
    for i,model in enumerate(MODEL_ORDER):
        heights=[float(cats[model,c]['map_on_positive_sources']) for c in CATS]
        ax.bar(x+(i-.5)*w,heights,w,color=COLORS[model],label=MODEL_NAMES[model])
    ax.set_xticks(x,CAT_NAMES);ax.set_ylabel('Category MAP (positive sources)')
    ax.set_title('Held-out test: ranking by edge category')
    ax.legend(loc='upper left',frameon=False)
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout();save(fig,'test_category_map')
    # global selected composition.
    fig,ax=plt.subplots(figsize=(8.25,3.6))
    cols=['#3A80AA','#B46B35','#7D6DAF']
    for pos,model in enumerate(MODEL_ORDER):
        offset=0
        for cat,color in zip(CATS,cols):
            value=int(cmp[model][f'global_top_links_{cat}_selected'])
            ax.barh(pos,value,left=offset,height=.49,color=color,label=CAT_NAMES[CATS.index(cat)] if pos==0 else None)
            if value>12000:ax.text(offset+value/2,pos,f'{value:,}',va='center',ha='center',fontsize=10,color='white',weight='bold')
            offset+=value
    ax.set_yticks([0,1],[MODEL_NAMES[m] for m in MODEL_ORDER]);ax.invert_yaxis()
    ax.set_xlim(0,100000);ax.set_xlabel('Selected links in global Top-100,000')
    ax.set_title('Category composition of global predictions')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.4),ncol=3,frameon=False)
    fig.tight_layout();save(fig,'test_top100k_categories')
    # topology: plot two metrics at a time separately for legibility
    for key,label,slug in [
        ('modularity_louvain_undirected','Louvain modularity','test_modularity'),
        ('avg_clustering_undirected','Mean clustering coefficient','test_clustering'),
        ('avg_shortest_path_estimate_on_undirected_lcc','Estimated path length (LCC, 32 BFS)','test_shortest_path'),
        ('isolated_nodes_undirected','Isolated nodes (undirected projection)','test_isolates')]:
        models=[('actual_test','Observed','#557F5A'),('predicted_graphsage','GraphSAGE',COLORS['graphsage']),
                ('predicted_graphsage_popularity','GraphSAGE + popularity',COLORS['graphsage_popularity'])]
        vs=[float(props[k][key]) for k,_,_ in models]
        fig,ax=plt.subplots(figsize=(7.75,3.6))
        bars=ax.bar([s for _,s,_ in models],vs,color=[c for _,_,c in models],width=.54)
        max_v=max(vs);ax.set_ylim(0,max_v*1.22)
        barlabels(ax,bars,(lambda v:f'{v:,.0f}') if key=='isolated_nodes_undirected' else lambda v:f'{v:.3f}')
        ax.set_ylabel(label);ax.set_title('Held-out test: '+label.lower())
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        fig.tight_layout();save(fig,slug)
    draw_diagram()
    draw_temporal_protocol()
    write_tables(cmp,cats,sampled,props)
    inputs={p.name:sha(p) for p in sorted(DATA.iterdir()) if p.is_file()}
    outputs={str(p.relative_to(PAPER)):sha(p) for p in sorted((*FIG.iterdir(),*TABLE.iterdir())) if p.is_file()}
    report_files=[PAPER/'main.tex', PAPER/'README.md',
                  PAPER/'notes'/'SCIENTIFIC_INTERPRETATION.md',
                  PAPER/'scripts'/'build_report_assets.py',
                  PAPER/'scripts'/'select_link_examples.py']
    manifest={'description':'Reporting-only snapshot: never opens graph data or checkpoints',
              'source':'Five user-supplied final held-out Step 12B reports',
              'test_transition':meta['transition'],
              'training_checkpoint_sha256':{k:v['sha256'] for k,v in meta['checkpoint_sha256'].items()},
              'input_sha256':inputs,'generated_sha256':outputs,
              'report_source_sha256':{str(p.relative_to(PAPER)):sha(p) for p in report_files},
              'python':sys.version.split()[0], 'matplotlib':matplotlib.__version__,
              'selected_budget':100000,'seed':meta['seed']}
    (PAPER/'reporting_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(f'[OK] {len(list(FIG.glob("*.pdf")))} vector PDF figures with PNG copies and {len(list(TABLE.glob("*.tex")))} LaTeX tables. Every metric checked against experiment.json.')
    print('[OK] No checkpoint, raw graph, or raw test-label file has been opened.')

if __name__=='__main__':main()
