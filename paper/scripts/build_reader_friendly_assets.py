"""Create the compact performance table and readable link examples from frozen reports.
No model inference, original user IDs, graph files, or synthetic data are accessed.
"""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'; TABLES=ROOT/'tables'; FIG=ROOT/'figures'
for p in (TABLES,FIG): p.mkdir(exist_ok=True)
def read(name):
    with (DATA/name).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
models=['graphsage','graphsage_popularity']
r={x['model']:x for x in read('comparison.csv')}
b={x['model']:x for x in read('sampled_binary_metrics.csv')}
assert all(int(r[m]['candidate_pairs_scored'])==176290370 and int(r[m]['global_top_links_returned'])==100000 and int(r[m]['positives_cohort'])==116627 for m in models)
assert all(int(b[m]['positives'])==int(b[m]['negatives'])==10000 for m in models)
rows=[]
for label, key, src, fmt, scale in [
 ('Full MAP','map_full_destinations',r,'.6f',1),
 ('Observed links (Top-100K)','global_top_links_true_positives',r,',.0f',1),
 ('Precision (Top-100K)','global_precision_at_top_links',r,'.3f',100),
 ('Recall (Top-100K)','global_recall_at_top_links_cohort',r,'.3f',100),
 ('F1-score (Top-100K)','global_f1_at_top_links',r,'.3f',100),
 ('ROC-AUC','roc_auc_sampled',b,'.4f',1),
 ('F1-score','f1_sampled',b,'.4f',1)]:
    vals=[float(src[m][key]) for m in models]
    formatted=[format(v*scale,fmt)+(r'\%' if scale==100 else '') for v in vals]
    if vals[1]>vals[0]: formatted[1]=r'\textbf{'+formatted[1]+'}'
    rows.append(label+' & '+' & '.join(formatted)+r' \\')
summary=[r'\begin{tabular}{lrr}',r'\toprule',r'Metric & GraphSAGE & GraphSAGE + Popularity \\',r'\midrule',r'\multicolumn{3}{l}{\textit{Complete candidate ranking}} \\',*rows[:5],r'\midrule',r'\multicolumn{3}{l}{\textit{Balanced sample diagnostics}} \\',*rows[5:],r'\bottomrule',r'\end{tabular}']
(TABLES/'main_performance_summary.tex').write_text('\n'.join(summary)+'\n')
# Only four model-pair records are shown. The same ordered pair is retained across models.
examples=read('prediction_examples_pseudonymized.csv')
assert len(examples)==16
keys=[('graphsage',54),('graphsage_popularity',2),('graphsage',1),('graphsage_popularity',1)]
selected=[next(x for x in examples if (x['model'],int(x['global_rank']))==key) for key in keys]
assert (selected[0]['source_alias'],selected[0]['target_alias'])==(selected[1]['source_alias'],selected[1]['target_alias'])
assert [x['observed_within_test_snapshot'].lower() for x in selected]==['true','true','false','false']
assert all(x['edge_category']=='new->old' for x in selected)
# Friendly aliases are report-local labels, not actual names, user IDs, or ranks.
new={}; old={}
for x in selected:
    for mapping, alias, prefix in [(new,x['source_alias'],'New user '),(old,x['target_alias'],'Historical user ')]:
        if alias not in mapping: mapping[alias]=prefix+chr(65+len(mapping))
assert not set(new)&set(old)
with (DATA/'report_example_alias_mapping.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['existing_node_alias','report_label','cohort']); w.writerows((k,v,'new') for k,v in new.items()); w.writerows((k,v,'historical') for k,v in old.items())
tex=[r'\begin{table}[!htbp]',r'\centering\small',r'\caption{Four illustrative predictions for three distinct ordered pairs. From is the follower (source); To is the followed account (target). Rank 1 is the highest-scoring candidate. Yes means present in the final snapshot. All pairs are new-to-old.}',r'\label{tab:link-examples}',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lllrrc}',r'\toprule',r'Model & From (follower) & To (followed) & Rank & Score & Observed? \\',r'\midrule']
for i,x in enumerate(selected):
    model='GraphSAGE' if x['model']=='graphsage' else 'G. + Popularity'
    yes='Yes' if x['observed_within_test_snapshot'].lower()=='true' else 'No'
    tex.append(f'{model} & {new[x["source_alias"]]} & {old[x["target_alias"]]} & {x["global_rank"]} & {float(x["score_uncalibrated"]):.4f} & {yes} '+r'\\')
    if i==1: tex.append(r'\midrule')
tex.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
(TABLES/'test_examples.tex').write_text('\n'.join(tex)+'\n')
# One observed pair, identical endpoints for both models, compared by rank.
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(8.5,2.1)); ax.set_xlim(0,10);ax.set_ylim(0,3.2);ax.axis('off')
for x,fc,ec,lab,sub in [(0.25,'#eaf2f8','#245e7b',new[selected[0]['source_alias']],'Follower / source'),(6.75,'#eaf3ec','#537d5e',old[selected[0]['target_alias']],'Followed / target')]:
    ax.add_patch(FancyBboxPatch((x,1.42),3,1.0,boxstyle='round,pad=.05,rounding_size=.12',fc=fc,ec=ec,lw=1.2))
    ax.text(x+1.5,2.04,lab,ha='center',va='center',fontsize=12,weight='bold',color='#182d3b');ax.text(x+1.5,1.7,sub,ha='center',va='center',fontsize=9,color='#36495a')
ax.annotate('',xy=(6.65,1.94),xytext=(3.35,1.94),arrowprops=dict(arrowstyle='-|>',lw=2,color='#537d5e'))
ax.text(5,2.22,'Follows',ha='center',fontsize=10,color='#365944')
ax.text(5,2.85,'Same observed link, different global ranks',ha='center',fontsize=13,weight='bold',color='#182d3b')
ax.text(2.5,.85,'GraphSAGE',ha='center',fontsize=10,color='#245e7b');ax.text(2.5,.35,'Rank 54',ha='center',fontsize=14,weight='bold',color='#245e7b')
ax.text(7.5,.85,'GraphSAGE + Popularity',ha='center',fontsize=10,color='#bc733b');ax.text(7.5,.35,'Rank 2',ha='center',fontsize=14,weight='bold',color='#bc733b')
fig.savefig(FIG/'test_link_examples.pdf',bbox_inches='tight',pad_inches=.08);fig.savefig(FIG/'test_link_examples.png',dpi=200,bbox_inches='tight',pad_inches=.08);plt.close(fig)
print('Built summary and four illustrative records from frozen aggregate and example data.')
