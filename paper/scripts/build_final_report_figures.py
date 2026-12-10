"""Build report figures from frozen aggregate tables only; never load graphs or checkpoints."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG = ROOT / 'data', ROOT / 'figures'
FIG.mkdir(exist_ok=True)
BLUE, ORANGE, GREEN, PURPLE = '#245e7b', '#bc733b', '#537d5e', '#7965a5'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,
                     'axes.labelsize':10,'pdf.fonttype':42,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,
                     'axes.axisbelow':True,'figure.facecolor':'white'})
def load(name):
    with (DATA/name).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))
def save(fig, name):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.08)
    fig.savefig(FIG/(name+'.png'),dpi=200,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)

snap = load('snapshot_audit.csv')
assert [r['snapshot'] for r in snap] == ['2016-2021','2022','2023','2024','Jan-Jul 25','Jul 25']
labels=['2016–21','2022','2023','2024','Jan–Jun\n2025','Jul–Aug 2\n2025']
x=np.arange(6)
n=np.array([int(r['users']) for r in snap]); m=np.array([int(r['edges_unique_directed_no_loops']) for r in snap]); posts=np.array([int(r['new_posts']) for r in snap])
assert n[-1]==27002 and m[-1]==820909 and posts.sum()==182545
fig,axes=plt.subplots(2,2,figsize=(9,5.25),layout='constrained')
for ax,vals,title,color,fmt in [(axes[0,0],n/1000,'(a) Cumulative users (thousands)',BLUE,'{:.1f}'),(axes[0,1],m/1000,'(b) Cumulative directed edges (thousands)',BLUE,'{:.0f}'),(axes[1,0],2*m/n,'(c) Mean total degree',GREEN,'{:.1f}'),(axes[1,1],100*m/(n*(n-1)),'(d) Directed density (%)',GREEN,'{:.3f}')]:
    ax.plot(x,vals,marker='o',ms=4,lw=2,color=color)
    ax.set_xticks(x,labels,fontsize=8)
    ax.set_ylim(0, max(vals)*1.24)
    ax.set_title(title,loc='left',fontweight='medium')
    ax.grid(axis='x',visible=False)
    for i,v in enumerate(vals): ax.annotate(fmt.format(v),(i,v),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
fig.suptitle('Evolution of the reconstructed network',fontweight='bold',fontsize=13)
save(fig,'snapshot_evolution')

fig,ax=plt.subplots(figsize=(8.8,3.35),layout='constrained')
bottom=np.zeros(5)
for name,key,color in [('Old → new','new_edges_old_to_new',BLUE),('New → old','new_edges_new_to_old',ORANGE),('New → new','new_edges_new_to_new',PURPLE)]:
    v=np.array([int(r[key]) for r in snap[1:]])
    ax.bar(x[1:],v/1000,bottom=bottom/1000,label=name,color=color,width=.68)
    bottom+=v
assert np.array_equal(bottom,np.diff(m))
for i,t in enumerate(bottom): ax.text(i+1,t/1000+6,f'{int(t):,}',ha='center',fontsize=9)
ax.set_xticks(x[1:],labels[1:]); ax.set_ylim(0,420); ax.set_ylabel('Newly observed links (thousands)'); ax.grid(axis='x',visible=False)
ax.legend(ncol=3,loc='upper left',frameon=False,fontsize=9); ax.set_title('Newly observed links by arrival snapshot',fontweight='bold')
save(fig,'snapshot_link_categories')

r={a['model']:a for a in load('comparison.csv')}; names=['graphsage','graphsage_popularity']; ml=['GraphSAGE','+ popularity']
fig,axes=plt.subplots(1,2,figsize=(8.6,3.05),layout='constrained')
for ax,key,title,fmt in [(axes[0],'map_full_destinations','(a) Full source-macro MAP','{:.6f}'),(axes[1],'global_top_links_true_positives','(b) Observed hits in global Top-100,000','{:,.0f}')]:
    vals=[float(r[k][key]) for k in names]; bars=ax.bar([0,1],vals,color=[BLUE,ORANGE],width=.61)
    ax.set_xticks([0,1],ml); ax.set_ylim(0,max(vals)*1.23); ax.set_title(title,loc='left',fontweight='medium'); ax.grid(axis='x',visible=False)
    ax.bar_label(bars,labels=[fmt.format(v) for v in vals],padding=4,fontsize=10)
fig.suptitle('Held-out test: ranking quality',fontweight='bold',fontsize=13)
save(fig,'heldout_ranking_overview')

r={a['graph']:a for a in load('network_properties.csv')}; names=['actual_test','predicted_graphsage','predicted_graphsage_popularity']; ml=['Observed','GraphSAGE','+ popularity']
fig,axes=plt.subplots(2,2,figsize=(8.9,5.15),layout='constrained')
for ax,key,title,fmt in [(axes[0,0],'modularity_louvain_undirected','(a) Louvain modularity','{:.3f}'),(axes[0,1],'avg_clustering_undirected','(b) Mean local clustering','{:.3f}'),(axes[1,0],'avg_shortest_path_estimate_on_undirected_lcc','(c) Estimated mean path (32 BFS sources)','{:.3f}'),(axes[1,1],'isolated_nodes_undirected','(d) Isolated nodes','{:,.0f}')]:
    vals=[float(r[k][key]) for k in names]; bars=ax.bar(range(3),vals,color=[GREEN,BLUE,ORANGE],width=.64)
    ax.set_xticks(range(3),ml,fontsize=8.5); ax.set_ylim(0,max(vals)*1.25); ax.set_title(title,loc='left',fontweight='medium'); ax.grid(axis='x',visible=False)
    ax.bar_label(bars,labels=[fmt.format(v) for v in vals],padding=3,fontsize=9)
fig.suptitle('Held-out test: structural fidelity (undirected projection)',fontweight='bold',fontsize=13)
save(fig,'heldout_topology_overview')
print('Generated four vector figures and four PNG previews from frozen aggregate tables.')
