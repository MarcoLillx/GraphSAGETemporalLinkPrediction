#!/usr/bin/env python3
"""Extract illustrative *real* held-out predictions from EXISTING CSV reports.

Run from any working directory:
    python paper/scripts/select_link_examples.py

Reads only:
    reports/final_test_holdout_retry_technical/{graphsage,graphsage_popularity}/top_predictions.csv
    paper/data/experiment.json

Writes only derived, pseudonymized paper artifacts. Does NOT load the graph,
checkpoints, user IDs, or test labels and does NOT perform inference.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PAPER = Path(__file__).resolve().parents[1]
PROJECT = PAPER.parent
REPORTS = PROJECT/'reports'/'final_test_holdout_retry_technical'
MODELS = ('graphsage','graphsage_popularity')
MODEL_NAMES = {'graphsage':'GraphSAGE', 'graphsage_popularity':'GraphSAGE + popularity'}
COLORS = {'graphsage':'#256187','graphsage_popularity':'#BD7138'}
REQUIRED = {'rank_global','source_index','target_index','category','score','observed_in_test'}


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read_top_predictions(path: Path, expected_count: int, expected_hits: int) -> list[dict]:
    with path.open('r',encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError(f'Unexpected final-test prediction columns: {path}')
        rows=list(reader)
    if len(rows) != expected_count:
        raise ValueError(f'Top-prediction count does not match final manifest: {path}')
    hits=0
    seen=set()
    for i,r in enumerate(rows,1):
        if int(r['rank_global']) != i:
            raise ValueError('Nonsequential global ranking in the input CSV')
        pair=(int(r['source_index']),int(r['target_index']))
        if pair[0] == pair[1] or pair in seen:
            raise ValueError('Repeated pair or self-loop in final-test predictions')
        seen.add(pair)
        if r['category'] not in ('old->new','new->old','new->new'):
            raise ValueError('Unexpected category in final predictions')
        flag=r['observed_in_test'].strip().lower()
        if flag not in ('true','false','1','0'):
            raise ValueError('Malformed observed_in_test label')
        hits += flag in ('true','1')
        prob=float(r['score'])
        if not (0 <= prob <= 1):
            raise ValueError('Score outside [0,1]')
    if hits != expected_hits:
        raise ValueError(f'Observed-hit count does not match final manifest: {path}')
    return rows


def choose_examples(rows: list[dict], *, model: str, positive: bool, max_count: int=4) -> list[dict]:
    """Deterministically pick earliest-ranked pairs with different sources if available."""
    flag='true' if positive else 'false'
    ranked=[r for r in rows if r['observed_in_test'].strip().lower() in (flag, '1' if positive else '0')]
    chosen=[]
    used_source=set()
    for r in ranked:
        if r['source_index'] not in used_source:
            chosen.append(r); used_source.add(r['source_index'])
        if len(chosen)==max_count: break
    if len(chosen)<max_count:
        for r in ranked:
            if r not in chosen:
                chosen.append(r)
            if len(chosen)==max_count: break
    result=[]
    for r in chosen:
        result.append({
          'model':model, 'global_rank':int(r['rank_global']),
          'source_alias':f'N_{int(r["source_index"]):05d}',
          'target_alias':f'N_{int(r["target_index"]):05d}',
          'edge_category':r['category'],
          'score_uncalibrated':float(r['score']),
          'observed_within_test_snapshot':bool(positive),
        })
    return result


def main() -> None:
    meta=json.loads((PAPER/'data'/'experiment.json').read_text(encoding='utf-8'))
    if (meta.get('phase')!='FINAL HELD-OUT TEST, no training or tuning'
            or meta.get('transition')!='Jan-Jul_25__to__Jul_25'
            or meta.get('top_links_budget')!=100000):
        raise ValueError('The frozen final-test manifest is incompatible')
    examples=[]
    hashes={}
    for model in MODELS:
        path=REPORTS/model/'top_predictions.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Missing existing final-test prediction CSV: {path}')
        stats=meta['models'][model]['ranking_metrics']
        rows=read_top_predictions(path,int(stats['global_top_links_returned']),
                                   int(stats['global_top_links_true_positives']))
        hashes[model]=sha(path)
        examples.extend(choose_examples(rows,model=model,positive=True))
        examples.extend(choose_examples(rows,model=model,positive=False))

    if not examples:
        raise ValueError('No examples extracted from the final-test reports')
    out=PAPER/'data'/'prediction_examples_pseudonymized.csv'
    with out.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(examples[0]))
        writer.writeheader(); writer.writerows(examples)

    # Include observed and unobserved examples. "Unobserved" means only
    # absent in the final snapshot, NOT a proven permanent false positive.
    tex=[r'\begin{table}[htbp]',r'\centering',r'\scriptsize',
         r'\caption{Illustrative already-scored directed links from the final test. Local node aliases are pseudonyms, not anonymization guarantees. An unobserved link may appear after the observation window.}',
         r'\label{tab:link-examples}',r'\begin{tabular}{llrllrl}',r'\toprule',
         r'Model & Source & Global rank & Target & Category & Score & Observed? \\',r'\midrule']
    for model in MODELS:
        model_examples=[r for r in examples if r['model']==model]
        # Two observed and two unobserved links per model in the compact table.
        for row in (model_examples[:2] + model_examples[4:6]):
            short='GraphSAGE' if model=='graphsage' else 'G.+popularity'
            src=row['source_alias'].replace('_',r'\_')
            tgt=row['target_alias'].replace('_',r'\_')
            cat=row['edge_category'].replace('->',r'$\to$')
            yes='Yes' if row['observed_within_test_snapshot'] else 'No'
            tex.append(f'{short} & {src} & {row["global_rank"]} & {tgt} & '
                       f'{cat} & {row["score_uncalibrated"]:.4f} & {yes} '+r'\\')
        tex.append(r'\midrule' if model==MODELS[0] else r'\bottomrule')
    tex.extend([r'\end{tabular}',r'\end{table}'])
    (PAPER/'tables'/'test_examples.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')

    positive=[r for r in examples if r['observed_within_test_snapshot']]
    fig,ax=plt.subplots(figsize=(11,4.6))
    ax.set_xlim(0,10.5);ax.set_ylim(-.6,len(positive)+.45);ax.axis('off')
    for idx,row in enumerate(positive):
        y=len(positive)-idx-.65
        color=COLORS[row['model']]
        ax.annotate('',xy=(7.1,y),xytext=(2.7,y),
                    arrowprops={'arrowstyle':'-|>','color':color,'lw':1.8})
        ax.text(2.5,y,row['source_alias'],va='center',ha='right',fontsize=10)
        ax.text(7.3,y,row['target_alias'],va='center',ha='left',fontsize=10)
        ax.text(10.3,y,f'#{row["global_rank"]}  {row["edge_category"]}',
                va='center',ha='right',fontsize=8.5,color=color)
    ax.set_title('Observed held-out directed links: pseudonymized examples',loc='left',fontsize=12,fontweight='bold')
    fig.text(.5,.015,'Blue: GraphSAGE | Orange: GraphSAGE + popularity. Selected for illustration, not for model tuning.',
             ha='center',fontsize=8.5)
    fig.savefig(PAPER/'figures'/'test_link_examples.pdf',bbox_inches='tight',
                metadata={'Creator':'frozen final-test example reporting'})
    fig.savefig(PAPER/'figures'/'test_link_examples.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

    manifest={
      'purpose':'Illustrate real existing final-test Top-100,000 predictions only',
      'source_top_predictions_sha256':hashes,
      'frozen_experiment_sha256':sha(PAPER/'data'/'experiment.json'),
      'selection':'Four earliest global-ranked observed and four earliest unobserved predictions per model, distinct source indices where available',
      'labels_mean':'Observed means present in the final snapshot, not permanent ground truth',
      'identifiers':'Only pseudonymized local graph indices exported, not original user IDs',
      'no_training_or_test_rescoring':True,
      'outputs_sha256':{p.name:sha(p) for p in (out,PAPER/'tables'/'test_examples.tex',
                                                 PAPER/'figures'/'test_link_examples.pdf',
                                                 PAPER/'figures'/'test_link_examples.png')}
    }
    (PAPER/'data'/'prediction_examples_manifest.json').write_text(
        json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(f'[OK] {len(examples)} examples read from two existing final-test prediction CSV files.')
    print('[OK] No original user IDs, graph files, or model checkpoints were accessed.')
    print(f'[SAVED] {out} and paper/tables/test_examples.tex and paper/figures/test_link_examples.pdf/png')


if __name__=='__main__':
    main()
