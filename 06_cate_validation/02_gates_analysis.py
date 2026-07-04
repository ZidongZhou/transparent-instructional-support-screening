#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from policy_learning.common import ensure_dir, load_processed, main_analysis_sample, read_cate_predictions, decile_labels, raw_ate, TREATMENT
LABELS={1:'Very low benefit',2:'Low benefit',3:'Medium benefit',4:'High benefit',5:'Very high benefit'}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('data/osf_unpacked/processed_experiment_data.csv')); ap.add_argument('--predictions',type=Path,default=Path('outputs/causal_ml/cate_predictions.csv')); ap.add_argument('--cate-col',default='cate_dr_rf'); ap.add_argument('--outdir',type=Path,default=Path('outputs/cate_validation'))
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=main_analysis_sample(load_processed(args.data)).reset_index(drop=True); df['row_id']=range(len(df)); d=read_cate_predictions(args.predictions,df,args.cate_col)
    # Deterministic tie-breaker for reproducible rank groups across platforms.
    sort_cols=[args.cate_col]+[c for c in ['student_id','experiment_id','independent_measure_pair','row_id'] if c in d.columns]
    d=d.sort_values(sort_cols, kind='mergesort').reset_index(drop=True)
    d['gate']=decile_labels(d[args.cate_col],5).map(LABELS)
    rows=[]
    for gate,g in d.groupby('gate'):
        if g[TREATMENT].nunique()==2:
            r=raw_ate(g); r.update({'gate':gate,'mean_predicted_cate':float(g[args.cate_col].mean()),'n':len(g)}); rows.append(r)
    out=pd.DataFrame(rows); out['order']=out['gate'].map({v:k for k,v in LABELS.items()}); out=out.sort_values('order'); out.to_csv(args.outdir/'gates_results.csv',index=False)
    plt.figure(figsize=(8,5)); plt.axhline(0,linestyle='--',linewidth=1); plt.errorbar(out['gate'], out['coef'], yerr=[out['coef']-out['ci_low'], out['ci_high']-out['coef']], fmt='o'); plt.xticks(rotation=30, ha='right'); plt.ylabel('Observed ATE'); plt.title('GATES / sorted group treatment effects'); plt.tight_layout(); plt.savefig(args.outdir/'sorted_group_ate_plot.png',dpi=300); plt.close()
    print(f'wrote {args.outdir}/gates_results.csv')
if __name__=='__main__': main()
