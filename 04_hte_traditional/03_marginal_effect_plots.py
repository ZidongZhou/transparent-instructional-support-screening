#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from policy_learning.common import ensure_dir, load_processed, main_analysis_sample, raw_ate, decile_labels, TREATMENT

def plot_for_var(df, var, outdir):
    d=df.copy()
    if var=='opportunity_zone':
        d['_group']=d[var].fillna('Missing').astype(str)
    else:
        d['_group']=decile_labels(pd.to_numeric(d[var], errors='coerce'), q=10)
    rows=[]
    for gname,g in d.groupby('_group'):
        if g[TREATMENT].nunique()==2 and len(g)>20:
            r=raw_ate(g); rows.append({'group':gname,'ate':r['coef'],'ci_low':r['ci_low'],'ci_high':r['ci_high'],'n':len(g)})
    out=pd.DataFrame(rows).sort_values('group')
    out.to_csv(outdir/f'treatment_effect_by_{var}.csv',index=False)
    if len(out):
        plt.figure(figsize=(8,5)); plt.axhline(0,linestyle='--',linewidth=1); plt.errorbar(range(len(out)), out['ate'], yerr=[out['ate']-out['ci_low'], out['ci_high']-out['ate']], fmt='o-'); plt.xticks(range(len(out)), out['group'].astype(str), rotation=45, ha='right'); plt.ylabel('Raw ATE'); plt.title(f'Treatment effect by {var}'); plt.tight_layout(); plt.savefig(outdir/f'treatment_effect_by_{var}.png',dpi=300); plt.close()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('data/osf_unpacked/processed_experiment_data.csv')); ap.add_argument('--outdir',type=Path,default=Path('outputs/hte_traditional'))
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=main_analysis_sample(load_processed(args.data))
    for var in ['student_prior_average_correctness','class_prior_average_correctness','opportunity_zone','teacher_account_age_in_days']:
        if var in df.columns: plot_for_var(df,var,args.outdir)
    print(f'wrote marginal effect plots to {args.outdir}')
if __name__=='__main__': main()
