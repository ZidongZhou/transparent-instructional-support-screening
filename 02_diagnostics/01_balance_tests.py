#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from policy_learning.common import ensure_dir, load_processed, main_analysis_sample, CORE_BALANCE_COLUMNS

def smd_numeric(x0, x1):
    x0=pd.to_numeric(x0, errors='coerce').dropna(); x1=pd.to_numeric(x1, errors='coerce').dropna()
    if len(x0)<2 or len(x1)<2: return np.nan
    pooled=((len(x0)-1)*x0.var(ddof=1)+(len(x1)-1)*x1.var(ddof=1))/(len(x0)+len(x1)-2)
    return float((x1.mean()-x0.mean())/np.sqrt(pooled)) if pooled>0 else np.nan

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=Path('data/osf_unpacked/processed_experiment_data.csv'))
    ap.add_argument('--outdir', type=Path, default=Path('outputs/diagnostics'))
    ap.add_argument('--include-explanation', action='store_true')
    args=ap.parse_args()
    ensure_dir(args.outdir)
    df=main_analysis_sample(load_processed(args.data), include_explanation=args.include_explanation)
    rows=[]
    for pair, g in df.groupby('independent_measure_pair'):
        for var in [c for c in CORE_BALANCE_COLUMNS if c in g.columns]:
            if var=='opportunity_zone':
                s=(g[var].fillna('Missing').astype(str).str.lower().eq('yes')).astype(float)
                smd=smd_numeric(s[g.treatment==0], s[g.treatment==1])
                cmean=float(s[g.treatment==0].mean()); tmean=float(s[g.treatment==1].mean())
            else:
                smd=smd_numeric(g.loc[g.treatment==0,var], g.loc[g.treatment==1,var])
                cmean=float(pd.to_numeric(g.loc[g.treatment==0,var], errors='coerce').mean())
                tmean=float(pd.to_numeric(g.loc[g.treatment==1,var], errors='coerce').mean())
            rows.append({'independent_measure_pair':pair,'variable':var,'control_mean':cmean,'treatment_mean':tmean,'smd':smd,'abs_smd':abs(smd) if np.isfinite(smd) else np.nan,'n':len(g)})
    out=pd.DataFrame(rows)
    out.to_csv(args.outdir/'balance_table.csv', index=False)

    # Experiment-pair-level balance diagnostics for supplementary review.
    pair_rows=[]
    for (experiment_id, pair), g in df.groupby(['experiment_id','independent_measure_pair']):
        for var in [c for c in CORE_BALANCE_COLUMNS if c in g.columns]:
            if var=='opportunity_zone':
                s=(g[var].fillna('Missing').astype(str).str.lower().eq('yes')).astype(float)
                smd=smd_numeric(s[g.treatment==0], s[g.treatment==1])
                cmean=float(s[g.treatment==0].mean()); tmean=float(s[g.treatment==1].mean())
            else:
                smd=smd_numeric(g.loc[g.treatment==0,var], g.loc[g.treatment==1,var])
                cmean=float(pd.to_numeric(g.loc[g.treatment==0,var], errors='coerce').mean())
                tmean=float(pd.to_numeric(g.loc[g.treatment==1,var], errors='coerce').mean())
            pair_rows.append({
                'experiment_id': experiment_id,
                'independent_measure_pair': pair,
                'variable': var,
                'control_mean': cmean,
                'treatment_mean': tmean,
                'smd': smd,
                'abs_smd': abs(smd) if np.isfinite(smd) else np.nan,
                'n': len(g),
                'flag_abs_smd_gt_0_20': bool(abs(smd) > 0.20) if np.isfinite(smd) else False,
            })
    pd.DataFrame(pair_rows).to_csv(args.outdir/'experiment_pair_balance_table.csv', index=False)

    plot=out.groupby('variable', as_index=False)['abs_smd'].mean().sort_values('abs_smd')
    plt.figure(figsize=(8,5))
    plt.barh(plot['variable'], plot['abs_smd'])
    plt.axvline(0.1, linestyle='--', linewidth=1)
    plt.xlabel('Mean absolute standardized mean difference')
    plt.title('RCT balance check: high-cost tutoring sample')
    plt.tight_layout(); plt.savefig(args.outdir/'standardized_mean_difference_plot.png', dpi=300); plt.close()
    print(f'wrote {args.outdir}')
if __name__=='__main__': main()
