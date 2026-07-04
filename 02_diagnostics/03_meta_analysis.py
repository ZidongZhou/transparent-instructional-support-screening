#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from policy_learning.common import ensure_dir, load_processed, main_analysis_sample, raw_ate, fit_meta_random_effects, plot_forest, TREATMENT

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data', type=Path, default=Path('data/osf_unpacked/processed_experiment_data.csv')); ap.add_argument('--outdir', type=Path, default=Path('outputs/diagnostics'))
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=main_analysis_sample(load_processed(args.data))
    rows=[]
    for exp,g in df.groupby('experiment_id'):
        if g[TREATMENT].nunique()!=2 or len(g)<20: continue
        r=raw_ate(g); rows.append({'experiment_id':exp,'effect':r['coef'],'se':r['se'],'ci_low':r['ci_low'],'ci_high':r['ci_high'],'n':len(g)})
    pe=pd.DataFrame(rows); pe.to_csv(args.outdir/'random_effects_meta_by_experiment.csv',index=False)
    meta=fit_meta_random_effects(pe)
    pd.DataFrame([meta]).to_csv(args.outdir/'random_effects_meta_summary.csv',index=False)
    if len(pe): plot_forest(pe.sort_values('effect'), 'experiment_id','effect','ci_low','ci_high', args.outdir/'random_effects_meta_forest_plot.png','Per-experiment high-cost tutoring effects')
    print(f'wrote meta-analysis outputs to {args.outdir}')
if __name__=='__main__': main()
