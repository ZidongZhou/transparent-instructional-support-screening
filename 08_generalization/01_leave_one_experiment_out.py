#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from policy_learning.common import (
    ensure_dir, load_processed, main_analysis_sample, base_feature_columns,
    train_predict_cate, select_top_k, policy_ipw_value, bootstrap_policy_value_ci, OUTCOME
)

def run_loeo(df, features, args, suffix="", analysis_label="primary direction-confirmed"):
    rows=[]
    for exp in sorted(df['experiment_id'].unique()):
        train=df[df['experiment_id']!=exp].copy(); test=df[df['experiment_id']==exp].copy()
        if len(test)<20 or test['treatment'].nunique()!=2 or len(train)<100: continue
        try:
            tau=train_predict_cate(train,test,features,OUTCOME,args.method,random_state=args.seed,fast=args.fast)
        except Exception as e:
            rows.append({'heldout_experiment':exp,'error':str(e)}); continue
        assign=select_top_k(tau,args.budget).astype(float)
        val=policy_ipw_value(test.reset_index(drop=True),assign)
        boot=bootstrap_policy_value_ci(test.reset_index(drop=True), assign, nuisance=None, n_boot=args.n_bootstrap, seed=args.seed, cluster_col='student_id') if 'student_id' in test.columns else {}
        val.update(boot)
        val.update({'heldout_experiment':exp,'n':len(test),'n_treated_observed': int(test['treatment'].sum()),
                    'n_control_observed': int((1-test['treatment']).sum()), 'budget':args.budget,'method':args.method,
                    'analysis_sample': analysis_label,
                    'coding_assumption_dependent': analysis_label != "primary direction-confirmed",
                    'estimator':'IPW cross-experiment robustness; CATE trained without held-out experiment',
                    'positive_incremental_gain': bool(val.get('incremental_gain_vs_none', np.nan) > 0)})
        rows.append(val)
    out=pd.DataFrame(rows); out.to_csv(args.outdir/f'leave_one_experiment_out_results{suffix}.csv',index=False)
    if 'incremental_gain_vs_none' in out:
        plt.figure(figsize=(10,5)); plt.axhline(0,linestyle='--',linewidth=1); plt.bar(out['heldout_experiment'].astype(str), out['incremental_gain_vs_none']); plt.xticks(rotation=90); plt.ylabel('Incremental gain vs treat-none'); plt.tight_layout(); plt.savefig(args.outdir/f'policy_value_by_heldout_experiment{suffix}.png',dpi=300); plt.close()
        summary=pd.DataFrame([{
            'method': args.method, 'budget': args.budget, 'analysis_sample': analysis_label,
            'coding_assumption_dependent': analysis_label != "primary direction-confirmed",
            'heldout_experiments': int(out['heldout_experiment'].notna().sum()),
            'mean_incremental_gain': float(pd.to_numeric(out['incremental_gain_vs_none'], errors='coerce').mean()),
            'median_incremental_gain': float(pd.to_numeric(out['incremental_gain_vs_none'], errors='coerce').median()),
            'positive_share': float(pd.to_numeric(out['incremental_gain_vs_none'], errors='coerce').gt(0).mean()),
            'estimator_note': 'LOEO is a cross-experiment robustness analysis using IPW; bootstrap CIs are within held-out experiment when available.'
        }])
        summary.to_csv(args.outdir/f'leave_one_experiment_out_summary{suffix}.csv', index=False)
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=Path('data/osf_unpacked/processed_experiment_data.csv'))
    ap.add_argument('--outdir',type=Path,default=Path('outputs/generalization'))
    ap.add_argument('--budget',type=float,default=0.2)
    ap.add_argument('--method',default='dr_rf')
    ap.add_argument('--n-bootstrap',type=int,default=100)
    ap.add_argument('--seed',type=int,default=123)
    ap.add_argument('--fast',action='store_true')
    ap.add_argument('--include-expanded-secondary',action='store_true',
                    help='Also run secondary coding-assumption-dependent LOEO on the expanded recorded-direction sample.')
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=main_analysis_sample(load_processed(args.data)).reset_index(drop=True); features=base_feature_columns(df)
    out=run_loeo(df, features, args)
    if args.include_expanded_secondary:
        expanded=main_analysis_sample(
            load_processed(args.data), primary_sample='expanded_recorded_direction'
        ).reset_index(drop=True)
        run_loeo(
            expanded, base_feature_columns(expanded), args,
            suffix='_expanded_secondary',
            analysis_label='secondary expanded recorded-direction (coding-assumption-dependent)',
        )
    if 'incremental_gain_vs_none' in out:
        out[['heldout_experiment','incremental_gain_vs_none','policy_value','n','n_treated_observed','n_control_observed','positive_incremental_gain']].to_csv(args.outdir/'in_sample_vs_out_of_experiment_gap.csv',index=False)
    print(f'wrote LOO experiment outputs to {args.outdir}')
if __name__=='__main__': main()
