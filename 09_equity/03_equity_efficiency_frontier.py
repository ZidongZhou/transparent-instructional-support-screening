#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from policy_learning.common import ensure_dir, select_top_k, policy_aipw_value, bootstrap_policy_value_ci, fit_nuisance_on_train_predict, base_feature_columns, OUTCOME


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--analysis-data',type=Path,default=Path('outputs/policy_learning/policy_three_way_analysis_dataset.csv'))
    ap.add_argument('--cate-col',default='cate_strict_dr_rf')
    ap.add_argument('--outdir',type=Path,default=Path('outputs/equity'))
    ap.add_argument('--budget',type=float,default=0.2)
    ap.add_argument('--weights',default='0,0.05,0.1,0.2,0.5,1,2')
    ap.add_argument('--n-bootstrap',type=int,default=100)
    ap.add_argument('--seed',type=int,default=123)
    # Backward-compatible unused args.
    ap.add_argument('--data',type=Path,default=None); ap.add_argument('--predictions',type=Path,default=None); ap.add_argument('--fast',action='store_true')
    args=ap.parse_args(); ensure_dir(args.outdir)
    d=pd.read_csv(args.analysis_data)
    if 'analysis_split' not in d.columns:
        raise ValueError('Equity frontier requires strict policy_three_way_analysis_dataset.csv with analysis_split.')
    train_df=d[d['analysis_split'].astype(str).eq('train')].copy()
    eval_df=d[d['analysis_split'].astype(str).eq('evaluation')].copy()
    features=base_feature_columns(d); nuisance=fit_nuisance_on_train_predict(train_df, eval_df, OUTCOME, features, model_kind='rf', random_state=args.seed, fast=args.fast)
    x=pd.to_numeric(eval_df.get('student_prior_average_correctness',pd.Series(np.nan,index=eval_df.index)),errors='coerce')
    low=(x<=x.median()).fillna(False).to_numpy()
    oz=eval_df.get('opportunity_zone',pd.Series('',index=eval_df.index)).fillna('').astype(str).str.lower().eq('yes').to_numpy()
    protected=(low|oz).astype(bool)
    base_score=pd.to_numeric(eval_df[args.cate_col], errors='coerce').fillna(eval_df[args.cate_col].median()).to_numpy(float)
    rows=[]
    for w in [float(z) for z in args.weights.split(',')]:
        score=base_score+w*protected.astype(float)
        assign=select_top_k(score,args.budget)
        val=policy_aipw_value(eval_df,assign,nuisance)
        boot=bootstrap_policy_value_ci(eval_df,assign,nuisance,n_boot=args.n_bootstrap,seed=args.seed)
        rows.append({**val, **boot, 'equity_weight':w, 'budget':args.budget, 'policy':'equity_weighted_ml', 'protected_allocation_share':float(assign[protected].sum()/max(assign.sum(),1)), 'protected_population_share':float(protected.mean()), 'evaluation_sample':'strict_heldout_evaluation_split', 'protected_group_definition':'low_prior_or_opportunity_zone'})
    out=pd.DataFrame(rows); out.to_csv(args.outdir/'equity_efficiency_frontier.csv',index=False)
    plt.figure(figsize=(7,5))
    plt.plot(out['protected_allocation_share'], out['incremental_gain_vs_none'], marker='o')
    plt.xlabel('Protected-group allocation share')
    plt.ylabel('Incremental gain vs treat-none')
    plt.tight_layout(); plt.savefig(args.outdir/'equity_efficiency_frontier.png',dpi=300); plt.close()
    out.to_csv(args.outdir/'fairness_audit.csv', index=False)
    print(f'wrote held-out AIPW equity-efficiency frontier to {args.outdir}')
if __name__=='__main__': main()
