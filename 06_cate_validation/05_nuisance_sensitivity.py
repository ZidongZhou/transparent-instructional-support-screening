#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from policy_learning.common import ensure_dir, load_processed, main_analysis_sample, base_feature_columns, train_predict_cate, policy_ipw_value, select_top_k, OUTCOME

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('data/osf_unpacked/processed_experiment_data.csv')); ap.add_argument('--outdir',type=Path,default=Path('outputs/cate_validation')); ap.add_argument('--budget',type=float,default=0.2); ap.add_argument('--seed',type=int,default=123)
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=main_analysis_sample(load_processed(args.data)).reset_index(drop=True); features=base_feature_columns(df)
    methods={'linear':'lasso_interactions','random_forest':'dr_rf','xgboost':'dr_xgb','lightgbm_fallback':'dr_xgb'}
    rows=[]
    for name, method in methods.items():
        try: tau=train_predict_cate(df,df,features,OUTCOME,method=method,random_state=args.seed,fast=True)
        except Exception as e: rows.append({'nuisance_model':name,'error':str(e)}); continue
        val=policy_ipw_value(df, select_top_k(tau,args.budget))
        rows.append({'nuisance_model':name,'method':method,'mean_cate':float(np.mean(tau)),'sd_cate':float(np.std(tau)),'policy_value_at_budget':val['policy_value'],'incremental_gain_vs_none':val['incremental_gain_vs_none']})
    pd.DataFrame(rows).to_csv(args.outdir/'nuisance_model_sensitivity.csv',index=False)
    print(f'wrote nuisance sensitivity to {args.outdir}')
if __name__=='__main__': main()
