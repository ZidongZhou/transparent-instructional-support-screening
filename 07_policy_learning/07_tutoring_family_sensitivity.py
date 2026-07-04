#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from policy_learning.common import (
    ensure_dir, load_processed, main_analysis_sample, base_feature_columns,
    raw_ate, train_predict_cate, select_top_k, policy_aipw_value,
    fit_nuisance_on_train_predict, group_three_way_split, OUTCOME
)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=Path('data/osf_unpacked/processed_experiment_data.csv'))
    ap.add_argument('--outdir', type=Path, default=Path('outputs/policy_learning'))
    ap.add_argument('--budget', type=float, default=0.2)
    ap.add_argument('--method', default='dr_rf')
    ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--fast', action='store_true')
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=main_analysis_sample(load_processed(args.data)).reset_index(drop=True)
    df['row_id']=np.arange(len(df))
    rows=[]
    for fam, g in df.groupby('treatment_family'):
        g=g.copy().reset_index(drop=True)
        ate=raw_ate(g, OUTCOME)
        base={'treatment_family': fam, 'n': len(g), 'n_students': g['student_id'].nunique(), 'n_experiments': g['experiment_id'].nunique(),
              'ate_raw_difference': ate['coef'], 'ate_se': ate['se'], 'ate_p_value': ate['p_value']}
        if len(g) < 80 or g['treatment'].nunique() < 2 or g['student_id'].nunique() < 30:
            rows.append({**base, 'ml_policy_incremental_gain_vs_none': np.nan, 'note':'too small for family-specific policy model'})
            continue
        g['analysis_split']=group_three_way_split(g, 'student_id', seed=args.seed).to_numpy()
        train=g[g['analysis_split'].eq('train')].copy(); eval_df=g[g['analysis_split'].eq('evaluation')].copy()
        if len(train)<40 or len(eval_df)<20 or train['treatment'].nunique()<2 or eval_df['treatment'].nunique()<2:
            rows.append({**base, 'ml_policy_incremental_gain_vs_none': np.nan, 'note':'insufficient split support for family-specific policy model'})
            continue
        features=base_feature_columns(g)
        try:
            tau=train_predict_cate(train, eval_df, features, OUTCOME, args.method, random_state=args.seed, fast=args.fast)
            assign=select_top_k(tau, args.budget).astype(float)
            nuisance=fit_nuisance_on_train_predict(train, eval_df, OUTCOME, features, model_kind='rf', random_state=args.seed, fast=args.fast)
            val=policy_aipw_value(eval_df, assign, nuisance)
            rows.append({**base, 'ml_policy_incremental_gain_vs_none': val['incremental_gain_vs_none'],
                         'ml_policy_value': val['policy_value'], 'policy_estimator': val['estimator'],
                         'budget': args.budget, 'n_eval': len(eval_df), 'treatment_share_policy': float(assign.mean()),
                         'note':'strict family-specific train/eval split'})
        except Exception as e:
            rows.append({**base, 'ml_policy_incremental_gain_vs_none': np.nan, 'note': f'family policy failed: {e}'})
    out=pd.DataFrame(rows)
    out.to_csv(args.outdir/'tutoring_family_sensitivity.csv', index=False)
    print(f'wrote family-level ATE/policy sensitivity to {args.outdir}/tutoring_family_sensitivity.csv')
if __name__=='__main__': main()
