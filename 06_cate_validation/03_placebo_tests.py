#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from policy_learning.common import ensure_dir, load_processed, main_analysis_sample, all_covariates, fit_ols, effect_row_from_model

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('data/osf_unpacked/processed_experiment_data.csv')); ap.add_argument('--outdir',type=Path,default=Path('outputs/cate_validation'))
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=main_analysis_sample(load_processed(args.data))
    outcomes=[c for c in ['student_prior_average_correctness','student_prior_completed_problem_count','student_prior_average_attempt_count'] if c in df.columns]
    rows=[]
    for y in outcomes:
        covs=[c for c in all_covariates(df, ['class','teacher','school']) if c!=y]
        m=fit_ols(df,outcome=y,covariates=covs,fixed_effects=['experiment_id'])
        r=effect_row_from_model(m); r.update({'placebo_outcome':y,'n':int(m.nobs)}); rows.append(r)
    pd.DataFrame(rows).to_csv(args.outdir/'placebo_test_results.csv',index=False)
    print(f'wrote placebo tests to {args.outdir}')
if __name__=='__main__': main()
