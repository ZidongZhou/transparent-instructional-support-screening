#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from policy_learning.common import ensure_dir, load_processed, main_analysis_sample, raw_ate, TREATMENT

def subgroup_col(df, var):
    if var=='opportunity_zone':
        return df[var].fillna('Missing').astype(str).map(lambda x: 'Opportunity Zone' if x.lower()=='yes' else 'Non-OZ or missing')
    x=pd.to_numeric(df[var], errors='coerce')
    med=x.median()
    return np.where(x<=med, f'low_{var}', f'high_{var}')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data', type=Path, default=Path('data/osf_unpacked/processed_experiment_data.csv')); ap.add_argument('--outdir', type=Path, default=Path('outputs/hte_traditional'))
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=main_analysis_sample(load_processed(args.data))
    moderators=[c for c in ['student_prior_average_correctness','class_prior_average_correctness','teacher_account_age_in_days','opportunity_zone'] if c in df.columns]
    rows=[]
    for z in moderators:
        df['_subgroup']=subgroup_col(df,z)
        for sg,g in df.groupby('_subgroup'):
            if g[TREATMENT].nunique()==2:
                r=raw_ate(g); r.update({'moderator':z,'subgroup':sg,'n':len(g)}); rows.append(r)
    out=pd.DataFrame(rows); out.to_csv(args.outdir/'subgroup_effects.csv',index=False)
    print(f'wrote {args.outdir}/subgroup_effects.csv')
if __name__=='__main__': main()
