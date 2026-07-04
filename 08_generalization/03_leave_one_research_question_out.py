#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from policy_learning.common import ensure_dir, load_processed, main_analysis_sample, base_feature_columns, train_predict_cate, select_top_k, policy_ipw_value, OUTCOME

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('data/osf_unpacked/processed_experiment_data.csv')); ap.add_argument('--outdir',type=Path,default=Path('outputs/generalization')); ap.add_argument('--budget',type=float,default=0.2); ap.add_argument('--method',default='dr_rf'); ap.add_argument('--fast',action='store_true')
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=main_analysis_sample(load_processed(args.data)).reset_index(drop=True); features=base_feature_columns(df)
    rows=[]
    for rq in sorted(df['independent_measure_pair'].unique()):
        train=df[df['independent_measure_pair']!=rq]; test=df[df['independent_measure_pair']==rq]
        if len(test)<20 or test['treatment'].nunique()!=2 or len(train)<100: continue
        try: tau=train_predict_cate(train,test,features,OUTCOME,args.method,random_state=123,fast=args.fast)
        except Exception as e: rows.append({'heldout_research_question':rq,'error':str(e)}); continue
        val=policy_ipw_value(test.reset_index(drop=True), select_top_k(tau,args.budget)); val.update({'heldout_research_question':rq,'n':len(test),'budget':args.budget}); rows.append(val)
    pd.DataFrame(rows).to_csv(args.outdir/'leave_one_research_question_results.csv',index=False)
    print(f'wrote leave-one-research-question results to {args.outdir}')
if __name__=='__main__': main()
