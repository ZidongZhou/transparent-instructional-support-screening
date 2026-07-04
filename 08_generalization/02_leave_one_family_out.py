#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from policy_learning.common import ensure_dir, load_processed, main_analysis_sample, base_feature_columns, train_predict_cate, select_top_k, policy_ipw_value, OUTCOME

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('data/osf_unpacked/processed_experiment_data.csv')); ap.add_argument('--outdir',type=Path,default=Path('outputs/generalization')); ap.add_argument('--budget',type=float,default=0.2); ap.add_argument('--method',default='dr_rf'); ap.add_argument('--fast',action='store_true')
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=main_analysis_sample(load_processed(args.data)).reset_index(drop=True); features=base_feature_columns(df)
    rows=[]
    for fam in sorted(df['treatment_family'].dropna().unique()):
        train=df[df['treatment_family']!=fam]; test=df[df['treatment_family']==fam]
        if len(test)<20 or test['treatment'].nunique()!=2 or len(train)<100: continue
        try: tau=train_predict_cate(train,test,features,OUTCOME,args.method,random_state=123,fast=args.fast)
        except Exception as e: rows.append({'heldout_family':fam,'error':str(e)}); continue
        assign=select_top_k(tau,args.budget); val=policy_ipw_value(test.reset_index(drop=True),assign); val.update({'heldout_family':fam,'n':len(test),'budget':args.budget}); rows.append(val)
    out=pd.DataFrame(rows); out.to_csv(args.outdir/'leave_one_family_out_results.csv',index=False)
    if 'incremental_gain_vs_none' in out:
        plt.figure(figsize=(8,5)); plt.axhline(0,linestyle='--',linewidth=1); plt.bar(out['heldout_family'], out['incremental_gain_vs_none']); plt.xticks(rotation=45,ha='right'); plt.ylabel('Incremental gain vs none'); plt.title('Leave-one-family-out generalization'); plt.tight_layout(); plt.savefig(args.outdir/'cross_family_generalization.png',dpi=300); plt.close()
    print(f'wrote leave-one-family outputs to {args.outdir}')
if __name__=='__main__': main()
