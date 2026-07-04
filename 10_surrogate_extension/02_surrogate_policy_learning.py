#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from policy_learning.common import ensure_dir, base_feature_columns, train_predict_cate, select_top_k, OUTCOME

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('outputs/surrogate_extension/surrogate_analysis_data.csv')); ap.add_argument('--outdir',type=Path,default=Path('outputs/surrogate_extension')); ap.add_argument('--budget',type=float,default=0.2)
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=pd.read_csv(args.data); features=base_feature_columns(df)
    tau_sur=train_predict_cate(df,df,features,'proximal_assignment_completion',method='dr_rf',fast=True)
    tau_final=train_predict_cate(df,df,features,OUTCOME,method='dr_rf',fast=True)
    out=pd.DataFrame({'row_id':df['row_id'],'cate_surrogate_completion':tau_sur,'cate_final_learning':tau_final,'surrogate_policy':select_top_k(tau_sur,args.budget),'final_policy':select_top_k(tau_final,args.budget)})
    out.to_csv(args.outdir/'surrogate_policy_predictions.csv',index=False)
    print(f'wrote surrogate policy predictions to {args.outdir}')
if __name__=='__main__': main()
