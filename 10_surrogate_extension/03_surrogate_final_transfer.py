#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from policy_learning.common import ensure_dir, policy_ipw_value, OUTCOME

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('outputs/surrogate_extension/surrogate_analysis_data.csv')); ap.add_argument('--predictions',type=Path,default=Path('outputs/surrogate_extension/surrogate_policy_predictions.csv')); ap.add_argument('--outdir',type=Path,default=Path('outputs/surrogate_extension'))
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=pd.read_csv(args.data); pred=pd.read_csv(args.predictions); d=df.merge(pred,on='row_id')
    rows=[]
    for pol in ['surrogate_policy','final_policy']:
        v=policy_ipw_value(d,d[pol].to_numpy(),OUTCOME); v.update({'policy':pol,'n_treated':int(d[pol].sum())}); rows.append(v)
    overlap=float(((d['surrogate_policy']==1)&(d['final_policy']==1)).sum()/max((d['surrogate_policy']==1).sum(),1))
    out=pd.DataFrame(rows); out['policy_overlap_given_surrogate_treated']=overlap; out.to_csv(args.outdir/'surrogate_outcome_policy_value.csv',index=False)
    plt.figure(figsize=(5,5)); plt.scatter(d['cate_surrogate_completion'], d['cate_final_learning'], s=3, alpha=0.25); plt.xlabel('Surrogate CATE'); plt.ylabel('Final learning CATE'); plt.title('Surrogate vs final-outcome policy signal'); plt.tight_layout(); plt.savefig(args.outdir/'surrogate_vs_final_outcome_policy_overlap.png',dpi=300); plt.close()
    print(f'wrote surrogate-final transfer outputs to {args.outdir}')
if __name__=='__main__': main()
