#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from policy_learning.common import ensure_dir, load_processed, main_analysis_sample, read_cate_predictions, decile_labels, raw_ate, TREATMENT

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('data/osf_unpacked/processed_experiment_data.csv')); ap.add_argument('--predictions',type=Path,default=Path('outputs/causal_ml/cate_predictions.csv')); ap.add_argument('--cate-col',default='cate_dr_rf'); ap.add_argument('--outdir',type=Path,default=Path('outputs/cate_validation'))
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=main_analysis_sample(load_processed(args.data)).reset_index(drop=True); df['row_id']=range(len(df)); d=read_cate_predictions(args.predictions,df,args.cate_col)
    # Deterministic tie-breaker for reproducible rank groups across platforms.
    sort_cols=[args.cate_col]+[c for c in ['student_id','experiment_id','independent_measure_pair','row_id'] if c in d.columns]
    d=d.sort_values(sort_cols, kind='mergesort').reset_index(drop=True)
    d['cate_decile']=decile_labels(d[args.cate_col],10)
    rows=[]
    for dec,g in d.groupby('cate_decile'):
        if g[TREATMENT].nunique()==2:
            r=raw_ate(g); r.update({'cate_decile':int(dec),'mean_predicted_cate':float(g[args.cate_col].mean()),'n':len(g)}); rows.append(r)
    out=pd.DataFrame(rows).sort_values('cate_decile'); out.to_csv(args.outdir/'cate_decile_validation.csv',index=False)
    plt.rcParams.update({
        'font.family':'sans-serif',
        'font.sans-serif':['Arial','Helvetica','DejaVu Sans','sans-serif'],
        'svg.fonttype':'none', 'pdf.fonttype':42, 'font.size':8,
        'axes.spines.top':False, 'axes.spines.right':False,
        'axes.linewidth':0.8, 'legend.frameon':False,
    })
    fig, ax = plt.subplots(figsize=(6.5,3.6))
    ax.axhline(0,linestyle='--',linewidth=0.8,color='#767676')
    ax.errorbar(out['cate_decile'], out['coef'],
                yerr=[out['coef']-out['ci_low'], out['ci_high']-out['coef']],
                fmt='o-', color='#0F4D92', ecolor='#B4C0E4', capsize=2.5,
                label='Observed effect')
    ax.plot(out['cate_decile'], out['mean_predicted_cate'], marker='x',
            color='#42949E', label='Predicted CATE')
    ax.set_xlabel('Predicted-benefit decile')
    ax.set_ylabel('Treatment effect (SD)')
    ax.legend()
    fig.tight_layout(pad=0.8)
    for ext in ['svg','pdf']:
        fig.savefig(args.outdir/f'cate_decile_plot.{ext}',bbox_inches='tight')
    fig.savefig(
        args.outdir/'cate_decile_plot.tiff',dpi=600,bbox_inches='tight',
        pil_kwargs={'compression':'tiff_lzw'},
    )
    fig.savefig(args.outdir/'cate_decile_plot.png',dpi=600,bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {args.outdir}/cate_decile_validation.csv')
if __name__=='__main__': main()
