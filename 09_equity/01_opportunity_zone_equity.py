#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from policy_learning.common import ensure_dir, cluster_bootstrap_mean_ci


def subgroup_rows(score_df: pd.DataFrame, eval_df: pd.DataFrame, mask: np.ndarray, group_name: str, budget: float, families: set[str]):
    rows=[]
    mdf = eval_df[['row_id','opportunity_zone']].copy()
    mdf['group_mask'] = mask
    for (pol, fam), g0 in score_df[np.isclose(score_df['budget'].astype(float), budget)].groupby(['policy','policy_family']):
        if fam not in families:
            continue
        g = g0.merge(mdf[['row_id','group_mask']], on='row_id', how='left')
        total_assign = max(g['assignment'].sum(), 1)
        pos = np.maximum(g['incremental_score_vs_none'].to_numpy(float), 0)
        pos_total = max(float(pos.sum()), 1e-12)
        for label, mm in [(group_name, g['group_mask'].fillna(False).to_numpy(bool)), (f'Non-{group_name}', ~g['group_mask'].fillna(False).to_numpy(bool))]:
            sub = g.loc[mm].copy()
            if sub.empty:
                continue
            ci = cluster_bootstrap_mean_ci(sub[['cluster','incremental_score_vs_none']], 'incremental_score_vs_none', n_boot=200, seed=321)
            rows.append({
                'policy': pol, 'policy_family': fam, 'budget': budget, 'group': label,
                'population_share': float(mm.mean()),
                'allocation_share': float(g.loc[mm, 'assignment'].sum()/total_assign),
                'benefit_share_positive_incremental_score': float(pos[mm].sum()/pos_total),
                'subgroup_policy_value': float(sub['policy_score'].mean()),
                'subgroup_incremental_gain_vs_none': float(sub['incremental_score_vs_none'].mean()),
                'subgroup_incremental_ci_low': ci['ci_low'],
                'subgroup_incremental_ci_high': ci['ci_high'],
                'subgroup_incremental_p_value': ci['p_value'],
                'estimator': 'held-out AIPW row-score audit',
            })
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--analysis-data',type=Path,default=Path('outputs/policy_learning/policy_three_way_analysis_dataset.csv'))
    ap.add_argument('--policy-scores',type=Path,default=Path('outputs/policy_learning/policy_evaluation_aipw_scores.csv'))
    ap.add_argument('--outdir',type=Path,default=Path('outputs/equity'))
    ap.add_argument('--budget',type=float,default=0.2)
    # Backward compatible unused args.
    ap.add_argument('--data',type=Path,default=None); ap.add_argument('--predictions',type=Path,default=None); ap.add_argument('--cate-col',default='cate_dr_rf')
    args=ap.parse_args(); ensure_dir(args.outdir)
    d=pd.read_csv(args.analysis_data)
    eval_df=d[d['analysis_split'].astype(str).eq('evaluation')].copy() if 'analysis_split' in d.columns else d.copy()
    scores=pd.read_csv(args.policy_scores)
    oz=eval_df.get('opportunity_zone', pd.Series('', index=eval_df.index)).fillna('').astype(str).str.lower().eq('yes').to_numpy()
    families={'ml_targeted','opportunity_zone_priority','random','low_prior'}
    out=pd.DataFrame(subgroup_rows(scores, eval_df, oz, 'Opportunity Zone', args.budget, families))
    out.to_csv(args.outdir/'opportunity_zone_equity.csv',index=False)
    print(f'wrote held-out AIPW Opportunity Zone audit to {args.outdir}')
if __name__=='__main__': main()
