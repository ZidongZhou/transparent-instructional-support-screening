#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from policy_learning.common import ensure_dir, load_processed, main_analysis_sample, all_covariates, fit_ols, HTE_MODERATORS, TREATMENT

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('data/osf_unpacked/processed_experiment_data.csv')); ap.add_argument('--outdir',type=Path,default=Path('outputs/hte_traditional'))
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=main_analysis_sample(load_processed(args.data))
    covs=all_covariates(df, ['student','class','teacher','school'])
    rows=[]
    for z in [c for c in HTE_MODERATORS if c in df.columns]:
        m=fit_ols(df, covariates=[c for c in covs if c!=z], fixed_effects=['experiment_id'], interactions=[z])
        terms=[t for t in m.params.index if t.startswith(f'{TREATMENT}_x_')]
        for term in terms:
            ci=m.conf_int().loc[term]
            rows.append({'moderator':z,'term':term,'coef':float(m.params[term]),'se':float(m.bse[term]),'ci_low':float(ci.iloc[0]),'ci_high':float(ci.iloc[1]),'p_value':float(m.pvalues[term]),'n':int(m.nobs)})
    out=pd.DataFrame(rows)
    if len(out):
        valid = out["p_value"].notna()
        out["p_value_holm"] = np.nan
        out["p_value_bh_fdr"] = np.nan
        out["significant_holm_0_05"] = False
        out["significant_bh_fdr_0_05"] = False
        if valid.any():
            holm_reject, holm_p, _, _ = multipletests(
                out.loc[valid, "p_value"], alpha=0.05, method="holm"
            )
            fdr_reject, fdr_p, _, _ = multipletests(
                out.loc[valid, "p_value"], alpha=0.05, method="fdr_bh"
            )
            out.loc[valid, "p_value_holm"] = holm_p
            out.loc[valid, "p_value_bh_fdr"] = fdr_p
            out.loc[valid, "significant_holm_0_05"] = holm_reject
            out.loc[valid, "significant_bh_fdr_0_05"] = fdr_reject
        out["multiplicity_family"] = "All prespecified moderator interaction tests in Table 5"
    out.to_csv(args.outdir/'ols_interaction_results.csv', index=False)
    print(f'wrote {args.outdir}/ols_interaction_results.csv')
if __name__=='__main__': main()
