#!/usr/bin/env python3
from __future__ import annotations
import argparse, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from policy_learning.common import ensure_dir, load_processed, main_analysis_sample, all_covariates, raw_ate, fit_ols, effect_row_from_model, fit_meta_random_effects, plot_forest, TREATMENT, OUTCOME, COMPLETION


def per_experiment_effects(df):
    rows=[]
    for exp,g in df.groupby('experiment_id'):
        if g[TREATMENT].nunique()!=2 or len(g)<20: continue
        r=raw_ate(g)
        rows.append({'experiment_id':exp,'effect':r['coef'],'se':r['se'],'n':len(g)})
    return pd.DataFrame(rows)


def _experiment_pair_fe_effect(df, outcome=OUTCOME):
    d = df.copy()
    d['experiment_pair'] = d['experiment_id'].astype(str) + '|' + d['independent_measure_pair'].astype(str)
    m = fit_ols(d, outcome=outcome, covariates=[], fixed_effects=['experiment_pair'], robust='cluster', cluster_col='student_id')
    return effect_row_from_model(m)


def _ate_rows_for_sample(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows=[]
    def add(name, res):
        res=dict(res); res.update({'model':name,'n':int(len(df))}); rows.append(res)
    add('raw_difference_in_means', raw_ate(df))
    add('OLS', effect_row_from_model(fit_ols(df, covariates=[], fixed_effects=[])))
    add('OLS + experiment FE', effect_row_from_model(fit_ols(df, covariates=[], fixed_effects=['experiment_id'])))
    for groups,name in [(['student'],'OLS + student covariates'),(['class'],'OLS + class covariates'),(['teacher'],'OLS + teacher covariates'),(['school'],'OLS + Opportunity Zone'),(['student','class','teacher','school'],'OLS + all covariates')]:
        add(name, effect_row_from_model(fit_ols(df, covariates=all_covariates(df, groups), fixed_effects=['experiment_id'])))
    covs=all_covariates(df, ['student','class','teacher','school'])
    add('OLS + all covariates + HC3 robust SE', effect_row_from_model(fit_ols(df, covariates=covs, fixed_effects=['experiment_id'], robust='HC3')))
    add('OLS + all covariates + cluster-robust SE by experiment', effect_row_from_model(fit_ols(df, covariates=covs, fixed_effects=['experiment_id'], robust='cluster', cluster_col='experiment_id')))
    try:
        compact=[c for c in ['student_prior_average_correctness','student_prior_completed_problem_count','class_prior_average_correctness','teacher_account_age_in_days'] if c in df.columns]
        md=df[[OUTCOME,TREATMENT,'experiment_id']+compact].copy().dropna(subset=[OUTCOME,TREATMENT])
        for c in compact:
            md[c]=pd.to_numeric(md[c], errors='coerce').fillna(pd.to_numeric(md[c], errors='coerce').median())
        X=sm.add_constant(md[[TREATMENT]+compact].astype(float))
        m=sm.MixedLM(md[OUTCOME].astype(float), X, groups=md['experiment_id'].astype(str)).fit(reml=False, method='lbfgs', disp=False)
        add('mixed-effects random intercept by experiment', effect_row_from_model(m))
    except Exception as e:
        add('mixed-effects random intercept by experiment', {'coef':np.nan,'se':np.nan,'ci_low':np.nan,'ci_high':np.nan,'p_value':np.nan,'error':str(e)[:200]})
    pe=per_experiment_effects(df)
    meta=fit_meta_random_effects(pe)
    add('random-effects meta-analysis', {'coef':meta['coef'],'se':meta['se'],'ci_low':meta['ci_low'],'ci_high':meta['ci_high'],'p_value':np.nan,'tau2':meta['tau2'],'k':meta['k']})
    return pd.DataFrame(rows), pe


def write_condition_coding_sensitivity(expanded: pd.DataFrame, primary: pd.DataFrame, manual: pd.DataFrame, outdir: Path) -> None:
    specs = [
        ('Primary direction-confirmed sample', primary),
        ('Expanded recorded-direction sample', expanded),
        ('Manual-confirmation-required exploratory subset', manual),
    ]
    rows=[]
    for label,g in specs:
        raw=raw_ate(g)
        fe=_experiment_pair_fe_effect(g)
        rows.append({
            'sensitivity': label,
            'rows': int(len(g)),
            'unique_students': int(g['student_id'].nunique()),
            'raw_difference_sd': raw['coef'],
            'experiment_pair_fe_estimate_sd': fe['coef'],
            'ci_low': fe['ci_low'],
            'ci_high': fe['ci_high'],
            'p_value': fe['p_value'],
            'analytic_role': {'Primary direction-confirmed sample':'primary','Expanded recorded-direction sample':'secondary_expanded','Manual-confirmation-required exploratory subset':'exploratory_consistency'}[label],
        })
    pd.DataFrame(rows).to_csv(outdir / 'condition_coding_supported_only_sensitivity.csv', index=False)


def write_completion_process_sensitivity(primary: pd.DataFrame, expanded: pd.DataFrame, outdir: Path) -> None:
    rows=[]
    for sample_label, source, sample_role in [
        ('Primary direction-confirmed sample', primary, 'primary'),
        ('Expanded recorded-direction sample', expanded, 'secondary_expanded'),
    ]:
        d=source.copy()
        d['experiment_pair'] = d['experiment_id'].astype(str) + '|' + d['independent_measure_pair'].astype(str)
        for analysis, sample, outcome, g in [
            ('Completion process outcome', sample_label, COMPLETION, d),
            ('Learning among completed assignments', sample_label + ' completed assignments only', OUTCOME, d.loc[d[COMPLETION] == 1].copy()),
        ]:
            control = pd.to_numeric(g.loc[g[TREATMENT] == 0, outcome], errors='coerce').dropna()
            treated = pd.to_numeric(g.loc[g[TREATMENT] == 1, outcome], errors='coerce').dropna()
            fe = _experiment_pair_fe_effect(g, outcome=outcome)
            rows.append({
                'analysis': analysis,
                'sample': sample,
                'sample_role': sample_role,
                'control_mean': float(control.mean()),
                'treatment_mean': float(treated.mean()),
                'raw_difference': float(treated.mean() - control.mean()),
                'experiment_pair_fe_estimate': fe['coef'],
                'ci_low': fe['ci_low'],
                'ci_high': fe['ci_high'],
                'p_value': fe['p_value'],
                'n': int(len(g)),
            })
    pd.DataFrame(rows).to_csv(outdir / 'completion_process_sensitivity.csv', index=False)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=Path('data/osf_unpacked/processed_experiment_data.csv'))
    ap.add_argument('--outdir', type=Path, default=Path('outputs/diagnostics'))
    ap.add_argument('--audit', type=Path, default=Path('outputs/taxonomy/condition_coding_validation_by_experiment_pair.csv'))
    ap.add_argument('--include-explanation', action='store_true')
    args=ap.parse_args(); ensure_dir(args.outdir)
    base=load_processed(args.data)
    df=main_analysis_sample(base, include_explanation=args.include_explanation, primary_sample='direction_confirmed', audit_path=args.audit)
    expanded=main_analysis_sample(base, include_explanation=args.include_explanation, primary_sample='expanded_recorded_direction', audit_path=args.audit)
    manual=main_analysis_sample(base, include_explanation=args.include_explanation, primary_sample='manual_confirmation_required', audit_path=args.audit)
    out, pe = _ate_rows_for_sample(df)
    pe.to_csv(args.outdir/'per_experiment_ate.csv', index=False)
    out.to_csv(args.outdir/'ate_robustness_table.csv', index=False)
    expanded_out, expanded_pe = _ate_rows_for_sample(expanded)
    expanded_out.to_csv(args.outdir/'ate_robustness_expanded_recorded_direction.csv', index=False)
    expanded_pe.to_csv(args.outdir/'per_experiment_ate_expanded_recorded_direction.csv', index=False)
    write_condition_coding_sensitivity(expanded, df, manual, args.outdir)
    write_completion_process_sensitivity(df, expanded, args.outdir)
    plot_forest(out, 'model','coef','ci_low','ci_high', args.outdir/'ate_forest_plot.png', 'ATE robustness: direction-confirmed support vs answer-only')
    print(f'wrote {args.outdir}/ate_robustness_table.csv')
if __name__=='__main__': main()
