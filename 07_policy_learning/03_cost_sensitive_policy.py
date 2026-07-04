#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from policy_learning.common import ensure_dir, policy_family_budget, select_top_k


def _score_series(d: pd.DataFrame, family: str, cate_col: str, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(d)
    if family == 'random':
        return rng.random(n)
    if family == 'low_prior' and 'student_prior_average_correctness' in d.columns:
        s = pd.to_numeric(d['student_prior_average_correctness'], errors='coerce')
        return -s.fillna(s.median()).to_numpy(float)
    if family == 'low_class' and 'class_prior_average_correctness' in d.columns:
        s = pd.to_numeric(d['class_prior_average_correctness'], errors='coerce')
        return -s.fillna(s.median()).to_numpy(float)
    if family == 'opportunity_zone_priority' and 'opportunity_zone' in d.columns:
        return d['opportunity_zone'].fillna('').astype(str).str.lower().eq('yes').astype(float).to_numpy() + rng.random(n)*1e-9
    if family == 'ml_targeted' and cate_col in d.columns:
        s = pd.to_numeric(d[cate_col], errors='coerce')
        return s.fillna(s.median()).to_numpy(float)
    if family == 'treat_all':
        return np.ones(n)
    return rng.random(n)


def mean_policy_cost(eval_df: pd.DataFrame, family: str, budget: float, cate_col: str, seed: int = 123) -> tuple[float, float, float]:
    cost = pd.to_numeric(eval_df.get('cost_level', pd.Series(np.ones(len(eval_df)), index=eval_df.index)), errors='coerce').fillna(1).to_numpy(float)
    # Keep the cost estimand aligned with the primary policy-value estimand.
    # The random baseline in 01_policy_baselines is an expected stochastic
    # random-k policy (each student has assignment probability = budget), not a
    # single random top-k draw.  Therefore its expected cost is budget times the
    # mean scenario cost index.
    if family == 'random':
        return float(budget * np.mean(cost)), float(budget), float(budget * len(eval_df))
    if family == 'treat_none':
        assign = np.zeros(len(eval_df), dtype=float)
    elif family == 'treat_all':
        assign = np.ones(len(eval_df), dtype=float)
    else:
        assign = select_top_k(_score_series(eval_df, family, cate_col, seed+17), budget).astype(float)
    return float(np.mean(assign * cost)), float(np.mean(assign)), float(assign.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy-values', type=Path, default=Path('outputs/policy_learning/aipw_policy_value_with_bootstrap_ci.csv'))
    ap.add_argument('--analysis-data', type=Path, default=Path('outputs/policy_learning/policy_three_way_analysis_dataset.csv'))
    ap.add_argument('--cate-col', default='cate_strict_dr_rf')
    ap.add_argument('--outdir', type=Path, default=Path('outputs/policy_learning'))
    ap.add_argument('--lambdas', default='0,0.1,0.2,0.5,1.0,2.0')
    ap.add_argument('--seed', type=int, default=123)
    args = ap.parse_args(); ensure_dir(args.outdir)
    if not args.policy_values.exists():
        raise FileNotFoundError(f'Missing held-out AIPW policy value table: {args.policy_values}. Run 01_policy_baselines first.')
    vals = pd.read_csv(args.policy_values)
    if args.analysis_data.exists():
        d = pd.read_csv(args.analysis_data)
        eval_df = d[d['analysis_split'].astype(str).eq('evaluation')].copy() if 'analysis_split' in d.columns else d.copy()
    else:
        eval_df = pd.DataFrame()
    rows = []
    for _, r in vals.iterrows():
        fam = str(r.get('policy_family') or policy_family_budget(str(r['policy']))[0])
        budget = float(r['budget'])
        if len(eval_df):
            mean_cost, treatment_share, n_treated = mean_policy_cost(eval_df, fam, budget, args.cate_col, args.seed)
        else:
            treatment_share = float(r.get('treatment_share', 0.0)); n_treated = int(r.get('n_treated', 0)); mean_cost = treatment_share
        for lam in [float(x) for x in args.lambdas.split(',')]:
            rows.append({
                'budget': budget,
                'policy': r['policy'],
                'policy_family': fam,
                'budget_feasible': bool(r.get('budget_feasible', True)),
                'lambda': lam,
                'policy_value_heldout_aipw': float(r['policy_value']),
                'policy_value_ci_low': r.get('ci_low', np.nan),
                'policy_value_ci_high': r.get('ci_high', np.nan),
                'incremental_gain_vs_none': float(r['incremental_gain_vs_none']),
                'mean_scenario_cost_index': mean_cost,
                'treatment_share': treatment_share,
                'n_treated': n_treated,
                'cost_adjusted_net_value': float(r['incremental_gain_vs_none']) - lam * mean_cost,
                'evaluation_sample': 'heldout_evaluation_split',
                'value_estimator': 'AIPW; reused from primary policy-value table',
                'cost_interpretation': 'scenario-based platform cost index, not real dollars',
            })
    out = pd.DataFrame(rows)
    out.to_csv(args.outdir/'cost_adjusted_net_benefit.csv', index=False)
    out.to_csv(args.outdir/'cost_adjusted_net_benefit_aipw_heldout.csv', index=False)
    plot = out[(out['budget'].round(2) == 0.20) & (out['policy_family'].isin(['ml_targeted','random','low_prior','low_class','opportunity_zone_priority','treat_all','treat_none']))].copy()
    plt.figure(figsize=(8,5))
    for fam, g in plot.groupby('policy_family'):
        gg = g.sort_values('lambda')
        plt.plot(gg['lambda'], gg['cost_adjusted_net_value'], marker='o', label=fam)
    plt.axhline(0, linestyle='--', linewidth=1)
    plt.xlabel('Cost weight lambda')
    plt.ylabel('Cost-adjusted net value')
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(args.outdir/'net_value_vs_cost_weight.png', dpi=300)
    plt.close()
    feasible = out[out['budget_feasible'].astype(bool)].copy()
    if len(feasible):
        idx = feasible.groupby('lambda')['cost_adjusted_net_value'].idxmax()
        feasible.loc[idx].sort_values('lambda').to_csv(args.outdir/'optimal_budget_under_cost_assumptions.csv', index=False)
    print(f'wrote held-out AIPW cost-sensitive policy outputs to {args.outdir}')

if __name__ == '__main__':
    main()
