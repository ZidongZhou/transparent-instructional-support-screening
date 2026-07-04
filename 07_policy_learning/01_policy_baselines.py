#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from policy_learning.common import (
    ensure_dir, load_processed, main_analysis_sample,
    policy_aipw_value, bootstrap_policy_value_ci, policy_aipw_score_frame, select_top_k,
    base_feature_columns, group_three_way_split, policy_family_budget, OUTCOME,
    train_predict_cate, fit_nuisance_on_train_predict, save_json
)


def _score_series(d: pd.DataFrame, policy_family: str, cate_col: str, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(d)
    if policy_family == 'random':
        return rng.random(n)
    if policy_family == 'low_prior' and 'student_prior_average_correctness' in d.columns:
        s = pd.to_numeric(d['student_prior_average_correctness'], errors='coerce')
        return -s.fillna(s.median()).to_numpy(float)
    if policy_family == 'low_class' and 'class_prior_average_correctness' in d.columns:
        s = pd.to_numeric(d['class_prior_average_correctness'], errors='coerce')
        return -s.fillna(s.median()).to_numpy(float)
    if policy_family == 'opportunity_zone_priority' and 'opportunity_zone' in d.columns:
        return d['opportunity_zone'].fillna('Missing').astype(str).str.lower().eq('yes').astype(float).to_numpy() + rng.random(n)*1e-9
    if policy_family == 'ml_targeted':
        return pd.to_numeric(d[cate_col], errors='coerce').fillna(d[cate_col].median()).to_numpy(float)
    return rng.random(n)


def assignments_for_eval(eval_df: pd.DataFrame, budget: float, cate_col: str, seed: int = 123) -> dict[str, np.ndarray]:
    """Construct fixed-budget top-k assignments on a strictly held-out evaluation split.

    Random allocation is represented as its expected stochastic policy: each row
    receives high-cost support with probability equal to the budget.  This avoids
    comparing ML to a single noisy random draw while preserving the same expected
    treatment share.
    """
    policies: dict[str, np.ndarray] = {
        'treat_none': np.zeros(len(eval_df), dtype=float),
        'treat_all': np.ones(len(eval_df), dtype=float),
    }
    if budget > 0:
        policies[f'random_{int(round(budget*100))}pct'] = np.full(len(eval_df), float(budget), dtype=float)
    for fam in ['low_prior', 'low_class', 'opportunity_zone_priority', 'ml_targeted']:
        if fam == 'low_prior' and 'student_prior_average_correctness' not in eval_df.columns: continue
        if fam == 'low_class' and 'class_prior_average_correctness' not in eval_df.columns: continue
        if fam == 'opportunity_zone_priority' and 'opportunity_zone' not in eval_df.columns: continue
        scores_eval = _score_series(eval_df, fam, cate_col, seed+17)
        assign = select_top_k(scores_eval, budget).astype(float)
        policies[f'{fam}_{int(round(budget*100))}pct'] = assign
    return policies


def random_replicate_summary(eval_df: pd.DataFrame, budget: float, nuisance, n_reps: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(max(0, n_reps)):
        assign = select_top_k(rng.random(len(eval_df)), budget).astype(float)
        val = policy_aipw_value(eval_df, assign, nuisance)
        rows.append({'budget': budget, 'replicate': r, **val})
    return pd.DataFrame(rows)




def bootstrap_incremental_gain_ci_from_scores(scores: pd.DataFrame, cluster_col: str = 'cluster', n_boot: int = 300, seed: int = 123) -> pd.DataFrame:
    """Cluster bootstrap intervals for incremental gain versus treat-none.

    The policy-value bootstrap intervals in `bootstrap_policy_value_ci` are for
    absolute policy values.  This helper bootstraps the row-level incremental
    AIPW scores directly so manuscript tables can label incremental-gain
    intervals without ambiguity.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for (budget, policy, family), sub in scores.groupby(['budget', 'policy', 'policy_family']):
        clusters = sub[cluster_col].dropna().unique()
        if len(clusters) == 0:
            continue
        by_cluster = sub.groupby(cluster_col)['incremental_score_vs_none'].apply(list).to_dict()
        vals = []
        for _ in range(max(1, n_boot)):
            sampled = rng.choice(clusters, size=len(clusters), replace=True)
            boot_values = []
            for c in sampled:
                boot_values.extend(by_cluster[c])
            vals.append(float(np.mean(boot_values)))
        rows.append({
            'budget': budget,
            'policy': policy,
            'policy_family': family,
            'incremental_gain_vs_none': float(sub['incremental_score_vs_none'].mean()),
            'incremental_boot_se': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            'incremental_ci_low': float(np.percentile(vals, 2.5)),
            'incremental_ci_high': float(np.percentile(vals, 97.5)),
            'n_incremental_boot': int(max(1, n_boot)),
            'incremental_cluster_col': cluster_col,
        })
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=Path('data/osf_unpacked/processed_experiment_data.csv'))
    ap.add_argument('--predictions', type=Path, default=Path('outputs/causal_ml/cate_predictions.csv'), help='Unused in strict mode; kept for backward compatibility.')
    ap.add_argument('--cate-col', default='cate_strict_dr_rf')
    ap.add_argument('--cate-method', default='dr_rf')
    ap.add_argument('--outdir', type=Path, default=Path('outputs/policy_learning'))
    ap.add_argument('--budgets', default='0.05,0.10,0.20,0.30,0.50')
    ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--n-bootstrap', type=int, default=100)
    ap.add_argument('--n-random-reps', type=int, default=200)
    ap.add_argument('--bootstrap-cluster', default='student_id', choices=['student_id','experiment_id'])
    ap.add_argument('--fast', action='store_true')
    args = ap.parse_args(); ensure_dir(args.outdir)

    df = main_analysis_sample(load_processed(args.data)).reset_index(drop=True)
    df['row_id'] = range(len(df))
    d = df.reset_index(drop=True).copy()
    d['analysis_split'] = group_three_way_split(d, group_col='student_id', seed=args.seed).to_numpy()
    features = base_feature_columns(d)
    train_df = d[d['analysis_split'].eq('train')].copy()
    policy_df = d[d['analysis_split'].eq('policy')].copy()
    eval_df = d[d['analysis_split'].eq('evaluation')].copy()

    # Strict manuscript workflow: CATE and nuisance models are fitted only on
    # the train split and then transported to policy/evaluation splits.
    d[args.cate_col] = np.nan
    d.loc[policy_df.index, args.cate_col] = train_predict_cate(train_df, policy_df, features, OUTCOME, args.cate_method, random_state=args.seed, fast=args.fast)
    d.loc[eval_df.index, args.cate_col] = train_predict_cate(train_df, eval_df, features, OUTCOME, args.cate_method, random_state=args.seed, fast=args.fast)
    # Optional train scores are for diagnostics only; they are never used for value estimation.
    try:
        d.loc[train_df.index, args.cate_col] = train_predict_cate(train_df, train_df, features, OUTCOME, args.cate_method, random_state=args.seed, fast=args.fast)
    except Exception:
        pass
    d.to_csv(args.outdir/'policy_three_way_analysis_dataset.csv', index=False)
    support = d.groupby(['experiment_id','independent_measure_pair','analysis_split']).agg(
        n_rows=('row_id','size'),
        n_students=('student_id','nunique'),
        n_treated_observed=('treatment','sum'),
    ).reset_index()
    support['n_control_observed'] = support['n_rows'] - support['n_treated_observed']
    support['has_both_observed_conditions'] = (support['n_treated_observed'] > 0) & (support['n_control_observed'] > 0)
    support.to_csv(args.outdir/'split_support_by_experiment_pair.csv', index=False)

    policy_df = d[d['analysis_split'].eq('policy')].copy()
    eval_df = d[d['analysis_split'].eq('evaluation')].copy()
    nuisance_eval = fit_nuisance_on_train_predict(train_df, eval_df, OUTCOME, features, model_kind='rf', random_state=args.seed, fast=args.fast)
    # Policy split nuisance is exported only to document the strict split; manuscript values use eval split.
    nuisance_policy = fit_nuisance_on_train_predict(train_df, policy_df, OUTCOME, features, model_kind='rf', random_state=args.seed, fast=args.fast)

    rows = []
    score_rows = []
    random_rows = []
    for k in [float(x) for x in args.budgets.split(',')]:
        policies = assignments_for_eval(eval_df, k, args.cate_col, args.seed)
        rr = random_replicate_summary(eval_df, k, nuisance_eval, args.n_random_reps, args.seed + int(k*10000))
        if len(rr):
            random_rows.append(rr)
        for name, assign in policies.items():
            fam, parsed_budget = policy_family_budget(name)
            feasible = name not in ['treat_all', 'treat_none']
            val = policy_aipw_value(eval_df, assign, nuisance_eval)
            boot = bootstrap_policy_value_ci(eval_df, assign, nuisance_eval, cluster_col=args.bootstrap_cluster, n_boot=args.n_bootstrap, seed=args.seed)
            treatment_share = max(float(np.mean(assign)), 1e-9)
            row = {**val, **boot,
                   'budget': k, 'policy': name, 'policy_family': fam, 'parsed_budget': parsed_budget,
                   'budget_feasible': feasible, 'n_treated': float(np.sum(assign)),
                   'gain_per_treated_student': val['incremental_gain_vs_none'] / treatment_share,
                   'analysis_sample': 'primary_direction_confirmed_strict_heldout_evaluation_split',
                   'allocation_rule': 'evaluation-split fixed-budget top-k; random is expected stochastic allocation',
                   'cate_training_scope': 'train_split_only', 'n_train': len(train_df), 'n_policy': len(policy_df), 'n_eval': len(eval_df)}
            rows.append(row)
            sf = policy_aipw_score_frame(eval_df, assign, nuisance_eval, cluster_col=args.bootstrap_cluster)
            sf['budget'] = k; sf['policy'] = name; sf['policy_family'] = fam; sf['budget_feasible'] = feasible
            sf['analysis_sample'] = 'primary_direction_confirmed_strict_heldout_evaluation_split'
            score_rows.append(sf)
    out = pd.DataFrame(rows)
    feasible = out[out['budget_feasible']].copy()
    if len(feasible):
        best = feasible.groupby('budget')['policy_value'].transform('max')
        feasible['regret_relative_to_best_feasible_policy'] = best - feasible['policy_value']
        out = out.merge(feasible[['budget','policy','regret_relative_to_best_feasible_policy']], on=['budget','policy'], how='left')
    else:
        out['regret_relative_to_best_feasible_policy'] = np.nan
    score_df = pd.concat(score_rows, ignore_index=True) if score_rows else pd.DataFrame()
    if len(score_df):
        score_df.to_csv(args.outdir/'policy_evaluation_aipw_scores.csv', index=False)
        inc_ci = bootstrap_incremental_gain_ci_from_scores(score_df, cluster_col='cluster', n_boot=args.n_bootstrap, seed=args.seed + 999)
        inc_ci.to_csv(args.outdir/'incremental_gain_bootstrap_ci.csv', index=False)
        out = out.merge(inc_ci[['budget','policy','incremental_boot_se','incremental_ci_low','incremental_ci_high','n_incremental_boot','incremental_cluster_col']], on=['budget','policy'], how='left')
    out.to_csv(args.outdir/'policy_baseline_values.csv', index=False)
    if random_rows:
        r = pd.concat(random_rows, ignore_index=True)
        r.to_csv(args.outdir/'random_allocation_replicates.csv', index=False)
        summ = r.groupby('budget').agg(
            random_policy_value_mean=('policy_value','mean'),
            random_policy_value_sd=('policy_value','std'),
            random_incremental_gain_mean=('incremental_gain_vs_none','mean'),
            random_incremental_gain_sd=('incremental_gain_vs_none','std'),
            n_random_reps=('replicate','count'),
        ).reset_index()
        # Distribution interval across random allocations, not a CI for the
        # expected random-policy value.  Also report Monte Carlo SE and CI for
        # the replicate mean to prevent manuscript-table ambiguity.
        summ['random_policy_value_interval_low'] = summ['random_policy_value_mean'] - 1.96*summ['random_policy_value_sd']
        summ['random_policy_value_interval_high'] = summ['random_policy_value_mean'] + 1.96*summ['random_policy_value_sd']
        summ['random_incremental_gain_interval_low'] = summ['random_incremental_gain_mean'] - 1.96*summ['random_incremental_gain_sd']
        summ['random_incremental_gain_interval_high'] = summ['random_incremental_gain_mean'] + 1.96*summ['random_incremental_gain_sd']
        summ['random_policy_value_mc_se'] = summ['random_policy_value_sd'] / np.sqrt(summ['n_random_reps'].clip(lower=1))
        summ['random_policy_value_mean_ci_low'] = summ['random_policy_value_mean'] - 1.96*summ['random_policy_value_mc_se']
        summ['random_policy_value_mean_ci_high'] = summ['random_policy_value_mean'] + 1.96*summ['random_policy_value_mc_se']
        summ['random_incremental_gain_mc_se'] = summ['random_incremental_gain_sd'] / np.sqrt(summ['n_random_reps'].clip(lower=1))
        summ['random_incremental_gain_mean_ci_low'] = summ['random_incremental_gain_mean'] - 1.96*summ['random_incremental_gain_mc_se']
        summ['random_incremental_gain_mean_ci_high'] = summ['random_incremental_gain_mean'] + 1.96*summ['random_incremental_gain_mc_se']
        summ.to_csv(args.outdir/'random_allocation_replicate_summary.csv', index=False)
    compact_cols = ['budget','policy_family','policy','budget_feasible','policy_value','boot_se','ci_low','ci_high','n_boot','cluster_col','incremental_gain_vs_none','incremental_boot_se','incremental_ci_low','incremental_ci_high','n_incremental_boot','incremental_cluster_col','gain_per_treated_student','treatment_share','n_treated','regret_relative_to_best_feasible_policy','estimator','analysis_sample','cate_training_scope']
    out[[c for c in compact_cols if c in out.columns]].to_csv(args.outdir/'aipw_policy_value_with_bootstrap_ci.csv', index=False)
    meta = {
        'policy_design': 'primary direction-confirmed sample; strict train/policy/evaluation split by student_id',
        'cate_model_training': 'train split only',
        'policy_assignment': 'fixed-budget top-k on held-out evaluation population; no evaluation outcomes used for assignment',
        'random_baseline': 'expected stochastic random allocation plus random replicate summary',
        'primary_sample': 'direction_confirmed_supported_only', 'n_primary': int(len(d)), 'n_train': int(len(train_df)), 'n_policy': int(len(policy_df)), 'n_eval': int(len(eval_df)),
        'cate_method': args.cate_method, 'cate_col': args.cate_col,
        'n_bootstrap': args.n_bootstrap, 'n_random_reps': args.n_random_reps,
    }
    save_json(meta, args.outdir/'strict_policy_design_metadata.json')
    print(f'wrote strict held-out AIPW policy outputs to {args.outdir}')

if __name__ == '__main__':
    main()
