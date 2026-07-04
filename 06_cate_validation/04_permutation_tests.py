#!/usr/bin/env python3
from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from policy_learning.common import (
    ensure_dir, load_processed, main_analysis_sample, read_cate_predictions, train_predict_cate,
    base_feature_columns, policy_aipw_value, policy_ipw_value, select_top_k, TREATMENT, OUTCOME,
    fit_nuisance_on_train_predict, group_three_way_split, save_json
)


def stratified_permute_treatment(df: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Permute treatment indicators within randomized experiment cells."""
    w = df[TREATMENT].copy()
    keys = [c for c in ['experiment_id', 'independent_measure_pair'] if c in df.columns]
    if not keys:
        return pd.Series(rng.permutation(w.to_numpy()), index=df.index)
    out = w.copy()
    for _, idx in df.groupby(keys, sort=False).groups.items():
        idx = list(idx)
        out.loc[idx] = rng.permutation(w.loc[idx].to_numpy())
    return out


def _select_observed_assignment(eval_df: pd.DataFrame, cate_col: str, budget: float) -> np.ndarray:
    cate = pd.to_numeric(eval_df[cate_col], errors='coerce')
    if cate.notna().any():
        fill = float(cate.median())
    else:
        fill = 0.0
    return select_top_k(cate.fillna(fill).to_numpy(float), budget).astype(float)


def fixed_policy_randomization_test(eval_df: pd.DataFrame, observed_assign: np.ndarray, n_perm: int,
                                    rng: np.random.Generator, progress_every: int) -> tuple[pd.DataFrame, float, float]:
    """Fast held-out randomization inference for a fixed learned policy.

    This is the production default because the old implementation refit the full
    DR-RF learner and nuisance forests for every permutation. With 500 draws that
    routinely looks frozen and can exceed interactive/reproducibility time limits.

    The estimand here is deliberately narrower than a refit-each-permutation
    algorithm test: it tests whether the already learned held-out assignment has
    incremental value under the randomized treatment labels, using only the
    evaluation split and preserving treatment counts inside experiment-pair cells.
    Main policy-value tables remain AIPW; this permutation diagnostic uses IPW so
    that no outcome model is re-estimated under artificial treatment labels.
    """
    observed = policy_ipw_value(eval_df, observed_assign)['incremental_gain_vs_none']
    vals: list[dict[str, float | int]] = []
    start = time.time()
    for b in range(n_perm):
        perm_eval = eval_df.copy()
        perm_eval[TREATMENT] = stratified_permute_treatment(perm_eval, rng).astype(float)
        perm_val = policy_ipw_value(perm_eval, observed_assign)['incremental_gain_vs_none']
        vals.append({'permutation': b, 'incremental_gain_vs_none': perm_val})
        if progress_every > 0 and ((b + 1) % progress_every == 0 or (b + 1) == n_perm):
            elapsed = time.time() - start
            print(f'permutation progress: {b + 1}/{n_perm} fixed-policy draws elapsed={elapsed:.1f}s', flush=True)
    out = pd.DataFrame(vals)
    p_emp = (1 + (out['incremental_gain_vs_none'] >= observed).sum()) / (len(out) + 1)
    return out, float(observed), float(p_emp)


def refit_policy_randomization_test(d: pd.DataFrame, train_df: pd.DataFrame, eval_df: pd.DataFrame,
                                    features: list[str], observed_assign: np.ndarray, n_perm: int,
                                    budget: float, method: str, max_train: int, seed: int, fast: bool,
                                    rng: np.random.Generator, progress_every: int) -> tuple[pd.DataFrame, float, float]:
    """Expensive legacy test: refit CATE and nuisance models in every draw."""
    observed_nuis = fit_nuisance_on_train_predict(train_df, eval_df, OUTCOME, features, model_kind='rf', random_state=seed, fast=fast)
    observed = policy_aipw_value(eval_df, observed_assign, observed_nuis)['incremental_gain_vs_none']
    vals: list[dict[str, float | int]] = []
    start = time.time()
    for b in range(n_perm):
        perm = d.copy()
        perm[TREATMENT] = stratified_permute_treatment(perm, rng).astype(float)
        perm_train = perm[perm['analysis_split'].astype(str).eq('train')].copy() if 'analysis_split' in perm.columns else perm.copy()
        if max_train and max_train < len(perm_train):
            train_idx = rng.choice(len(perm_train), size=max_train, replace=False)
            perm_train = perm_train.iloc[train_idx].copy()
        perm_eval = perm.loc[eval_df.index].copy()
        try:
            tau = train_predict_cate(perm_train, perm_eval, features, OUTCOME, method=method, random_state=seed+b, fast=fast)
            nuisance_perm = fit_nuisance_on_train_predict(perm_train, perm_eval, OUTCOME, features, model_kind='rf', random_state=seed+b, fast=fast)
        except Exception as e:
            print(f'WARN permutation {b} CATE/AIPW refit failed: {e}', flush=True)
            tau = rng.normal(0, 1e-6, size=len(perm_eval))
            nuisance_perm = None
        assign = select_top_k(tau, budget)
        vals.append({'permutation': b, 'incremental_gain_vs_none': policy_aipw_value(perm_eval, assign, nuisance_perm)['incremental_gain_vs_none']})
        if progress_every > 0 and ((b + 1) % progress_every == 0 or (b + 1) == n_perm):
            elapsed = time.time() - start
            print(f'permutation progress: {b + 1}/{n_perm} refit draws elapsed={elapsed:.1f}s', flush=True)
    out = pd.DataFrame(vals)
    p_emp = (1 + (out['incremental_gain_vs_none'] >= observed).sum()) / (len(out) + 1)
    return out, float(observed), float(p_emp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=Path('data/osf_unpacked/processed_experiment_data.csv'))
    ap.add_argument('--analysis-data', type=Path, default=Path('outputs/policy_learning/policy_three_way_analysis_dataset.csv'))
    ap.add_argument('--predictions', type=Path, default=Path('outputs/causal_ml/cate_predictions.csv'))
    ap.add_argument('--cate-col', default='cate_strict_dr_rf')
    ap.add_argument('--outdir', type=Path, default=Path('outputs/cate_validation'))
    ap.add_argument('--n-permutations', type=int, default=500)
    ap.add_argument('--budget', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--method', default='dr_rf')
    ap.add_argument('--max-train', type=int, default=5000, help='Optional cap per permutation for refit mode; set >=N for exact full-sample refits.')
    ap.add_argument('--fast', action='store_true')
    ap.add_argument('--refit-cate-each-permutation', action='store_true', help='Legacy exact but slow algorithm: refit CATE and nuisance models in every draw.')
    ap.add_argument('--progress-every', type=int, default=25, help='Print progress every N permutation draws; use 0 to disable.')
    args = ap.parse_args(); ensure_dir(args.outdir)
    rng = np.random.default_rng(args.seed)

    if args.analysis_data.exists():
        d = pd.read_csv(args.analysis_data)
    else:
        df = main_analysis_sample(load_processed(args.data)).reset_index(drop=True)
        df['row_id'] = range(len(df))
        d = read_cate_predictions(args.predictions, df, args.cate_col)
        d['analysis_split'] = group_three_way_split(d, group_col='student_id', seed=args.seed).to_numpy()
    train_df = d[d['analysis_split'].astype(str).eq('train')].copy() if 'analysis_split' in d.columns else d.copy()
    eval_df = d[d['analysis_split'].astype(str).eq('evaluation')].copy() if 'analysis_split' in d.columns else d.copy()
    features = base_feature_columns(d)

    observed_assign = _select_observed_assignment(eval_df, args.cate_col, args.budget)
    if args.refit_cate_each_permutation:
        out, observed, p_emp = refit_policy_randomization_test(
            d=d, train_df=train_df, eval_df=eval_df, features=features,
            observed_assign=observed_assign, n_perm=args.n_permutations,
            budget=args.budget, method=args.method, max_train=args.max_train, seed=args.seed,
            fast=args.fast, rng=rng, progress_every=args.progress_every,
        )
        scheme = 'within experiment_id x independent_measure_pair; refit CATE and nuisance each draw; strict train-only CATE; held-out AIPW evaluation'
        estimator = 'AIPW'
        engine = 'refit_cate_each_permutation'
    else:
        out, observed, p_emp = fixed_policy_randomization_test(
            eval_df=eval_df, observed_assign=observed_assign,
            n_perm=args.n_permutations, rng=rng, progress_every=args.progress_every,
        )
        scheme = 'within experiment_id x independent_measure_pair on evaluation split; fixed learned assignment; held-out IPW randomization inference'
        estimator = 'IPW'
        engine = 'fixed_policy_evaluation_permutation'

    out['observed_incremental_gain_vs_none'] = observed
    out['empirical_p_value_upper_tail'] = p_emp
    out.to_csv(args.outdir/'permutation_policy_value_distribution.csv', index=False)
    summary = pd.DataFrame([{
        'observed_incremental_gain_vs_none': observed,
        'n_permutations': len(out),
        'empirical_p_value_upper_tail': p_emp,
        'budget': args.budget,
        'estimator': estimator,
        'permutation_engine': engine,
        'permutation_scheme': scheme,
    }])
    summary.to_csv(args.outdir/'permutation_test_summary.csv', index=False)
    save_json({
        'n_permutations': int(len(out)),
        'empirical_p_value_upper_tail': p_emp,
        'budget': args.budget,
        'estimator': estimator,
        'permutation_engine': engine,
        'permutation_scheme': scheme,
        'refit_cate_each_permutation': bool(args.refit_cate_each_permutation),
        'note': 'Default full-run engine avoids the previous apparent hang by testing the fixed learned held-out assignment with stratified randomization inference. Use --refit-cate-each-permutation for the slower legacy algorithm.',
    }, args.outdir/'permutation_test_metadata.json')

    plt.figure(figsize=(7,4.5))
    plt.hist(out['incremental_gain_vs_none'], bins=30)
    plt.axvline(observed, linestyle='--', linewidth=1.2)
    plt.xlabel('Incremental gain vs treat-none under permuted labels')
    plt.ylabel('Permutation count')
    plt.tight_layout()
    plt.savefig(args.outdir/'permutation_policy_value_distribution.png', dpi=300)
    plt.close()
    print(f'wrote held-out stratified permutation test to {args.outdir}; empirical p={p_emp:.4f}; engine={engine}', flush=True)

if __name__ == '__main__':
    main()
