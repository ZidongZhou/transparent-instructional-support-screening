#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from policy_learning.common import (
    ensure_dir, select_top_k, policy_aipw_value, bootstrap_policy_value_ci,
    policy_aipw_score_frame, fit_nuisance_on_train_predict, base_feature_columns, OUTCOME
)


def constrained_select(scores, protected, k, min_share):
    n = len(scores); m = int(round(k*n)); m = max(0, min(n, m)); out = np.zeros(n, dtype=float)
    if m == 0:
        return out
    prot = np.asarray(protected).astype(bool)
    required = min(int(np.ceil(min_share*m)), int(prot.sum()))
    idxp_pool = np.where(prot)[0]
    idxp = idxp_pool[np.lexsort((idxp_pool, -scores[idxp_pool]))[:required]] if required > 0 else np.array([], dtype=int)
    remaining = np.setdiff1d(np.arange(n), idxp, assume_unique=False)
    idxr = remaining[np.lexsort((remaining, -scores[remaining]))[:max(0, m-len(idxp))]]
    out[np.concatenate([idxp, idxr])] = 1.0
    return out


def protected_masks(d: pd.DataFrame) -> dict[str, np.ndarray]:
    x = pd.to_numeric(d.get('student_prior_average_correctness', pd.Series(np.nan, index=d.index)), errors='coerce')
    low = (x <= x.median()).fillna(False).to_numpy()
    oz = d.get('opportunity_zone', pd.Series('', index=d.index)).fillna('').astype(str).str.lower().eq('yes').to_numpy()
    return {
        'low_prior_only': low,
        'opportunity_zone_only': oz,
        'low_prior_or_opportunity_zone_appendix': low | oz,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--analysis-data', type=Path, default=Path('outputs/policy_learning/policy_three_way_analysis_dataset.csv'))
    ap.add_argument('--cate-col', default='cate_strict_dr_rf')
    ap.add_argument('--outdir', type=Path, default=Path('outputs/policy_learning'))
    ap.add_argument('--budgets', default='0.10,0.20,0.30')
    ap.add_argument('--min-protected-share', type=float, default=0.5)
    ap.add_argument('--n-bootstrap', type=int, default=100)
    ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--data', type=Path, default=None)
    ap.add_argument('--predictions', type=Path, default=None)
    ap.add_argument('--fast', action='store_true')
    args = ap.parse_args(); ensure_dir(args.outdir)
    d = pd.read_csv(args.analysis_data)
    if 'analysis_split' not in d.columns:
        raise ValueError('Strict fairness audit requires policy_three_way_analysis_dataset.csv with analysis_split.')
    train_df = d[d['analysis_split'].astype(str).eq('train')].copy()
    eval_df = d[d['analysis_split'].astype(str).eq('evaluation')].copy()
    features = base_feature_columns(d)
    nuisance = fit_nuisance_on_train_predict(train_df, eval_df, OUTCOME, features, model_kind='rf', random_state=args.seed, fast=args.fast)
    scores = pd.to_numeric(eval_df[args.cate_col], errors='coerce').fillna(eval_df[args.cate_col].median()).to_numpy(float)
    rows = []; score_rows = []
    for group_name, protected in protected_masks(eval_df).items():
        pop_share = float(np.mean(protected))
        for k in [float(x) for x in args.budgets.split(',')]:
            unconstrained = select_top_k(scores, k).astype(float)
            assign = constrained_select(scores, protected, k, args.min_protected_share)
            val = policy_aipw_value(eval_df, assign, nuisance)
            boot = bootstrap_policy_value_ci(eval_df, assign, nuisance, n_boot=args.n_bootstrap, seed=args.seed)
            protected_alloc_share = float(assign[protected].sum()/max(assign.sum(),1))
            uncon_protected_share = float(unconstrained[protected].sum()/max(unconstrained.sum(),1))
            binding = bool(not np.array_equal(assign.astype(int), unconstrained.astype(int)))
            rows.append({**val, **boot,
                         'budget': k, 'policy': f'fairness_constrained_ml_{group_name}_{int(round(k*100))}pct',
                         'policy_family': 'fairness_constrained_ml',
                         'protected_group_definition': group_name,
                         'is_primary_fairness_group': group_name in {'low_prior_only','opportunity_zone_only'},
                         'minimum_required_protected_share': args.min_protected_share,
                         'protected_allocation_share': protected_alloc_share,
                         'unconstrained_ml_protected_allocation_share': uncon_protected_share,
                         'population_protected_share': pop_share,
                         'constraint_binding': binding,
                         'binding_definition': 'selected set differs from unconstrained ML top-k',
                         'evaluation_sample': 'strict_heldout_evaluation_split',
                         'estimator': val['estimator']})
            sf = policy_aipw_score_frame(eval_df, assign, nuisance)
            sf['budget'] = k
            sf['policy'] = f'fairness_constrained_ml_{group_name}_{int(round(k*100))}pct'
            sf['policy_family'] = f'fairness_constrained_ml_{group_name}'
            sf['protected_group_definition'] = group_name
            sf['protected'] = protected
            sf['analysis_sample'] = 'strict_heldout_evaluation_split'
            score_rows.append(sf)
    out = pd.DataFrame(rows)
    out.to_csv(args.outdir/'fairness_constrained_policy_values.csv', index=False)
    if score_rows:
        pd.concat(score_rows, ignore_index=True).to_csv(args.outdir/'fairness_constrained_policy_scores.csv', index=False)
    print(f'wrote strict held-out AIPW fairness constrained policy values to {args.outdir}')

if __name__ == '__main__':
    main()
