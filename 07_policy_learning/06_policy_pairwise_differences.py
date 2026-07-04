#!/usr/bin/env python3
from __future__ import annotations
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
from policy_learning.common import ensure_dir, cluster_bootstrap_mean_ci

DEFAULT_COMPARISONS = [
    ('ml_targeted', 'treat_none'),
    ('ml_targeted', 'random'),
    ('ml_targeted', 'low_prior'),
    ('ml_targeted', 'low_class'),
    ('ml_targeted', 'opportunity_zone_priority'),
    ('fairness_constrained_ml_low_prior_only', 'ml_targeted'),
    ('fairness_constrained_ml_opportunity_zone_only', 'ml_targeted'),
    ('policy_tree', 'ml_targeted'),
]

def _family(policy: str) -> str:
    p = str(policy)
    if p in {'treat_none', 'treat_all'}:
        return p
    return re.sub(r'_\d+pct$', '', p)

def _pick_policy(df: pd.DataFrame, budget: float, family: str) -> pd.DataFrame:
    d = df[np.isclose(pd.to_numeric(df['budget'], errors='coerce'), float(budget))].copy()
    cand = d[d.get('policy_family', d['policy'].map(_family)).astype(str).eq(family)] if 'policy_family' in d.columns else d[d['policy'].map(_family).eq(family)]
    if cand.empty and family in {'treat_none', 'treat_all'}:
        cand = d[d['policy'].astype(str).eq(family)]
    return cand

def paired_diff(score_df: pd.DataFrame, budget: float, fam_a: str, fam_b: str, n_boot: int, seed: int):
    a = _pick_policy(score_df, budget, fam_a)
    b = _pick_policy(score_df, budget, fam_b)
    if a.empty or b.empty:
        return None
    pa = sorted(a['policy'].unique())[0]
    pb = sorted(b['policy'].unique())[0]
    a_cols = ['row_id', 'cluster', 'policy_score', 'incremental_score_vs_none']
    b_cols = ['row_id', 'policy_score', 'incremental_score_vs_none']
    if 'assignment' in a.columns:
        a_cols.append('assignment')
    if 'assignment' in b.columns:
        b_cols.append('assignment')
    a = a[a['policy'].eq(pa)][a_cols].rename(columns={'policy_score': 'score_a', 'incremental_score_vs_none': 'inc_a', 'assignment': 'assignment_a'})
    b = b[b['policy'].eq(pb)][b_cols].rename(columns={'policy_score': 'score_b', 'incremental_score_vs_none': 'inc_b', 'assignment': 'assignment_b'})
    m = a.merge(b, on='row_id', how='inner')
    if m.empty:
        return None
    # Difference in policy value and difference in incremental gain are identical
    # on the same evaluation sample because the treat-none baseline cancels. We
    # therefore report one paired-bootstrap estimand to avoid two inconsistent CIs.
    m['difference_score'] = m['score_a'] - m['score_b']
    est = float(m['difference_score'].mean())
    if {'assignment_a', 'assignment_b'}.issubset(m.columns):
        policies_identical = bool(np.allclose(m['assignment_a'].to_numpy(float), m['assignment_b'].to_numpy(float), atol=1e-12, rtol=0.0))
    else:
        policies_identical = bool(abs(est) < 1e-12)
    if policies_identical or abs(est) < 1e-12:
        ci = {'boot_se': 0.0, 'ci_low': 0.0, 'ci_high': 0.0, 'p_value': 1.0, 'n_boot': int(n_boot)}
    else:
        ci = cluster_bootstrap_mean_ci(m[['cluster', 'difference_score']], 'difference_score', n_boot=n_boot, seed=seed)
    return {
        'budget': budget,
        'policy_a_family': fam_a,
        'policy_b_family': fam_b,
        'policy_a': pa,
        'policy_b': pb,
        'difference_in_value': est,
        'difference_in_incremental_gain': est,
        'bootstrap_se': ci['boot_se'],
        'ci_low': ci['ci_low'],
        'ci_high': ci['ci_high'],
        'p_value': ci['p_value'],
        'policies_identical': policies_identical,
        'near_zero_difference': bool(abs(est) < 1e-12),
        'n_eval_rows': len(m),
        'n_boot': ci['n_boot'],
        'cluster_col': 'student_id',
        'estimator': 'paired cluster bootstrap on held-out AIPW row scores',
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', type=Path, default=Path('outputs/policy_learning/policy_evaluation_aipw_scores.csv'))
    ap.add_argument('--extra-scores', nargs='*', type=Path, default=[Path('outputs/policy_learning/fairness_constrained_policy_scores.csv'), Path('outputs/policy_learning/simple_policy_vs_ml_policy_scores.csv')], help='Additional row-level AIPW score files to append, e.g. fairness-constrained and policy-tree scores.')
    ap.add_argument('--outdir', type=Path, default=Path('outputs/policy_learning'))
    ap.add_argument('--n-bootstrap', type=int, default=200)
    ap.add_argument('--seed', type=int, default=123)
    args = ap.parse_args(); ensure_dir(args.outdir)
    if not args.scores.exists():
        raise FileNotFoundError(f'Missing row-level score file: {args.scores}. Run 07_policy_learning/01_policy_baselines.py first.')
    frames = [pd.read_csv(args.scores)]
    for extra in args.extra_scores or []:
        if extra.exists():
            frames.append(pd.read_csv(extra))
    score_df = pd.concat(frames, ignore_index=True, sort=False)
    if 'policy_family' not in score_df.columns:
        score_df['policy_family'] = score_df['policy'].map(_family)
    else:
        score_df['policy_family'] = score_df['policy_family'].fillna(score_df['policy'].map(_family))
    budgets = sorted([b for b in pd.to_numeric(score_df['budget'], errors='coerce').dropna().unique() if b > 0])
    rows = []
    for k in budgets:
        for a, b in DEFAULT_COMPARISONS:
            r = paired_diff(score_df, k, a, b, args.n_bootstrap, args.seed + int(k * 1000))
            if r is not None:
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(args.outdir / 'policy_pairwise_differences.csv', index=False)
    print(f'wrote paired policy difference bootstrap table to {args.outdir}/policy_pairwise_differences.csv')

if __name__ == '__main__':
    main()
