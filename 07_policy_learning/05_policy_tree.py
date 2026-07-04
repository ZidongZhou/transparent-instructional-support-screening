#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from policy_learning.common import (
    ensure_dir, base_feature_columns, encode_features, select_top_k,
    policy_aipw_value, policy_aipw_score_frame, fit_nuisance_on_train_predict, OUTCOME
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--analysis-data', type=Path, default=Path('outputs/policy_learning/policy_three_way_analysis_dataset.csv'))
    ap.add_argument('--cate-col', default='cate_strict_dr_rf')
    ap.add_argument('--outdir', type=Path, default=Path('outputs/policy_learning'))
    ap.add_argument('--budget', type=float, default=0.2)
    ap.add_argument('--max-depth', type=int, default=3)
    ap.add_argument('--seed', type=int, default=123)
    # Backward compatible unused args
    ap.add_argument('--data', type=Path, default=None)
    ap.add_argument('--predictions', type=Path, default=None)
    ap.add_argument('--fast', action='store_true')
    args = ap.parse_args(); ensure_dir(args.outdir)
    d = pd.read_csv(args.analysis_data)
    if 'analysis_split' not in d.columns:
        raise ValueError('Budget-matched policy tree requires policy_three_way_analysis_dataset.csv with analysis_split.')
    features = base_feature_columns(d)
    train_nuis = d[d['analysis_split'].astype(str).eq('train')].copy()
    policy = d[d['analysis_split'].astype(str).eq('policy')].copy()
    eval_df = d[d['analysis_split'].astype(str).eq('evaluation')].copy()
    # Tree learns an interpretable approximation to the ML top-k rule on the policy split.
    target_policy = select_top_k(pd.to_numeric(policy[args.cate_col], errors='coerce').fillna(policy[args.cate_col].median()).to_numpy(float), args.budget)
    pre = encode_features(policy, features)
    X_policy = pre.fit_transform(policy[features])
    clf = DecisionTreeClassifier(max_depth=args.max_depth, min_samples_leaf=max(10, int(0.02*len(policy))), random_state=args.seed).fit(X_policy, target_policy)
    X_eval = pre.transform(eval_df[features])
    if hasattr(clf, 'predict_proba') and len(getattr(clf, 'classes_', [])) == 2:
        # Budget-matched tree: use tree probability score and select top budget share.
        cls = list(clf.classes_).index(1)
        tree_score = clf.predict_proba(X_eval)[:, cls]
    else:
        tree_score = clf.predict(X_eval).astype(float)
    pred_budget_matched = select_top_k(tree_score, args.budget).astype(float)
    ml_eval = select_top_k(pd.to_numeric(eval_df[args.cate_col], errors='coerce').fillna(eval_df[args.cate_col].median()).to_numpy(float), args.budget).astype(float)
    rng = np.random.default_rng(args.seed)
    random_eval = np.full(len(eval_df), args.budget, dtype=float)
    low_prior_eval = select_top_k(-pd.to_numeric(eval_df.get('student_prior_average_correctness', pd.Series(np.zeros(len(eval_df)))), errors='coerce').fillna(0).to_numpy(), args.budget).astype(float)
    nuisance = fit_nuisance_on_train_predict(train_nuis, eval_df, OUTCOME, features, model_kind='rf', random_state=args.seed, fast=args.fast)
    vals = []
    score_rows = []
    policy_defs = [
        ('budget_matched_policy_tree', 'policy_tree', pred_budget_matched),
        ('ml_targeted_same_budget', 'ml_targeted', ml_eval),
        ('low_prior_same_budget', 'low_prior', low_prior_eval),
        ('random_expected_same_budget', 'random', random_eval),
    ]
    for name, family, assign in policy_defs:
        v = policy_aipw_value(eval_df, assign, nuisance)
        v.update({'policy': name, 'policy_family': family, 'budget': args.budget, 'n_treated': float(assign.sum()), 'treatment_share': float(np.mean(assign)), 'evaluation': 'strict_heldout_student_group_split'})
        vals.append(v)
        sf = policy_aipw_score_frame(eval_df, assign, nuisance)
        sf['policy'] = name
        sf['policy_family'] = family
        sf['budget'] = args.budget
        sf['analysis_sample'] = 'strict_heldout_evaluation_split'
        score_rows.append(sf)
    out = pd.DataFrame(vals)
    fidelity = float(np.mean(pred_budget_matched == ml_eval)) if len(eval_df) else np.nan
    out['tree_fidelity_to_ml_targeting'] = fidelity
    out['tree_comparison_type'] = 'budget-matched top-k using tree probability scores'
    out.to_csv(args.outdir/'simple_policy_vs_ml_policy.csv', index=False)
    if score_rows:
        pd.concat(score_rows, ignore_index=True).to_csv(args.outdir/'simple_policy_vs_ml_policy_scores.csv', index=False)
    try:
        names = list(pre.get_feature_names_out())
    except Exception:
        names = features
    (args.outdir/'policy_tree_rules.txt').write_text(export_text(clf, feature_names=[str(x) for x in names]), encoding='utf-8')
    plt.figure(figsize=(13,7))
    plot_tree(clf, feature_names=[str(x) for x in names], class_names=['low-cost','high-cost'], filled=False, max_depth=args.max_depth, fontsize=8)
    plt.tight_layout(); plt.savefig(args.outdir/'policy_tree.png', dpi=300); plt.close()
    print(f'wrote budget-matched out-of-sample policy tree outputs to {args.outdir}')

if __name__ == '__main__':
    main()
