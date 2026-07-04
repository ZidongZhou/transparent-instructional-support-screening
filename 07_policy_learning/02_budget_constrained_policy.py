#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from policy_learning.common import ensure_dir, plot_line, policy_family_budget


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy-values', type=Path, default=Path('outputs/policy_learning/policy_baseline_values.csv'))
    ap.add_argument('--outdir', type=Path, default=Path('outputs/policy_learning'))
    args = ap.parse_args(); ensure_dir(args.outdir)
    df = pd.read_csv(args.policy_values)
    if 'policy_family' not in df.columns:
        parsed = df['policy'].apply(policy_family_budget)
        df['policy_family'] = [x[0] for x in parsed]
        df['parsed_budget'] = [x[1] for x in parsed]
    if 'budget_feasible' not in df.columns:
        df['budget_feasible'] = ~df['policy'].isin(['treat_all','treat_none'])
    # Feasible k-budget policies are plotted by family so 5/10/20 pct versions connect correctly.
    feasible = df[df['budget_feasible']].copy()
    feasible.to_csv(args.outdir/'policy_value_under_budgets.csv', index=False)
    plot_line(feasible, 'budget', 'policy_value', args.outdir/'policy_value_vs_budget.png', '', 'policy_family', xlabel='Budget share', ylabel='AIPW policy value')
    plot_line(feasible, 'budget', 'gain_per_treated_student', args.outdir/'gain_per_treated_student.png', '', 'policy_family', xlabel='Budget share', ylabel='Gain per treated student')
    regret_col = 'regret_relative_to_best_feasible_policy' if 'regret_relative_to_best_feasible_policy' in feasible.columns else 'regret_relative_to_best_observed'
    if regret_col in feasible.columns:
        plot_line(feasible, 'budget', regret_col, args.outdir/'regret_relative_to_best_feasible_policy.png', '', 'policy_family', xlabel='Budget share', ylabel='Regret vs best feasible policy')
    keep = feasible[feasible['policy_family'].isin(['ml_targeted','random','low_prior','low_class','opportunity_zone_priority'])]
    plot_line(keep, 'budget', 'policy_value', args.outdir/'ml_targeted_vs_rule_based_policy.png', '', 'policy_family', xlabel='Budget share', ylabel='AIPW policy value')
    # Keep old filename as a compatibility copy for downstream figure script.
    if (args.outdir/'regret_relative_to_best_feasible_policy.png').exists():
        import shutil
        shutil.copy(args.outdir/'regret_relative_to_best_feasible_policy.png', args.outdir/'regret_relative_to_oracle.png')
    print(f'wrote budget-constrained policy figures to {args.outdir}')

if __name__ == '__main__':
    main()
