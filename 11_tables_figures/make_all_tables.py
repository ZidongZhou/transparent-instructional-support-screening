#!/usr/bin/env python3
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from policy_learning.common import ensure_dir

TABLE_MAP = {
    'Table1_sample_description.csv': 'outputs/policy_paper_tables/table1_sample_description.csv',
    'Table2_treatment_taxonomy.csv': 'outputs/taxonomy/treatment_taxonomy.csv',
    'Table3_balance_check.csv': 'outputs/diagnostics/balance_table.csv',
    'Table4_ATE_robustness.csv': 'outputs/diagnostics/ate_robustness_table.csv',
    'Table5_OLS_interaction_heterogeneity.csv': 'outputs/hte_traditional/ols_interaction_results.csv',
    'Table6_CATE_model_comparison.csv': 'outputs/causal_ml/cate_model_comparison.csv',
    'Table6b_experiment_grouped_CATE_model_comparison.csv': 'outputs/causal_ml_experiment_grouped/cate_model_comparison.csv',
    'Table7_CATE_validation.csv': 'outputs/cate_validation/gates_results.csv',
    'Table8_budget_policy_value.csv': 'outputs/policy_learning/policy_value_under_budgets.csv',
    'Table8b_AIPW_policy_value_with_bootstrap_CI.csv': 'outputs/policy_learning/aipw_policy_value_with_bootstrap_ci.csv',
    'Table8c_policy_pairwise_differences.csv': 'outputs/policy_learning/policy_pairwise_differences.csv',
    'Table9_cost_sensitive_net_benefit.csv': 'outputs/policy_learning/cost_adjusted_net_benefit_aipw_heldout.csv',
    'Table10_leave_one_experiment_out.csv': 'outputs/generalization/leave_one_experiment_out_results.csv',
    'Table11_fairness_constrained_policy.csv': 'outputs/policy_learning/fairness_constrained_policy_values.csv',
    'Table11b_equity_efficiency_frontier.csv': 'outputs/equity/equity_efficiency_frontier.csv',
    'Table12_policy_tree_comparison.csv': 'outputs/policy_learning/simple_policy_vs_ml_policy.csv',
    'Table13_tutoring_family_sensitivity.csv': 'outputs/policy_learning/tutoring_family_sensitivity.csv',
    'Appendix_Table13_surrogate_extension.csv': 'outputs/surrogate_extension/surrogate_outcome_policy_value.csv',
    'Appendix_condition_coding_validation.csv': 'outputs/taxonomy/condition_coding_validation.csv',
    'Appendix_condition_coding_validation_by_experiment_pair.csv': 'outputs/taxonomy/condition_coding_validation_by_experiment_pair.csv',
    'Appendix_experiment_pair_level_balance.csv': 'outputs/diagnostics/experiment_pair_balance_table.csv',
    'Appendix_condition_coding_supported_only_sensitivity.csv': 'outputs/diagnostics/condition_coding_supported_only_sensitivity.csv',
    'Appendix_completion_process_sensitivity.csv': 'outputs/diagnostics/completion_process_sensitivity.csv',
    'Appendix_split_support_by_experiment_pair.csv': 'outputs/policy_learning/split_support_by_experiment_pair.csv',
    'Appendix_S7_treatment_direction_stress_test.csv': 'outputs/reviewer_sensitivity/S7_treatment_direction_stress_test.csv',
    'Appendix_S7b_supported_only_pipeline_sensitivity.csv': 'outputs/reviewer_sensitivity/S7b_supported_only_pipeline_sensitivity.csv',
    'Appendix_S8_AIPW_GATES_validation.csv': 'outputs/reviewer_sensitivity/S8_aipw_gates_validation.csv',
    'Appendix_S9_refit_each_permutation_diagnostic.csv': 'outputs/reviewer_sensitivity/S9_refit_each_permutation_diagnostic.csv',
    'Appendix_S10_repeated_split_stability.csv': 'outputs/reviewer_sensitivity/S10_repeated_split_stability.csv',
    'Appendix_S10_repeated_split_stability_summary.csv': 'outputs/reviewer_sensitivity/S10_repeated_split_stability_summary.csv',
    'Appendix_S11_completion_cost_utility_sensitivity.csv': 'outputs/reviewer_sensitivity/S11_completion_cost_utility_sensitivity.csv',
    'Appendix_S12_transparent_rule_competitiveness.csv': 'outputs/reviewer_sensitivity/S12_transparent_rule_competitiveness.csv',

    # Standardized supplementary table filenames for editor/reviewer lookup.
    'TableS1_condition_coding_audit.csv': 'outputs/taxonomy/condition_coding_validation_by_experiment_pair.csv',
    'TableS2_experiment_pair_balance.csv': 'outputs/diagnostics/experiment_pair_balance_table.csv',
    'TableS3_supported_only_sensitivity.csv': 'outputs/diagnostics/condition_coding_supported_only_sensitivity.csv',
    'TableS4_completion_process_sensitivity.csv': 'outputs/diagnostics/completion_process_sensitivity.csv',
    'TableS5_policy_pairwise_bootstrap.csv': 'outputs/policy_learning/policy_pairwise_differences.csv',
    'TableS6_leave_one_experiment_out.csv': 'outputs/generalization/leave_one_experiment_out_results.csv',
    'TableS6b_expanded_secondary_LOEO.csv': 'outputs/generalization/leave_one_experiment_out_results_expanded_secondary.csv',
    'TableS7_treatment_direction_stress_test.csv': 'outputs/reviewer_sensitivity/S7_treatment_direction_stress_test.csv',
    'TableS8_AIPW_GATES_validation.csv': 'outputs/reviewer_sensitivity/S8_aipw_gates_validation.csv',
    'TableS9_refit_each_permutation.csv': 'outputs/reviewer_sensitivity/S9_refit_each_permutation_diagnostic.csv',
    'TableS10_repeated_split_stability.csv': 'outputs/reviewer_sensitivity/S10_repeated_split_stability_summary.csv',
    'TableS11_completion_cost_utility.csv': 'outputs/reviewer_sensitivity/S11_completion_cost_utility_sensitivity.csv',
    'TableS12_transparent_rule_competitiveness.csv': 'outputs/reviewer_sensitivity/S12_transparent_rule_competitiveness.csv',
    'TableS13_integrated_robustness_summary.csv': 'outputs/eleven_modules/module11_integrated_reasonableness_report.csv',
    'TableS14_moderator_multiplicity_sensitivity.csv': 'outputs/hte_traditional/ols_interaction_results.csv',
}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--outdir',type=Path,default=Path('outputs/final_tables')); args=ap.parse_args(); ensure_dir(args.outdir)
    manifest=[]
    for table, src in TABLE_MAP.items():
        p=Path(src)
        if p.exists():
            df=pd.read_csv(p); out=args.outdir/table; df.to_csv(out,index=False); manifest.append({'table':table,'source':src,'rows':len(df),'status':'copied'})
        else:
            manifest.append({'table':table,'source':src,'rows':0,'status':'missing'})
    pd.DataFrame(manifest).to_csv(args.outdir/'table_manifest.csv',index=False)
    print(f'wrote final table bundle to {args.outdir}')
if __name__=='__main__': main()
