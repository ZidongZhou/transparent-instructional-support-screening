#!/usr/bin/env bash
set -euo pipefail

# Run in single-thread mode so tree-based ranks, bootstrap samples, and
# figure/table checks are reproducible across reviewer machines.
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

# If any later step fails, remove full-run completion sentinels so reviewers do
# not mistake an interrupted run for a completed formal rerun.
cleanup_completion_sentinel_on_error() {
  rm -f outputs/_FULL_RUN_COMPLETED.ok outputs/FULL_RUN_COMPLETED.txt 2>/dev/null || true
}
trap cleanup_completion_sentinel_on_error ERR
MODE="${1:-fast}"
DATA_ARCHIVE="${DATA_ARCHIVE:-data/osfstorage-archive.zip}"
DATA_UNPACKED="${DATA_UNPACKED:-data/osf_unpacked}"
DATA_RAW="${DATA_RAW:-data/raw_experiments}"
FAST_FLAG="--fast"
GEN_METHOD="dr_rf"
PERM_N="20"
BOOT_N="50"
RAND_N="100"
PERM_METHOD="dr_rf"
PERM_MAX_TRAIN="1000"
REFIT_PERM_N="20"
REPEATED_SPLIT_N="10"
FAST_CATE_FLAGS="--n-splits 3 --skip-feature-importance"
if [[ "$MODE" == "full" ]]; then
  FAST_FLAG=""
  GEN_METHOD="dr_rf"
  PERM_N="500"
  BOOT_N="300"
  RAND_N="1000"
  PERM_METHOD="dr_rf"
  PERM_MAX_TRAIN="5000"
  REFIT_PERM_N="200"
  REPEATED_SPLIT_N="100"
  FAST_CATE_FLAGS=""
fi

# 01. Prihar et al. 2022 replication and data validation.
# Check the source archive before deleting packaged outputs. This avoids
# accidental loss of the submitted formal outputs when reviewers run the
# source-reconstruction script without first downloading the OSF archive.
if [[ ! -f "$DATA_ARCHIVE" ]]; then
  echo "ERROR: DATA_ARCHIVE not found: $DATA_ARCHIVE" >&2
  echo "Packaged formal outputs are still available. To reproduce from source, download the public OSF archive for Prihar et al. (https://osf.io/59shv/) and set DATA_ARCHIVE=/path/to/osfstorage-archive.zip." >&2
  exit 2
fi

# Always start from a clean output directory unless RUN_DIRTY=1 is explicitly set.
# This prevents stale validation outputs from being copied into final tables.
if [[ "${RUN_DIRTY:-0}" != "1" ]]; then
  rm -rf outputs
fi
mkdir -p outputs

mkdir -p "$(dirname "$DATA_ARCHIVE")"
python 01_replication_prihar2022/00_unpack_osf.py --archive "$DATA_ARCHIVE" --out "$DATA_UNPACKED" --raw-out "$DATA_RAW"
python 01_replication_prihar2022/01_build_processed_from_raw.py --raw-dir "$DATA_RAW" --conditions "$DATA_UNPACKED"/experiment_conditions.csv --official "$DATA_UNPACKED"/processed_experiment_data.csv --out outputs/replication/reconstructed_processed_experiment_data.csv --diagnostics outputs/replication/raw_reconstruction_diagnostics.csv --report outputs/replication/raw_reconstruction_validation.json
python 01_replication_prihar2022/02_reproduce_analysis.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --out outputs/replication

# 02-03. Diagnostics and high-cost tutoring taxonomy.
python 03_taxonomy/01_build_tutoring_taxonomy.py --processed "$DATA_UNPACKED"/processed_experiment_data.csv --out outputs/taxonomy/treatment_taxonomy.csv
python 03_taxonomy/02_validate_taxonomy.py --processed "$DATA_UNPACKED"/processed_experiment_data.csv --taxonomy outputs/taxonomy/treatment_taxonomy.csv --out outputs/taxonomy/taxonomy_validation.json
python 03_taxonomy/03_condition_coding_validation.py --processed "$DATA_UNPACKED"/processed_experiment_data.csv --conditions "$DATA_UNPACKED"/experiment_conditions.csv --out outputs/taxonomy/condition_coding_validation.csv
python 02_diagnostics/04_sample_description.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/policy_paper_tables
python 02_diagnostics/01_balance_tests.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/diagnostics
python 02_diagnostics/02_ate_robustness.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/diagnostics
python 02_diagnostics/03_meta_analysis.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/diagnostics

# 04. Traditional heterogeneity.
python 04_hte_traditional/01_ols_interactions.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/hte_traditional
python 04_hte_traditional/02_subgroup_effects.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/hte_traditional
python 04_hte_traditional/03_marginal_effect_plots.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/hte_traditional

# 05-06. CATE / causal ML robustness and validation.
python 05_causal_ml/00_run_all_causal_ml_models.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/causal_ml --group-col student_id ${FAST_FLAG} ${FAST_CATE_FLAGS:-}
python 05_causal_ml/00_run_all_causal_ml_models.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/causal_ml_experiment_grouped --group-col experiment_id ${FAST_FLAG} ${FAST_CATE_FLAGS:-}
python 06_cate_validation/01_cate_decile_validation.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --predictions outputs/causal_ml/cate_predictions.csv --outdir outputs/cate_validation
python 06_cate_validation/02_gates_analysis.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --predictions outputs/causal_ml/cate_predictions.csv --outdir outputs/cate_validation
python 06_cate_validation/03_placebo_tests.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/cate_validation
python 06_cate_validation/05_nuisance_sensitivity.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/cate_validation

# 07. Strict manuscript policy workflow: CATE trained on train split only, AIPW evaluated on held-out evaluation split.
python 07_policy_learning/01_policy_baselines.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/policy_learning --n-bootstrap ${BOOT_N} --n-random-reps ${RAND_N} ${FAST_FLAG}
python 06_cate_validation/04_permutation_tests.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --analysis-data outputs/policy_learning/policy_three_way_analysis_dataset.csv --outdir outputs/cate_validation --n-permutations ${PERM_N} --method ${PERM_METHOD} --max-train ${PERM_MAX_TRAIN} --cate-col cate_strict_dr_rf ${FAST_FLAG}
python 07_policy_learning/02_budget_constrained_policy.py --policy-values outputs/policy_learning/policy_baseline_values.csv --outdir outputs/policy_learning
python 07_policy_learning/03_cost_sensitive_policy.py --policy-values outputs/policy_learning/aipw_policy_value_with_bootstrap_ci.csv --analysis-data outputs/policy_learning/policy_three_way_analysis_dataset.csv --outdir outputs/policy_learning --cate-col cate_strict_dr_rf
python 07_policy_learning/04_fairness_constrained_policy.py --analysis-data outputs/policy_learning/policy_three_way_analysis_dataset.csv --outdir outputs/policy_learning --n-bootstrap ${BOOT_N} ${FAST_FLAG}
python 07_policy_learning/05_policy_tree.py --analysis-data outputs/policy_learning/policy_three_way_analysis_dataset.csv --outdir outputs/policy_learning ${FAST_FLAG}
python 07_policy_learning/06_policy_pairwise_differences.py --scores outputs/policy_learning/policy_evaluation_aipw_scores.csv --outdir outputs/policy_learning --n-bootstrap ${BOOT_N}
python 07_policy_learning/07_tutoring_family_sensitivity.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/policy_learning ${FAST_FLAG}

# 08. Cross-experiment and cross-family generalization.
python 08_generalization/01_leave_one_experiment_out.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/generalization --method ${GEN_METHOD} --n-bootstrap ${BOOT_N} --include-expanded-secondary ${FAST_FLAG}
python 08_generalization/02_leave_one_family_out.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/generalization --method ${GEN_METHOD} ${FAST_FLAG}
python 08_generalization/03_leave_one_research_question_out.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/generalization --method ${GEN_METHOD} ${FAST_FLAG}

# 09. Opportunity-oriented equity audit.
python 09_equity/01_opportunity_zone_equity.py --analysis-data outputs/policy_learning/policy_three_way_analysis_dataset.csv --policy-scores outputs/policy_learning/policy_evaluation_aipw_scores.csv --outdir outputs/equity --cate-col cate_strict_dr_rf
python 09_equity/02_low_prior_equity.py --analysis-data outputs/policy_learning/policy_three_way_analysis_dataset.csv --policy-scores outputs/policy_learning/policy_evaluation_aipw_scores.csv --outdir outputs/equity --cate-col cate_strict_dr_rf
python 09_equity/03_equity_efficiency_frontier.py --analysis-data outputs/policy_learning/policy_three_way_analysis_dataset.csv --outdir outputs/equity --n-bootstrap ${BOOT_N} --cate-col cate_strict_dr_rf ${FAST_FLAG}

# 10. Optional proximal-outcome appendix robustness.
python 10_surrogate_extension/01_build_surrogate_outcomes.py --data "$DATA_UNPACKED"/processed_experiment_data.csv --out outputs/surrogate_extension/surrogate_analysis_data.csv
python 10_surrogate_extension/02_surrogate_policy_learning.py --data outputs/surrogate_extension/surrogate_analysis_data.csv --outdir outputs/surrogate_extension
python 10_surrogate_extension/03_surrogate_final_transfer.py --data outputs/surrogate_extension/surrogate_analysis_data.csv --predictions outputs/surrogate_extension/surrogate_policy_predictions.csv --outdir outputs/surrogate_extension


# 10b. Reviewer-requested sensitivity bundle.
python 13_reviewer_sensitivity/01_reviewer_sensitivity_bundle.py --analysis-data outputs/policy_learning/policy_three_way_analysis_dataset.csv --raw-data "$DATA_UNPACKED"/processed_experiment_data.csv --outdir outputs/reviewer_sensitivity --n-permutations ${REFIT_PERM_N} --n-splits ${REPEATED_SPLIT_N} ${FAST_FLAG}

# 11. Final paper table/figure bundle.
python 11_tables_figures/make_all_tables.py --outdir outputs/final_tables
python 11_tables_figures/make_all_figures.py --outdir outputs/supplementary_figures
python 11_tables_figures/make_behavioral_sciences_figures.py
python 11_tables_figures/export_appendix.py --outdir outputs/appendix_export
python 11_tables_figures/organize_submission_artifacts.py
# Pre-sentinel consistency check: validates tables, figures, manifests, and formal
# draw counts before the completion marker is written. The final call below
# requires the sentinel in full mode.
python 12_quality_checks/check_output_consistency.py --mode ${MODE} --skip-completion-sentinel
if [[ "$MODE" == "full" ]]; then
  python 12_quality_checks/verify_manuscript_numbers.py
else
  echo "Skipping manuscript-number verification in fast mode because fast outputs are not formal manuscript inference."
fi

python -m pytest -q

# Keep the reproducibility package clean of interpreter cache files.
find . -type d -name "__pycache__" -prune -exec rm -rf {} +
find . -type f -name "*.pyc" -delete

python - <<PY
import json, pathlib
report = {
  'mode': '$MODE',
  'bootstrap_draws': int('$BOOT_N'),
  'permutation_draws': int('$PERM_N'),
  'random_allocation_replicates': int('$RAND_N'),
  'refit_each_permutation_draws': int('$REFIT_PERM_N'),
  'repeated_split_draws': int('$REPEATED_SPLIT_N'),
  'policy_workflow': 'strict train/policy/evaluation split by student_id; CATE and nuisance trained on train split only',
  'formal_manuscript_output': '$MODE' == 'full',
  'latest_revision': 'SUBMISSION_READY_ROBUSTNESS_REVISION; direction-confirmed sample is primary; expanded recorded-direction LOEO is secondary and coding-assumption-dependent; formal settings use 300 bootstrap draws, 500 fixed-policy permutations, 200 refit permutations, 100 repeated splits, and 1000 random-allocation replicates'
}
pathlib.Path('outputs').mkdir(exist_ok=True)
pathlib.Path('outputs/run_check_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
PY

cat > outputs/FULL_RUN_COMPLETED.txt <<EOF
FULL_RUN_EXIT_OK=1
MODE=${MODE}
BOOTSTRAP_DRAWS=${BOOT_N}
PERMUTATION_DRAWS=${PERM_N}
RANDOM_ALLOCATION_REPLICATES=${RAND_N}
REFIT_EACH_PERMUTATION_DRAWS=${REFIT_PERM_N}
REPEATED_SPLIT_DRAWS=${REPEATED_SPLIT_N}
COMPLETED_UTC=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
REVISION=SUBMISSION_READY_ROBUSTNESS_REVISION
EOF
touch outputs/_FULL_RUN_COMPLETED.ok
echo "Full run completion sentinel written to outputs/_FULL_RUN_COMPLETED.ok"

# Final consistency check. In full mode this requires the completion sentinel and
# records it in the quality/hash manifests. If this final check fails, the ERR
# trap removes the sentinel files.
python 12_quality_checks/check_output_consistency.py --mode ${MODE}
