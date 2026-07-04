#!/usr/bin/env bash
set -euo pipefail
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
mkdir -p outputs/eleven_modules
for s in \
  14_eleven_modules/01_direction_evidence_audit.py \
  14_eleven_modules/02_confirmed_only_sensitivity.py \
  14_eleven_modules/03_direction_multiverse_tipping.py \
  14_eleven_modules/04_experiment_meta_leave_one_out.py \
  14_eleven_modules/05_randomization_permutation.py \
  14_eleven_modules/06_ml_vs_transparent_rules.py \
  14_eleven_modules/07_multi_budget_policy_curve.py \
  14_eleven_modules/08_completion_cost_net_benefit.py \
  14_eleven_modules/09_negative_control_falsification.py \
  14_eleven_modules/10_reproducibility_audit.py \
  14_eleven_modules/11_integrated_reasonableness_report.py; do
  echo "===== Running $s ====="
  python "$s"
done
