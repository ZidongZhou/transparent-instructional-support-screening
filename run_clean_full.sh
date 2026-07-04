#!/usr/bin/env bash
set -euo pipefail

# Run in single-thread mode so tree-based ranks, bootstrap samples, and
# figure/table checks are reproducible across reviewer machines.
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
# Formal manuscript run. Starts from clean outputs and requires full bootstrap/permutation settings.
# Optional: DATA_ARCHIVE=/absolute/path/to/osfstorage-archive.zip bash run_clean_full.sh
RUN_DIRTY=0 bash run_all.sh full
