#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python 12_quality_checks/check_output_consistency.py --mode full
python 12_quality_checks/verify_manuscript_numbers.py
python -m pytest -q

echo "Reviewer quick check passed: packaged formal outputs match manuscript numbers."
