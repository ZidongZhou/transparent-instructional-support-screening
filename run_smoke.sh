#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
python - <<'PY'
from pathlib import Path
import pandas as pd
p = Path('data/osfstorage-archive.zip')
if not p.exists():
    print('data/osfstorage-archive.zip not found. Smoke test will still run code-level checks only.')
proc = Path('data/osf_unpacked/processed_experiment_data.csv')
if proc.exists():
    df = pd.read_csv(proc, nrows=10)
    print(f'processed data readable: {proc}, columns={len(df.columns)}')
else:
    print('processed data not found yet; run run_all.sh fast/full to unpack OSF data.')
PY
python -m pytest -q
python - <<'PY'
from pathlib import Path
required = ['README.md','run_all.sh','pyproject.toml','src/policy_learning/common.py','07_policy_learning/01_policy_baselines.py','13_reviewer_sensitivity/01_reviewer_sensitivity_bundle.py']
missing = [x for x in required if not Path(x).exists()]
if missing:
    raise SystemExit(f'Missing required project files: {missing}')
print('smoke checks passed: project structure and tests OK')
PY
