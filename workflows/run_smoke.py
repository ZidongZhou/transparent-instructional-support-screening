from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")

required = [
    ROOT / "README.md",
    ROOT / "workflows" / "run_pipeline.py",
    ROOT / "src" / "policy_learning" / "common.py",
    ROOT / "07_policy_learning" / "01_policy_baselines.py",
]
missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
if missing:
    raise SystemExit(f"Missing required files: {missing}")

processed = ROOT / "data" / "osf_unpacked" / "processed_experiment_data.csv"
if processed.exists():
    import pandas as pd

    sample = pd.read_csv(processed, nrows=10)
    print(f"Processed data readable: {len(sample.columns)} columns")

subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, check=True)
print("Cross-platform smoke checks passed.")
