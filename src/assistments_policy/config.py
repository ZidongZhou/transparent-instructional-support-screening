from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DATA_ARCHIVE = DATA_DIR / "osfstorage-archive.zip"
DATA_UNPACKED = DATA_DIR / "osf_unpacked"
PROCESSED_DATA = DATA_UNPACKED / "processed_experiment_data.csv"
CONDITION_DATA = DATA_UNPACKED / "experiment_conditions.csv"

OUTPUTS = PROJECT_ROOT / "outputs"
FINAL_TABLES = OUTPUTS / "final_tables"
MAIN_FIGURES = OUTPUTS / "main_figures"
SUPPLEMENTARY_TABLES = OUTPUTS / "supplementary_tables"
SUPPLEMENTARY_FIGURES = OUTPUTS / "supplementary_figures"
POLICY_DATA = OUTPUTS / "policy_learning" / "policy_three_way_analysis_dataset.csv"
DIRECTION_AUDIT = OUTPUTS / "taxonomy" / "condition_coding_validation_by_experiment_pair.csv"

PRIMARY_CATE_COLUMN = "cate_strict_dr_rf"
FORMAL_BOOTSTRAP_DRAWS = 300
FORMAL_FIXED_PERMUTATION_DRAWS = 500
FORMAL_REFIT_PERMUTATION_DRAWS = 200
FORMAL_REPEATED_SPLITS = 100
FORMAL_RANDOM_REPLICATES = 1000
