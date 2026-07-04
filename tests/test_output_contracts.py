from pathlib import Path
import importlib.util

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_formal_robustness_thresholds_are_encoded():
    from assistments_policy.config import (
        FORMAL_REFIT_PERMUTATION_DRAWS,
        FORMAL_REPEATED_SPLITS,
    )

    assert FORMAL_REFIT_PERMUTATION_DRAWS >= 200
    assert FORMAL_REPEATED_SPLITS >= 100


def test_table5_includes_multiplicity_sensitivity_when_generated():
    path = ROOT / "outputs" / "hte_traditional" / "ols_interaction_results.csv"
    if not path.exists():
        return
    columns = set(pd.read_csv(path, nrows=1).columns)
    assert {"p_value_holm", "p_value_bh_fdr", "multiplicity_family"} <= columns


def test_expanded_loeo_is_explicitly_secondary_when_generated():
    path = (
        ROOT
        / "outputs"
        / "generalization"
        / "leave_one_experiment_out_results_expanded_secondary.csv"
    )
    if not path.exists():
        return
    data = pd.read_csv(path)
    assert data["coding_assumption_dependent"].astype(bool).all()
    assert data["analysis_sample"].str.contains("secondary", case=False).all()


def test_figure_manifest_uses_portable_paths_when_generated():
    path = (
        ROOT
        / "outputs"
        / "behavioral_sciences_figures"
        / "behavioral_sciences_figure_manifest.csv"
    )
    if not path.exists():
        return
    manifest = pd.read_csv(path)
    for column in ["path", "svg", "pdf", "tiff"]:
        assert not manifest[column].astype(str).str.contains(r"\\", regex=False).any()


def test_consistency_checker_normalizes_legacy_windows_paths():
    script = ROOT / "12_quality_checks" / "check_output_consistency.py"
    spec = importlib.util.spec_from_file_location("output_consistency", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    normalized = module.portable_path(
        r"outputs\behavioral_sciences_figures\Figure1_treatment_taxonomy_and_sample_size.png"
    )
    assert normalized == Path(
        "outputs/behavioral_sciences_figures/Figure1_treatment_taxonomy_and_sample_size.png"
    )
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    qa = (ROOT / "QA_Report.md").read_text(encoding="utf-8")
    combined = f"{readme}\n{qa}"
    for label in (f"R{number}" for number in range(3, 6)):
        assert label not in combined
    assert "`pytest` result: 14 passed." in qa
    assert "Primary 20% budget policy gains: ML-targeted 0.135" in qa
    assert "Policy-tree fidelity: 0.812." in qa
    assert "policy values: ML-targeted 0.132" not in qa
    assert "Policy-tree fidelity: 0.807" not in qa
