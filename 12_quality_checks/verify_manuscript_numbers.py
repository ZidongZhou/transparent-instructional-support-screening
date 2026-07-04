#!/usr/bin/env python3
"""Verify direction-confirmed manuscript numbers against generated outputs.

This guardrail checks that the formal table bundle is internally consistent with
The analysis hierarchy uses a primary direction-confirmed sample, expanded recorded-
direction reconstruction, and exploratory manual-confirmation-required subset.
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def close(actual: float, expected: float, tol: float = 5e-4) -> None:
    if abs(float(actual) - float(expected)) > tol:
        raise AssertionError(f"expected {expected}, got {actual}")


def main() -> None:
    sample = pd.read_csv(OUT / "final_tables" / "Table1_sample_description.csv")
    primary = sample.loc[sample["sample"] == "primary_direction_confirmed_support_sample"].iloc[0]
    expanded = sample.loc[sample["sample"] == "expanded_recorded_direction_support_sample"].iloc[0]
    manual = sample.loc[sample["sample"] == "manual_confirmation_required_exploratory_subset"].iloc[0]
    assert int(primary["rows"]) == 3004
    assert int(primary["unique_students"]) == 2087
    assert int(primary["experiments"]) == 5
    assert int(primary["experiment_pair_records"]) == 11
    assert int(expanded["rows"]) == 5366
    assert int(manual["rows"]) == 2362

    # Direction-confirmed policy/CATE data should contain only supported pairs.
    policy_data = pd.read_csv(OUT / "policy_learning" / "policy_three_way_analysis_dataset.csv")
    assert len(policy_data) == 3004
    if "direction_independently_supported" in policy_data.columns:
        assert policy_data["direction_independently_supported"].astype(str).str.lower().isin(["true", "1", "yes"]).all()

    s3 = pd.read_csv(OUT / "final_tables" / "TableS3_supported_only_sensitivity.csv")
    p = s3.loc[s3["sensitivity"] == "Primary direction-confirmed sample"].iloc[0]
    close(p["experiment_pair_fe_estimate_sd"], 0.204996)
    close(p["ci_low"], 0.112557)
    close(p["ci_high"], 0.297434)
    e = s3.loc[s3["sensitivity"] == "Expanded recorded-direction sample"].iloc[0]
    close(e["experiment_pair_fe_estimate_sd"], 0.197122)
    m = s3.loc[s3["sensitivity"] == "Manual-confirmation-required exploratory subset"].iloc[0]
    close(m["experiment_pair_fe_estimate_sd"], 0.187246)

    ate = pd.read_csv(OUT / "final_tables" / "Table4_ATE_robustness.csv")
    raw = ate.loc[ate["model"] == "raw_difference_in_means"].iloc[0]
    close(raw["coef"], 0.205934)
    assert int(raw["n"]) == 3004

    # Supplementary tables must be copied from current outputs rather than stale manuscript values.
    for name in [
        "TableS8_AIPW_GATES_validation.csv",
        "TableS10_repeated_split_stability.csv",
        "TableS12_transparent_rule_competitiveness.csv",
    ]:
        path = OUT / "final_tables" / name
        assert path.exists(), f"missing {name}"
        assert len(pd.read_csv(path)) > 0, f"empty {name}"
    s10 = pd.read_csv(OUT / "final_tables" / "TableS10_repeated_split_stability.csv").iloc[0]
    assert int(s10["n_splits"]) >= 100
    for col in [
        "ml_gain_mean", "ml_gain_sd", "ml_gain_positive_rate",
        "ml_minus_random_positive_rate", "ml_minus_low_prior_positive_rate",
    ]:
        assert pd.notna(s10[col]), f"missing repeated-split summary value: {col}"
    assert 0 <= float(s10["ml_gain_positive_rate"]) <= 1
    assert 0 <= float(s10["ml_minus_random_positive_rate"]) <= 1
    assert 0 <= float(s10["ml_minus_low_prior_positive_rate"]) <= 1
    s12 = pd.read_csv(OUT / "final_tables" / "TableS12_transparent_rule_competitiveness.csv")
    tree = s12.loc[s12["policy_family"].eq("policy_tree")].iloc[0]
    assert 0 <= float(tree["tree_fidelity_to_ml_targeting"]) <= 1
    s8 = pd.read_csv(OUT / "final_tables" / "TableS8_AIPW_GATES_validation.csv")
    assert len(s8) == 5
    assert s8["aipw_effect_sd"].notna().all()
    assert not s8["aipw_effect_sd"].is_monotonic_increasing

    recon_path = OUT / "replication" / "raw_reconstruction_validation.json"
    if recon_path.exists():
        recon = json.loads(recon_path.read_text())
        assert recon["matched_key_rows"] == 76921
        assert recon["official_missing_from_reconstruction_key_rows"] == 0
        assert recon["reconstructed_extra_key_rows"] == 286

    print("Direction-confirmed manuscript number verification passed.")


if __name__ == "__main__":
    main()
