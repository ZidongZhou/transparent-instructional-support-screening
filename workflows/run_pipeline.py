from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(args: list[str]) -> None:
    printable = " ".join(args)
    print(f"\n>>> {printable}", flush=True)
    subprocess.run(args, cwd=ROOT, check=True, env=os.environ.copy())


def py(script: str, *args: object) -> None:
    run([sys.executable, script, *(str(x) for x in args if str(x))])


def settings(mode: str) -> dict[str, object]:
    if mode == "full":
        return {
            "fast": False,
            "bootstrap": 300,
            "fixed_permutation": 500,
            "random_replicates": 1000,
            "refit_permutation": 200,
            "repeated_splits": 100,
            "permutation_max_train": 5000,
        }
    return {
        "fast": True,
        "bootstrap": 50,
        "fixed_permutation": 20,
        "random_replicates": 100,
        "refit_permutation": 20,
        "repeated_splits": 10,
        "permutation_max_train": 1000,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cross-platform reproduction workflow for the manuscript."
    )
    parser.add_argument("mode", choices=("fast", "full"), nargs="?", default="fast")
    parser.add_argument(
        "--data-archive",
        type=Path,
        default=ROOT / "data" / "osfstorage-archive.zip",
    )
    parser.add_argument(
        "--keep-outputs",
        action="store_true",
        help="Do not clear outputs before running. Intended only for debugging.",
    )
    args = parser.parse_args()
    cfg = settings(args.mode)
    archive = args.data_archive.resolve()
    if not archive.exists():
        raise SystemExit(f"Source archive not found: {archive}")

    os.environ.update(
        {
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": str(ROOT / "src")
            + os.pathsep
            + os.environ.get("PYTHONPATH", ""),
        }
    )

    outputs = ROOT / "outputs"
    sentinels = [
        outputs / "_FULL_RUN_COMPLETED.ok",
        outputs / "FULL_RUN_COMPLETED.txt",
    ]
    for sentinel in sentinels:
        sentinel.unlink(missing_ok=True)
    if outputs.exists() and not args.keep_outputs:
        shutil.rmtree(outputs)
    outputs.mkdir(parents=True, exist_ok=True)

    data_unpacked = ROOT / "data" / "osf_unpacked"
    data_raw = ROOT / "data" / "raw_experiments"
    processed = data_unpacked / "processed_experiment_data.csv"
    conditions = data_unpacked / "experiment_conditions.csv"
    fast = ["--fast"] if cfg["fast"] else []

    try:
        py(
            "01_replication_prihar2022/00_unpack_osf.py",
            "--archive",
            archive,
            "--out",
            data_unpacked,
            "--raw-out",
            data_raw,
        )
        py(
            "01_replication_prihar2022/01_build_processed_from_raw.py",
            "--raw-dir",
            data_raw,
            "--conditions",
            conditions,
            "--official",
            processed,
            "--out",
            "outputs/replication/reconstructed_processed_experiment_data.csv",
            "--diagnostics",
            "outputs/replication/raw_reconstruction_diagnostics.csv",
            "--report",
            "outputs/replication/raw_reconstruction_validation.json",
        )
        py(
            "01_replication_prihar2022/02_reproduce_analysis.py",
            "--data",
            processed,
            "--out",
            "outputs/replication",
        )
        py(
            "03_taxonomy/01_build_tutoring_taxonomy.py",
            "--processed",
            processed,
            "--out",
            "outputs/taxonomy/treatment_taxonomy.csv",
        )
        py(
            "03_taxonomy/02_validate_taxonomy.py",
            "--processed",
            processed,
            "--taxonomy",
            "outputs/taxonomy/treatment_taxonomy.csv",
            "--out",
            "outputs/taxonomy/taxonomy_validation.json",
        )
        py(
            "03_taxonomy/03_condition_coding_validation.py",
            "--processed",
            processed,
            "--conditions",
            conditions,
            "--out",
            "outputs/taxonomy/condition_coding_validation.csv",
        )
        for script, outdir in [
            ("02_diagnostics/04_sample_description.py", "outputs/policy_paper_tables"),
            ("02_diagnostics/01_balance_tests.py", "outputs/diagnostics"),
            ("02_diagnostics/02_ate_robustness.py", "outputs/diagnostics"),
            ("02_diagnostics/03_meta_analysis.py", "outputs/diagnostics"),
            ("04_hte_traditional/01_ols_interactions.py", "outputs/hte_traditional"),
            ("04_hte_traditional/02_subgroup_effects.py", "outputs/hte_traditional"),
            ("04_hte_traditional/03_marginal_effect_plots.py", "outputs/hte_traditional"),
        ]:
            py(script, "--data", processed, "--outdir", outdir)

        cate_extra = ["--n-splits", "3", "--skip-feature-importance"] if cfg["fast"] else []
        for group_col, outdir in [
            ("student_id", "outputs/causal_ml"),
            ("experiment_id", "outputs/causal_ml_experiment_grouped"),
        ]:
            py(
                "05_causal_ml/00_run_all_causal_ml_models.py",
                "--data",
                processed,
                "--outdir",
                outdir,
                "--group-col",
                group_col,
                *fast,
                *cate_extra,
            )
        py(
            "06_cate_validation/01_cate_decile_validation.py",
            "--data",
            processed,
            "--predictions",
            "outputs/causal_ml/cate_predictions.csv",
            "--outdir",
            "outputs/cate_validation",
        )
        py(
            "06_cate_validation/02_gates_analysis.py",
            "--data",
            processed,
            "--predictions",
            "outputs/causal_ml/cate_predictions.csv",
            "--outdir",
            "outputs/cate_validation",
        )
        py(
            "06_cate_validation/03_placebo_tests.py",
            "--data",
            processed,
            "--outdir",
            "outputs/cate_validation",
        )
        py(
            "06_cate_validation/05_nuisance_sensitivity.py",
            "--data",
            processed,
            "--outdir",
            "outputs/cate_validation",
        )
        py(
            "07_policy_learning/01_policy_baselines.py",
            "--data",
            processed,
            "--outdir",
            "outputs/policy_learning",
            "--n-bootstrap",
            cfg["bootstrap"],
            "--n-random-reps",
            cfg["random_replicates"],
            *fast,
        )
        py(
            "06_cate_validation/04_permutation_tests.py",
            "--data",
            processed,
            "--analysis-data",
            "outputs/policy_learning/policy_three_way_analysis_dataset.csv",
            "--outdir",
            "outputs/cate_validation",
            "--n-permutations",
            cfg["fixed_permutation"],
            "--method",
            "dr_rf",
            "--max-train",
            cfg["permutation_max_train"],
            "--cate-col",
            "cate_strict_dr_rf",
            *fast,
        )
        py(
            "07_policy_learning/02_budget_constrained_policy.py",
            "--policy-values",
            "outputs/policy_learning/policy_baseline_values.csv",
            "--outdir",
            "outputs/policy_learning",
        )
        py(
            "07_policy_learning/03_cost_sensitive_policy.py",
            "--policy-values",
            "outputs/policy_learning/aipw_policy_value_with_bootstrap_ci.csv",
            "--analysis-data",
            "outputs/policy_learning/policy_three_way_analysis_dataset.csv",
            "--outdir",
            "outputs/policy_learning",
            "--cate-col",
            "cate_strict_dr_rf",
        )
        py(
            "07_policy_learning/04_fairness_constrained_policy.py",
            "--analysis-data",
            "outputs/policy_learning/policy_three_way_analysis_dataset.csv",
            "--outdir",
            "outputs/policy_learning",
            "--n-bootstrap",
            cfg["bootstrap"],
            *fast,
        )
        py(
            "07_policy_learning/05_policy_tree.py",
            "--analysis-data",
            "outputs/policy_learning/policy_three_way_analysis_dataset.csv",
            "--outdir",
            "outputs/policy_learning",
            *fast,
        )
        py(
            "07_policy_learning/06_policy_pairwise_differences.py",
            "--scores",
            "outputs/policy_learning/policy_evaluation_aipw_scores.csv",
            "--outdir",
            "outputs/policy_learning",
            "--n-bootstrap",
            cfg["bootstrap"],
        )
        py(
            "07_policy_learning/07_tutoring_family_sensitivity.py",
            "--data",
            processed,
            "--outdir",
            "outputs/policy_learning",
            *fast,
        )
        py(
            "08_generalization/01_leave_one_experiment_out.py",
            "--data",
            processed,
            "--outdir",
            "outputs/generalization",
            "--method",
            "dr_rf",
            "--n-bootstrap",
            cfg["bootstrap"],
            "--include-expanded-secondary",
            *fast,
        )
        for script in [
            "08_generalization/02_leave_one_family_out.py",
            "08_generalization/03_leave_one_research_question_out.py",
        ]:
            py(
                script,
                "--data",
                processed,
                "--outdir",
                "outputs/generalization",
                "--method",
                "dr_rf",
                *fast,
            )
        for script in [
            "09_equity/01_opportunity_zone_equity.py",
            "09_equity/02_low_prior_equity.py",
        ]:
            py(
                script,
                "--analysis-data",
                "outputs/policy_learning/policy_three_way_analysis_dataset.csv",
                "--policy-scores",
                "outputs/policy_learning/policy_evaluation_aipw_scores.csv",
                "--outdir",
                "outputs/equity",
                "--cate-col",
                "cate_strict_dr_rf",
            )
        py(
            "09_equity/03_equity_efficiency_frontier.py",
            "--analysis-data",
            "outputs/policy_learning/policy_three_way_analysis_dataset.csv",
            "--outdir",
            "outputs/equity",
            "--n-bootstrap",
            cfg["bootstrap"],
            "--cate-col",
            "cate_strict_dr_rf",
            *fast,
        )
        py(
            "10_surrogate_extension/01_build_surrogate_outcomes.py",
            "--data",
            processed,
            "--out",
            "outputs/surrogate_extension/surrogate_analysis_data.csv",
        )
        py(
            "10_surrogate_extension/02_surrogate_policy_learning.py",
            "--data",
            "outputs/surrogate_extension/surrogate_analysis_data.csv",
            "--outdir",
            "outputs/surrogate_extension",
        )
        py(
            "10_surrogate_extension/03_surrogate_final_transfer.py",
            "--data",
            "outputs/surrogate_extension/surrogate_analysis_data.csv",
            "--predictions",
            "outputs/surrogate_extension/surrogate_policy_predictions.csv",
            "--outdir",
            "outputs/surrogate_extension",
        )
        py(
            "13_reviewer_sensitivity/01_reviewer_sensitivity_bundle.py",
            "--analysis-data",
            "outputs/policy_learning/policy_three_way_analysis_dataset.csv",
            "--raw-data",
            processed,
            "--outdir",
            "outputs/reviewer_sensitivity",
            "--n-permutations",
            cfg["refit_permutation"],
            "--n-splits",
            cfg["repeated_splits"],
            *fast,
        )
        for script in [
            "14_eleven_modules/01_direction_evidence_audit.py",
            "14_eleven_modules/02_confirmed_only_sensitivity.py",
            "14_eleven_modules/03_direction_multiverse_tipping.py",
            "14_eleven_modules/04_experiment_meta_leave_one_out.py",
            "14_eleven_modules/05_randomization_permutation.py",
            "14_eleven_modules/06_ml_vs_transparent_rules.py",
            "14_eleven_modules/07_multi_budget_policy_curve.py",
            "14_eleven_modules/08_completion_cost_net_benefit.py",
            "14_eleven_modules/09_negative_control_falsification.py",
        ]:
            py(script)
        py("11_tables_figures/make_all_tables.py", "--outdir", "outputs/final_tables")
        py(
            "11_tables_figures/make_all_figures.py",
            "--outdir",
            "outputs/supplementary_figures",
        )
        py("11_tables_figures/make_behavioral_sciences_figures.py")
        py("11_tables_figures/export_appendix.py", "--outdir", "outputs/appendix_export")
        py("11_tables_figures/organize_submission_artifacts.py")
        py(
            "12_quality_checks/check_output_consistency.py",
            "--mode",
            args.mode,
            "--skip-completion-sentinel",
        )
        if args.mode == "full":
            py("12_quality_checks/verify_manuscript_numbers.py")
        run([sys.executable, "-m", "pytest", "-q"])

        report = {
            "mode": args.mode,
            "bootstrap_draws": cfg["bootstrap"],
            "permutation_draws": cfg["fixed_permutation"],
            "random_allocation_replicates": cfg["random_replicates"],
            "refit_each_permutation_draws": cfg["refit_permutation"],
            "repeated_split_draws": cfg["repeated_splits"],
            "policy_workflow": (
                "strict train/policy/evaluation split by student_id; "
                "CATE and nuisance trained on train split only"
            ),
            "formal_manuscript_output": args.mode == "full",
            "revision": "submission_ready_robustness_revision",
        }
        (outputs / "run_check_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        stamp = datetime.now(timezone.utc).isoformat()
        (outputs / "FULL_RUN_COMPLETED.txt").write_text(
            "\n".join(
                [
                    "FULL_RUN_EXIT_OK=1",
                    f"MODE={args.mode}",
                    f"BOOTSTRAP_DRAWS={cfg['bootstrap']}",
                    f"PERMUTATION_DRAWS={cfg['fixed_permutation']}",
                    f"RANDOM_ALLOCATION_REPLICATES={cfg['random_replicates']}",
                    f"REFIT_EACH_PERMUTATION_DRAWS={cfg['refit_permutation']}",
                    f"REPEATED_SPLIT_DRAWS={cfg['repeated_splits']}",
                    f"COMPLETED_UTC={stamp}",
                    "REVISION=SUBMISSION_READY_ROBUSTNESS_REVISION",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (outputs / "_FULL_RUN_COMPLETED.ok").touch()
        py("14_eleven_modules/10_reproducibility_audit.py")
        py("14_eleven_modules/11_integrated_reasonableness_report.py")
        py("11_tables_figures/make_all_tables.py", "--outdir", "outputs/final_tables")
        py("11_tables_figures/organize_submission_artifacts.py")
        py("12_quality_checks/check_output_consistency.py", "--mode", args.mode)
    except Exception:
        for sentinel in sentinels:
            sentinel.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
