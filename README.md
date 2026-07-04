# Supplementary Code S1: Direction-confirmed transparent support-needs screening

This archive contains the reproducible analysis code, generated tables, manuscript figures, quality-check reports, and supplementary outputs for:

**Transparent Screening of Instructional Support Needs in Online Learning: Evidence from ASSISTments/E-TRIALS Experiments**

The analysis reuses the public ASSISTments/E-TRIALS dataset released with Prihar et al. (2022). The analysis hierarchy reduces dependence on treatment-direction assumptions:

- **Primary direction-confirmed analysis:** 3,004 observations, 2,087 students, 5 experiments, and 11 experiment-pair records for which public condition metadata independently supports the answer-only-versus-richer-support direction.
- **Expanded recorded-direction reconstruction:** 5,366 observations, 3,236 students, 9 experiments, and 19 experiment-pair records. This is retained as secondary consistency evidence.
- **Manual-confirmation-required exploratory subset:** 2,362 observations, 1,703 students, 4 experiments, and 8 experiment-pair records. This subset remains reported but does not define the primary causal estimand.

The study evaluates transparent screening of instructional support needs, defined as likely benefit from additional instructional support in online assignments. It compares interpretable behavioral rules with machine-learning rankings under capacity constraints and reports learning, completion, and robustness outcomes.

## Manuscript files

The submission-ready manuscript and supplementary materials are distributed outside this code archive as:

```text
Manuscript.docx
Supplement.docx
Supplementary_Code_S1.zip
```

Obsolete manuscript filenames are not referenced by this archive.

## Main output mapping

Submission artifacts are separated by role:

```text
outputs/main_figures/
outputs/main_tables/
outputs/supplementary_figures/
outputs/supplementary_tables/
```

Main and supplementary tables are copied into:

```text
outputs/final_tables/
```

The most important files for numerical checking are:

```text
outputs/final_tables/Table1_sample_description.csv
outputs/final_tables/Table4_ATE_robustness.csv
outputs/final_tables/Table5_OLS_interaction_heterogeneity.csv
outputs/final_tables/Table8_budget_policy_value.csv
outputs/final_tables/Table8c_policy_pairwise_differences.csv
outputs/final_tables/TableS3_supported_only_sensitivity.csv
outputs/final_tables/TableS7_treatment_direction_stress_test.csv
outputs/final_tables/TableS8_AIPW_GATES_validation.csv
outputs/final_tables/TableS10_repeated_split_stability.csv
outputs/final_tables/TableS12_transparent_rule_competitiveness.csv
outputs/taxonomy/condition_coding_validation_by_experiment_pair.csv
```

## Repository structure

```text
workflows/                      Cross-platform full and smoke-test entry points
01_replication_prihar2022/      OSF unpacking, processed-data reconstruction, and replication diagnostics
02_diagnostics/                 Sample description, balance checks, ATE robustness, completion sensitivity, and meta-analysis
03_taxonomy/                    Treatment taxonomy and condition-coding audit
04_hte_traditional/             OLS moderator analyses and subgroup effects
05_causal_ml/                   Cross-fitted CATE ranking models used for exploratory diagnostics
06_cate_validation/             Decile validation, GATES, placebo checks, and screening-rule permutation diagnostics
07_policy_learning/             Capacity-limited screening, cost-sensitivity, priority-group, and rule-tree analyses
08_generalization/              Leave-one-experiment-, family-, and research-question-out validation
09_equity/                      Opportunity-zone and low-prior-performance priority-group audits
10_surrogate_extension/         Exploratory proximal-outcome transfer analyses
11_tables_figures/              Main-text and supplementary figure/table generation
12_quality_checks/              Output consistency and manuscript-number verification checks
13_reviewer_sensitivity/        Reviewer-facing sensitivity diagnostics
14_eleven_modules/              Integrated robustness and sensitivity outputs
outputs/final_tables/           CSV tables used for manuscript and supplementary materials
outputs/behavioral_sciences_figures/  Main-text PNG figures
outputs/supplementary_figures/  Supplementary PNG figures
src/assistments_policy/         Domain modules: IO, taxonomy, samples, stats, ML, policy, plotting
src/policy_learning/            Deprecated compatibility facade for historical scripts
tests/                          Smoke and compilation checks
archive/deprecated/             Historical scripts excluded from the active workflow
```

## Data requirement

This archive does not redistribute the original OSF source archive. To reproduce the analysis from source, download the public OSF archive for Prihar et al. from OSF and place it at:

```bash
data/osfstorage-archive.zip
```

Then run:

```bash
DATA_ARCHIVE=data/osfstorage-archive.zip bash run_clean_full.sh
```

or provide its absolute path:

```bash
DATA_ARCHIVE=/absolute/path/to/osfstorage-archive.zip bash run_clean_full.sh
```

## Reproduction commands

Cross-platform full formal source rerun (recommended):

```bash
python workflows/run_pipeline.py full --data-archive data/osfstorage-archive.zip
```

Unix shell compatibility entry point:

```bash
DATA_ARCHIVE=/absolute/path/to/osfstorage-archive.zip bash run_clean_full.sh
```

Reduced-computation software check:

```bash
python workflows/run_pipeline.py fast --data-archive data/osfstorage-archive.zip
```

Packaged-output checks:

```bash
python 12_quality_checks/check_output_consistency.py --mode full
python 12_quality_checks/verify_manuscript_numbers.py
python 12_quality_checks/check_docx_numbers.py
python -m pytest -q
```

A successful formal one-command rerun writes two completion sentinels after all formal steps, quality checks, pytest, and `outputs/run_check_report.json` have completed:

```text
outputs/FULL_RUN_COMPLETED.txt
outputs/_FULL_RUN_COMPLETED.ok
```

In `--mode full`, `check_output_consistency.py` requires these sentinel files unless it is explicitly called by `run_all.sh` in its internal pre-sentinel pass.

`verify_manuscript_numbers.py` checks the direction-confirmed hierarchy rather than treating the 5,366-row full recorded-direction sample as primary.

## Analysis hierarchy

The manuscript does **not** state that the direction-confirmed sample was preregistered. The analysis hierarchy reflects the importance of treatment-direction confirmation. The primary estimand is based on the public-metadata-supported subset. The expanded recorded-direction sample and manual-confirmation-required subset remain visible in the outputs and supplementary material.

## Key caveats

1. The primary sample is direction-confirmed but smaller than the expanded reconstruction; this improves identification credibility while reducing sample size, experiment coverage, and power for policy/CATE diagnostics.
2. The ordinal cost index is a theory-driven implementation proxy, not an observed monetary, teacher-time, student-time, or burden cost.
3. CATE and ML rule-comparison results are exploratory capacity-limited screening diagnostics; they are not evidence that a black-box individualized allocation system is ready for deployment.
4. The transparent low-prior-performance rule is competitive with ML targeting in the primary direction-confirmed policy analysis.
5. The eight manual-confirmation-required records are not deleted. They remain reported as expanded/exploratory consistency evidence.

## Current validation status

In the formal direction-confirmed rerun, the following checks passed after generating the full output bundle:

```text
python 12_quality_checks/check_output_consistency.py --mode full
python 12_quality_checks/verify_manuscript_numbers.py
python 12_quality_checks/check_docx_numbers.py
python -m pytest -q
```

The submission-ready formal settings are 300 policy/bootstrap draws, 500 fixed-policy permutations, 200 refit-each-permutation draws, 100 repeated student-grouped splits, and 1000 random-allocation replicates. The formal workflow also generates a secondary expanded recorded-direction LOEO analysis that is explicitly labeled coding-assumption-dependent. Completion markers are generated only after the full analysis, output-contract checks, manuscript-number checks, and pytest all pass.

## Code availability

The analysis code and reproducibility archive are available at:

- GitHub: https://github.com/ZidongZhou/transparent-instructional-support-screening
- Zenodo specific-version DOI: https://doi.org/10.5281/zenodo.21186391

The submitted Supplementary Code S1 archive contains the same reproducibility materials used for manuscript verification. The original public ASSISTments/E-TRIALS source data are not redistributed in this archive; see the data-requirement section above for the public OSF source location and rerun instructions.

## Citation

Please cite the manuscript, dataset, and code repository when using this analysis:

- Prihar, E., Syed, M., Ostrow, K., Shaw, S., Sales, A., & Heffernan, N. (2022). Exploring common trends in online educational experiments. In A. Mitrovic & N. Bosch (Eds.), *Proceedings of the 15th International Conference on Educational Data Mining* (pp. 27-38). International Educational Data Mining Society.
- Prihar, E., Syed, M., Ostrow, K., Shaw, S., Sales, A., & Heffernan, N. (2022). Exploring common trends in online educational experiments [Data set]. Open Science Framework.
- Zhou, Z., Meng, Y., Gao, K., & Liu, C. (2026). *Transparent Screening of Instructional Support Needs in Online Learning: Evidence from ASSISTments/E-TRIALS Experiments* [Supplementary code archive]. Zenodo. https://doi.org/10.5281/zenodo.21186391
