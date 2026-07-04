# Direction-confirmed primary analysis QA report

## Scope

This package was rerun from the supplied OSF source archive using the direction-confirmed analysis hierarchy:

- Primary direction-confirmed sample: 3,004 observations, 2,087 students, 5 experiments, and 11 independently supported experiment-pair records.
- Expanded recorded-direction sample: 5,366 observations, 3,236 students, 9 experiments, and 19 experiment-pair records.
- Manual-confirmation-required exploratory subset: 2,362 observations, 1,703 students, 4 experiments, and 8 experiment-pair records.

The manuscript does not describe the direction-confirmed sample as preregistered. Treatment-direction confirmation defines the primary analysis, while the expanded and manual-confirmation-required records remain secondary or exploratory.

## Formal settings

The full output bundle used the formal settings reported in the manuscript and code package:

- policy bootstrap draws: 300
- fixed-policy permutation draws: 500
- random-allocation replicates: 1,000
- repeated student-grouped split diagnostic: 100 splits
- refit-each-permutation diagnostic: 200 draws

## Checks

The following commands passed on the regenerated bundle:

```text
python 12_quality_checks/check_output_consistency.py --mode full
python 12_quality_checks/verify_manuscript_numbers.py
python 12_quality_checks/check_docx_numbers.py
python -m pytest -q
```

`pytest` result: 14 passed.

The 11-module reproducibility audit reports module 10 as completed with no missing provenance, hash, quality-check, or run-check manifests.

## Current manuscript numbers

- Primary ATE pair-FE estimate: 0.205 SD, 95% CI 0.113 to 0.297, p = 1.38e-05.
- Expanded recorded-direction pair-FE estimate: 0.197 SD, 95% CI 0.130 to 0.265.
- Manual-confirmation-required exploratory subset: 0.187 SD, 95% CI 0.090 to 0.284.
- Completion process outcome in the primary sample: -0.053, 95% CI -0.099 to -0.007.
- Highest CATE pseudo-outcome correlation: 0.056.
- Primary 20% budget policy gains: ML-targeted 0.135; low-prior rule 0.133; expected random 0.065. ML does not clearly dominate the transparent low-prior rule.
- ML minus low-prior gain at the primary budget: 0.003.
- Repeated split diagnostic: ML gain mean 0.084, SD 0.043, positive-gain rate 0.980, ML > random rate 0.840, and ML > low-prior rate 0.530.
- Policy-tree fidelity: 0.812.

## Reproducibility boundary

ML outputs may vary slightly across Python, scikit-learn, and BLAS environments. The package links the manuscript and supplementary files to the current generated outputs and includes output and document checks for the main estimates. The interpretation remains limited to retrospective screening under capacity constraints, not validation of a deployed personalized intervention.

## Full-run completion sentinels

The archive includes `outputs/FULL_RUN_COMPLETED.txt` and `outputs/_FULL_RUN_COMPLETED.ok`. The workflow writes these files only after the formal steps, manuscript-number checks, pytest, and `outputs/run_check_report.json` complete successfully.
