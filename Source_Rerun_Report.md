# Final source rerun and 11-module audit report

This package was rebuilt from the user-provided OSF archive using the direction-confirmed analysis codebase.

## Execution summary

- `run_all.sh full` was launched from source data after unpacking `data/osfstorage-archive.zip`.
- The source run regenerated the processed reconstruction, taxonomy, diagnostics, CATE, policy, generalization, equity, surrogate, reviewer-sensitivity, final table, figure, appendix, and quality-check outputs.
- During development, a stale manuscript-number verification constant was identified and corrected. The final formal run and current package contain the corrected verifier. The following checks pass on the current package:
  - `python 12_quality_checks/check_output_consistency.py --mode full`
  - `python 12_quality_checks/verify_manuscript_numbers.py`
  - `python 12_quality_checks/check_docx_numbers.py`
  - `pytest -q` with 12 tests passing
- The 11 robustness and sensitivity modules in `14_eleven_modules/` were run and their outputs were written to `outputs/eleven_modules/`.

## Important caveat

The full pipeline ran from source data. The current manuscript, supplementary materials, tables, figures, and verification scripts are aligned to the resulting outputs. The final validation records and full-run completion sentinels are included.

## Key output locations

- `outputs/eleven_modules/module11_integrated_reasonableness_report.csv`
- `outputs/eleven_modules/module11_integrated_reasonableness_report.md`
- `outputs/eleven_modules/module01_...` through `module10_...`
- `final_validation_after_source_rerun_and_11modules.log`
- `outputs/hash_manifest.csv`
- `outputs/run_check_report.json`


## Full-run completion sentinel

The final archive includes `outputs/FULL_RUN_COMPLETED.txt` and `outputs/_FULL_RUN_COMPLETED.ok`. These files are written at the end of `run_all.sh` only after formal steps, manuscript-number checks, pytest, and `outputs/run_check_report.json` have completed. In full mode, `12_quality_checks/check_output_consistency.py` now checks for these sentinel files.
