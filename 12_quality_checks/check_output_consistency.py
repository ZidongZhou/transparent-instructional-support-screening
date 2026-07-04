#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd


def portable_path(raw: str | Path) -> Path:
    """Interpret manifest paths consistently on Windows, Linux, and macOS."""
    return Path(str(raw).replace('\\', '/'))


def fail(msg: str, errors: list[str]):
    errors.append(msg)


def read_csv(path: str | Path):
    p = Path(path)
    if not p.exists():
        return None
    return pd.read_csv(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='fast', choices=['fast','full'])
    ap.add_argument('--min-bootstrap-full', type=int, default=300)
    ap.add_argument('--min-permutation-full', type=int, default=500)
    ap.add_argument('--min-random-reps-full', type=int, default=1000)
    ap.add_argument('--min-refit-permutation-full', type=int, default=200)
    ap.add_argument('--min-repeated-splits-full', type=int, default=100)
    ap.add_argument('--out', type=Path, default=Path('outputs/quality_check_report.json'))
    ap.add_argument('--skip-completion-sentinel', action='store_true', help='Internal pre-sentinel pass used by run_all.sh before writing completion markers.')
    args = ap.parse_args()
    errors: list[str] = []
    warnings: list[str] = []
    # 1. Behavioral Sciences figure manifest should exist and all listed figure files should be present.
    fig = read_csv('outputs/behavioral_sciences_figures/behavioral_sciences_figure_manifest.csv')
    if fig is None:
        fail('Missing Behavioral Sciences figure manifest.', errors)
    else:
        needed = {'figure', 'path', 'dpi'}
        missing_cols = sorted(needed - set(fig.columns))
        if missing_cols:
            fail('Behavioral Sciences figure manifest missing columns: ' + ', '.join(missing_cols), errors)
        else:
            for _, r in fig.iterrows():
                fpath = portable_path(r['path'])
                if not fpath.exists():
                    fail(f'Missing Behavioral Sciences figure file: {fpath}', errors)
                dpi = pd.to_numeric(pd.Series([r.get('dpi', 0)]), errors='coerce').fillna(0).iloc[0]
                if dpi < 600:
                    fail(f'Behavioral Sciences figure below MDPI-preferred 600 dpi: {r.get("figure", fpath.name)} dpi={dpi}', errors)
    # 2. Table manifest no missing.
    tm = read_csv('outputs/final_tables/table_manifest.csv')
    if tm is None:
        fail('Missing final table manifest.', errors)
    else:
        status = tm['status'].astype(str)
        bad = tm[status.eq('missing') | status.str.startswith('failed')]
        if args.skip_completion_sentinel:
            # The internal pre-sentinel pass runs before module 10 writes the
            # reproducibility audit and before module 11 integrates it into
            # Supplementary Table S13.  The final pass below (without this
            # flag) still requires S13, so a clean full run cannot finish with
            # this table missing.
            bad = bad[bad['table'].astype(str) != 'TableS13_integrated_robustness_summary.csv']
        if len(bad):
            fail('Final tables missing or failed: ' + ', '.join((bad['table'].astype(str) + ' [' + bad['status'].astype(str) + ']').tolist()), errors)
    # 3. Table8 and Table8b consistency.
    t8 = read_csv('outputs/policy_learning/policy_value_under_budgets.csv')
    t8b = read_csv('outputs/policy_learning/aipw_policy_value_with_bootstrap_ci.csv')
    if t8 is None or t8b is None:
        fail('Missing Table8 / Table8b source policy-value files.', errors)
    else:
        keys = ['budget','policy']
        m = t8.merge(t8b, on=keys, suffixes=('_t8','_t8b'))
        if len(m):
            for col in ['policy_value','incremental_gain_vs_none']:
                diff = np.nanmax(np.abs(pd.to_numeric(m[f'{col}_t8'], errors='coerce') - pd.to_numeric(m[f'{col}_t8b'], errors='coerce')))
                if np.isfinite(diff) and diff > 1e-10:
                    fail(f'Table8/Table8b mismatch in {col}; max_abs_diff={diff}', errors)
        else:
            fail('No overlapping policies between Table8 and Table8b.', errors)
        needed_inc = {'incremental_ci_low', 'incremental_ci_high', 'n_incremental_boot'}
        missing_inc = sorted(needed_inc - set(t8b.columns))
        if missing_inc:
            fail('AIPW policy table missing incremental-gain CI columns: ' + ', '.join(missing_inc), errors)
    # 4. LOEO schema.
    loeo = read_csv('outputs/generalization/leave_one_experiment_out_results.csv')
    if loeo is None:
        fail('Missing leave-one-experiment-out results.', errors)
    else:
        needed = {'ci_low','ci_high','n_treated_observed','n_control_observed','positive_incremental_gain'}
        missing = sorted(needed - set(loeo.columns))
        if missing:
            fail('LOEO results missing columns: ' + ', '.join(missing), errors)
    # 5. Condition coding audit.
    cc = read_csv('outputs/taxonomy/condition_coding_validation.csv')
    if cc is None:
        fail('Missing condition coding audit table.', errors)
    else:
        required = {'coding_record_complete', 'direction_independently_supported_all_experiments', 'requires_manual_protocol_confirmation'}
        missing = sorted(required - set(cc.columns))
        if missing:
            fail('Condition coding audit missing columns: ' + ', '.join(missing), errors)
        elif not cc['coding_record_complete'].astype(bool).all():
            fail('At least one main treatment condition coding record is incomplete.', errors)
        if 'verified' in cc.columns or 'source_condition_table_supports_direction_all_experiments' in cc.columns:
            fail('Condition coding audit still uses legacy verified/source_condition_table column names.', errors)
    ccd = read_csv('outputs/taxonomy/condition_coding_validation_by_experiment_pair.csv')
    if ccd is not None:
        if 'verified' in ccd.columns or 'source_condition_table_supports_direction' in ccd.columns:
            fail('Experiment-pair condition audit still uses legacy verified/source_condition_table column names.', errors)
    # 6. Minimum draw counts in full mode.
    if args.mode == 'full':
        rep = read_csv('outputs/cate_validation/permutation_test_summary.csv')
        if rep is None:
            fail('Missing permutation test summary.', errors)
        else:
            nperm = int(pd.to_numeric(rep.get('n_permutations', pd.Series([0])), errors='coerce').fillna(0).iloc[0])
            if nperm < args.min_permutation_full:
                fail(f'Permutation draws too low for formal full run: {nperm}', errors)
        pair = read_csv('outputs/policy_learning/policy_pairwise_differences.csv')
        if pair is None:
            fail('Missing policy pairwise differences table.', errors)
        else:
            nb = pd.to_numeric(pair.get('n_boot', pd.Series([0])), errors='coerce').min()
            if not np.isfinite(nb) or nb < args.min_bootstrap_full:
                fail(f'Policy pairwise bootstrap draws too low for formal full run: {nb}', errors)
        aipw = read_csv('outputs/policy_learning/aipw_policy_value_with_bootstrap_ci.csv')
        if aipw is None:
            fail('Missing AIPW policy table.', errors)
        else:
            nb = pd.to_numeric(aipw.get('n_boot', pd.Series([0])), errors='coerce').min()
            if not np.isfinite(nb) or nb < args.min_bootstrap_full:
                fail(f'AIPW bootstrap draws too low for formal full run: {nb}', errors)
        rand = read_csv('outputs/policy_learning/random_allocation_replicate_summary.csv')
        if rand is None:
            fail('Missing random allocation replicate summary.', errors)
        else:
            nr = pd.to_numeric(rand.get('n_random_reps', pd.Series([0])), errors='coerce').min()
            if not np.isfinite(nr) or nr < args.min_random_reps_full:
                fail(f'Random allocation replicates too low for formal full run: {nr}', errors)
        refit = read_csv('outputs/reviewer_sensitivity/S9_refit_each_permutation_diagnostic.csv')
        if refit is None:
            fail('Missing refit-each-permutation diagnostic.', errors)
        else:
            nr = int(refit['replicate'].astype(str).ne('observed').sum())
            if nr < args.min_refit_permutation_full:
                fail(f'Refit-each-permutation draws too low for formal full run: {nr}', errors)
        splits = read_csv('outputs/reviewer_sensitivity/S10_repeated_split_stability.csv')
        if splits is None:
            fail('Missing repeated-split stability diagnostic.', errors)
        else:
            nr = int(pd.to_numeric(splits.get('ml_gain'), errors='coerce').notna().sum())
            if nr < args.min_repeated_splits_full:
                fail(f'Repeated student-grouped splits too low for formal full run: {nr}', errors)
        expanded_loeo = read_csv('outputs/generalization/leave_one_experiment_out_results_expanded_secondary.csv')
        if expanded_loeo is None:
            fail('Missing secondary expanded-sample LOEO results.', errors)
    else:
        warnings.append('Fast/validation mode: outputs are not formal manuscript estimates.')
    # Full-run completion sentinel. In full mode, a clean source run must
    # finish naturally before these files exist. run_all.sh writes them only
    # after formal steps, manuscript-number checks, pytest, and
    # outputs/run_check_report.json creation.
    if args.mode == 'full' and not args.skip_completion_sentinel:
        ok_path = Path('outputs/_FULL_RUN_COMPLETED.ok')
        txt_path = Path('outputs/FULL_RUN_COMPLETED.txt')
        if not ok_path.exists():
            fail('Missing full-run completion sentinel: outputs/_FULL_RUN_COMPLETED.ok', errors)
        if not txt_path.exists():
            fail('Missing full-run completion report: outputs/FULL_RUN_COMPLETED.txt', errors)
        else:
            txt = txt_path.read_text(encoding='utf-8', errors='replace')
            if 'FULL_RUN_EXIT_OK=1' not in txt:
                fail('Full-run completion report does not contain FULL_RUN_EXIT_OK=1.', errors)
            for required in ['MODE=full', 'BOOTSTRAP_DRAWS=300', 'PERMUTATION_DRAWS=500', 'RANDOM_ALLOCATION_REPLICATES=1000', 'REFIT_EACH_PERMUTATION_DRAWS=200', 'REPEATED_SPLIT_DRAWS=100', 'REVISION=SUBMISSION_READY_ROBUSTNESS_REVISION']:
                if required not in txt:
                    fail(f'Full-run completion report missing expected field/value: {required}', errors)

    # Provenance manifest: source file status and modification times for final outputs.
    prov_rows = []
    for manifest_path, kind_col in [(Path('outputs/final_tables/table_manifest.csv'), 'table'), (Path('outputs/behavioral_sciences_figures/behavioral_sciences_figure_manifest.csv'), 'figure')]:
        if manifest_path.exists():
            mf = pd.read_csv(manifest_path)
            for _, r in mf.iterrows():
                src = str(r.get('source', ''))
                sp = portable_path(src)
                prov_rows.append({
                    'artifact_type': kind_col,
                    'artifact': r.get(kind_col, ''),
                    'source': src,
                    'status': r.get('status', ''),
                    'source_exists': sp.exists(),
                    'source_mtime': sp.stat().st_mtime if sp.exists() else np.nan,
                    'manifest': str(manifest_path),
                    'run_mode': args.mode,
                })
    if prov_rows:
        pd.DataFrame(prov_rows).to_csv('outputs/provenance_manifest.csv', index=False)

    # Hash manifest for key reproducibility artifacts. This is intentionally
    # generated by the consistency checker so a clean source rerun recreates the
    # file before the 11-module reproducibility audit is run.
    import hashlib
    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b''):
                h.update(chunk)
        return h.hexdigest()
    hash_targets = []
    for base in [Path('outputs/final_tables'), Path('outputs/behavioral_sciences_figures'), Path('outputs/supplementary_figures'), Path('outputs/reviewer_sensitivity')]:
        if base.exists():
            hash_targets.extend(sorted(x for x in base.rglob('*') if x.is_file()))
    for extra in [Path('README.md'), Path('run_all.sh'), Path('run_clean_full.sh'), Path('requirements.txt'), Path('pyproject.toml'), Path('outputs/quality_check_report.json'), Path('outputs/provenance_manifest.csv'), Path('outputs/run_check_report.json'), Path('outputs/FULL_RUN_COMPLETED.txt'), Path('outputs/_FULL_RUN_COMPLETED.ok')]:
        if extra.exists():
            hash_targets.append(extra)
    seen = []
    seen_set = set()
    for target in hash_targets:
        if target not in seen_set:
            seen.append(target)
            seen_set.add(target)
    if seen:
        rows = []
        for target in seen:
            st = target.stat()
            rows.append({'path': target.as_posix(), 'bytes': int(st.st_size), 'mtime': float(st.st_mtime), 'sha256': _sha256(target)})
        pd.DataFrame(rows).to_csv('outputs/hash_manifest.csv', index=False)

    report = {'mode': args.mode, 'passed': len(errors) == 0, 'errors': errors, 'warnings': warnings, 'provenance_manifest': 'outputs/provenance_manifest.csv', 'hash_manifest': 'outputs/hash_manifest.csv'}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    if errors:
        raise SystemExit('Output consistency check failed:\n- ' + '\n- '.join(errors))
    print(f'output consistency check passed; wrote {args.out}')

if __name__ == '__main__':
    main()
