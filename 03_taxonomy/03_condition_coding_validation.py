#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from policy_learning.common import ensure_dir, MAIN_TUTORING_PAIRS


def norm_cell(x):
    if pd.isna(x):
        return ''
    return str(x).strip().lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--processed', type=Path, default=Path('data/osf_unpacked/processed_experiment_data.csv'))
    ap.add_argument('--conditions', type=Path, default=Path('data/osf_unpacked/experiment_conditions.csv'))
    ap.add_argument('--out', type=Path, default=Path('outputs/taxonomy/condition_coding_validation.csv'))
    args = ap.parse_args(); ensure_dir(args.out.parent)
    proc = pd.read_csv(args.processed)
    cond = pd.read_csv(args.conditions) if args.conditions.exists() else pd.DataFrame()
    rows = []
    detail_rows = []
    main_pairs = {p: v for p, v in MAIN_TUTORING_PAIRS.items() if v.get('main')}
    for pair, meta in main_pairs.items():
        pair_df = proc[proc['independent_measure_pair'].astype(str).eq(pair)].copy()
        if pair_df.empty:
            rows.append({'independent_measure_pair': pair, 'coding_record_complete': False, 'direction_independently_supported': False, 'requires_manual_protocol_confirmation': True, 'reason': 'pair absent from processed data'})
            continue
        condition_values = sorted(pd.to_numeric(pair_df['condition'], errors='coerce').dropna().astype(int).unique().tolist())
        condition0_label, condition1_label = pair.split(' vs. ', 1)
        exp_rows = []
        for exp in sorted(pair_df['experiment_id'].astype(str).unique()):
            csub = cond[cond.get('experiment_id', pd.Series(dtype=str)).astype(str).eq(exp)] if not cond.empty else pd.DataFrame()
            control_cell = ''
            treatment_cell = ''
            if not csub.empty and condition0_label in csub.columns:
                control_cell = norm_cell(csub.iloc[0][condition0_label])
            if not csub.empty and condition1_label in csub.columns:
                treatment_cell = norm_cell(csub.iloc[0][condition1_label])
            sub_pair_exp = pair_df[pair_df['experiment_id'].astype(str).eq(exp)]
            coding_record_complete = (condition0_label == 'Answer Only') and (condition1_label == meta['family']) and (sorted(pd.to_numeric(sub_pair_exp['condition'], errors='coerce').dropna().astype(int).unique().tolist()) == [0, 1])
            row_detail = {
                'independent_measure_pair': pair,
                'experiment_id': exp,
                'expected_treatment_family': meta['family'],
                'condition_0_raw_label': condition0_label,
                'condition_1_raw_label': condition1_label,
                'condition_0_source_cell': control_cell,
                'condition_1_source_cell': treatment_cell,
                'direction_independently_supported': ('control' in control_cell) and ('treatment' in treatment_cell),
                'n_rows': len(sub_pair_exp),
                'n_condition0': int((sub_pair_exp['condition'] == 0).sum()),
                'n_condition1': int((sub_pair_exp['condition'] == 1).sum()),
                'coding_record_complete': bool(coding_record_complete),
                'requires_manual_protocol_confirmation': not bool(('control' in control_cell) and ('treatment' in treatment_cell)),
                'coding_basis': 'processed pair direction plus condition table if available; not a blind validation when direction_independently_supported is False',
            }
            exp_rows.append({
                'experiment_id': exp,
                'control_cell': control_cell,
                'treatment_cell': treatment_cell,
                'direction_independently_supported': row_detail['direction_independently_supported'],
                'n_rows': row_detail['n_rows'],
                'n_condition0': row_detail['n_condition0'],
                'n_condition1': row_detail['n_condition1'],
            })
            detail_rows.append(row_detail)
        edf = pd.DataFrame(exp_rows)
        direction_support_all = bool(edf['direction_independently_supported'].all()) if len(edf) else False
        coding_record_complete = (condition0_label == 'Answer Only') and (condition1_label == meta['family']) and (condition_values == [0, 1])
        requires_manual_protocol_confirmation = not direction_support_all
        rows.append({
            'independent_measure_pair': pair,
            'expected_treatment_family': meta['family'],
            'condition_0_label': condition0_label,
            'condition_1_label': condition1_label,
            'treatment_indicator_rule': 'treatment = 1 iff processed condition == 1',
            'expected_treatment_condition': condition1_label,
            'condition_values_observed': ','.join(map(str, condition_values)),
            'n_rows': len(pair_df),
            'n_experiments': pair_df['experiment_id'].nunique(),
            'condition_0_rows': int((pair_df['condition'] == 0).sum()),
            'condition_1_rows': int((pair_df['condition'] == 1).sum()),
            'direction_independently_supported_all_experiments': direction_support_all,
            'coding_record_complete': bool(coding_record_complete),
            'requires_manual_protocol_confirmation': bool(requires_manual_protocol_confirmation),
            'reason': 'transparent coding record complete; manual protocol confirmation recommended where direction_independently_supported_all_experiments is False' if coding_record_complete else 'manual review required',
        })
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    detail_path = args.out.parent / 'condition_coding_validation_by_experiment_pair.csv'
    if detail_rows:
        pd.DataFrame(detail_rows).to_csv(detail_path, index=False)
    if not out['coding_record_complete'].all():
        raise SystemExit('Condition coding record incomplete for at least one main pair. See ' + str(args.out))
    print(f'wrote condition coding audit table to {args.out} and detailed experiment-pair table to {detail_path}')

if __name__ == '__main__':
    main()
