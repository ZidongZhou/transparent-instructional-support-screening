#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from policy_learning.common import ensure_dir, load_processed, main_analysis_sample


def _row(sample: str, df: pd.DataFrame, role: str) -> dict:
    return {
        'sample': sample,
        'rows': int(len(df)),
        'unique_students': int(df['student_id'].nunique()) if 'student_id' in df.columns else 0,
        'experiments': int(df['experiment_id'].nunique()) if 'experiment_id' in df.columns else 0,
        'research_question_pairs': int(df['independent_measure_pair'].nunique()) if 'independent_measure_pair' in df.columns else 0,
        'experiment_pair_records': int(df[['experiment_id','independent_measure_pair']].drop_duplicates().shape[0]) if {'experiment_id','independent_measure_pair'}.issubset(df.columns) else 0,
        'analytic_role': role,
    }


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=Path('data/osf_unpacked/processed_experiment_data.csv'))
    ap.add_argument('--outdir',type=Path,default=Path('outputs/policy_paper_tables'))
    ap.add_argument('--audit',type=Path,default=Path('outputs/taxonomy/condition_coding_validation_by_experiment_pair.csv'))
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=load_processed(args.data)
    expanded=main_analysis_sample(df, primary_sample='expanded_recorded_direction', audit_path=args.audit)
    primary=main_analysis_sample(df, primary_sample='direction_confirmed', audit_path=args.audit)
    manual=main_analysis_sample(df, primary_sample='manual_confirmation_required', audit_path=args.audit)
    rows=[
        _row('full_processed', df, 'Context and reconstruction audit'),
        _row('expanded_recorded_direction_support_sample', expanded, 'Secondary expanded recorded-direction reconstruction'),
        _row('primary_direction_confirmed_support_sample', primary, 'Primary causal analysis sample'),
        _row('manual_confirmation_required_exploratory_subset', manual, 'Exploratory consistency check; not primary identification evidence'),
    ]
    pd.DataFrame(rows).to_csv(args.outdir/'table1_sample_description.csv',index=False)
    print(f'wrote sample description to {args.outdir}')
if __name__=='__main__': main()
