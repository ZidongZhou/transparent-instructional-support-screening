#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from policy_learning.common import ensure_dir, load_processed, MAIN_TUTORING_PAIRS, SECONDARY_PAIRS, save_json

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--processed', type=Path, default=Path('data/osf_unpacked/processed_experiment_data.csv'))
    ap.add_argument('--taxonomy', type=Path, default=Path('outputs/taxonomy/treatment_taxonomy.csv'))
    ap.add_argument('--out', type=Path, default=Path('outputs/taxonomy/taxonomy_validation.json'))
    args=ap.parse_args()
    df=load_processed(args.processed)
    tax=pd.read_csv(args.taxonomy)
    observed=set(df['independent_measure_pair'].dropna().unique())
    coded=set(tax['independent_measure_pair'])
    required=set(MAIN_TUTORING_PAIRS) | set(SECONDARY_PAIRS)
    report={
        'processed_rows': int(len(df)),
        'processed_pairs': int(len(observed)),
        'taxonomy_rows': int(len(tax)),
        'required_pairs_missing_from_taxonomy': sorted(required-coded),
        'taxonomy_pairs_not_in_processed': sorted(coded-observed),
        'main_pairs_observed': sorted({p for p, v in MAIN_TUTORING_PAIRS.items() if v.get('main')}.intersection(observed)),
        'main_pairs_missing_in_processed': sorted({p for p, v in MAIN_TUTORING_PAIRS.items() if v.get('main')} - observed),
        'appendix_pairs_observed': sorted({p for p, v in MAIN_TUTORING_PAIRS.items() if not v.get('main')}.intersection(observed)),
    }
    save_json(report,args.out)
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
