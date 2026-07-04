#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from policy_learning.common import ensure_dir, load_processed, treatment_taxonomy_frame

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--processed', type=Path, default=Path('data/osf_unpacked/processed_experiment_data.csv'))
    ap.add_argument('--out', type=Path, default=Path('outputs/taxonomy/treatment_taxonomy.csv'))
    args = ap.parse_args()
    pairs = None
    if args.processed.exists():
        df = load_processed(args.processed)
        pairs = sorted(df['independent_measure_pair'].dropna().unique())
    tax = treatment_taxonomy_frame(pairs=None)
    if pairs is not None:
        tax['observed_in_processed'] = tax['independent_measure_pair'].isin(pairs)
    ensure_dir(args.out.parent)
    tax.to_csv(args.out, index=False)
    print(f'wrote {args.out} rows={len(tax)}')

if __name__ == '__main__':
    main()
