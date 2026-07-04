#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from policy_learning.common import ensure_dir, load_processed, main_analysis_sample

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,default=Path('data/osf_unpacked/processed_experiment_data.csv')); ap.add_argument('--out',type=Path,default=Path('outputs/surrogate_extension/surrogate_analysis_data.csv'))
    args=ap.parse_args(); ensure_dir(args.out.parent)
    df=main_analysis_sample(load_processed(args.data)).reset_index(drop=True); df['row_id']=range(len(df))
    # Public processed file does not include within-assignment next-problem logs. Use assignment completion as a proximal platform signal.
    df['proximal_assignment_completion']=pd.to_numeric(df.get('assignment_completed',0),errors='coerce')
    df.to_csv(args.out,index=False)
    print(f'wrote surrogate analysis data to {args.out}')
if __name__=='__main__': main()
