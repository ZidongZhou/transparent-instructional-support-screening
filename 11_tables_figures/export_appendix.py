#!/usr/bin/env python3
from __future__ import annotations
import argparse, shutil
from pathlib import Path
from policy_learning.common import ensure_dir

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--outdir',type=Path,default=Path('outputs/appendix_export')); args=ap.parse_args(); ensure_dir(args.outdir)
    for folder in ['outputs/diagnostics','outputs/hte_traditional','outputs/cate_validation','outputs/generalization','outputs/equity','outputs/surrogate_extension']:
        p=Path(folder)
        if p.exists():
            dest=args.outdir/p.name
            if dest.exists(): shutil.rmtree(dest)
            shutil.copytree(p,dest)
    print(f'wrote appendix export to {args.outdir}')
if __name__=='__main__': main()
