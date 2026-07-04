#!/usr/bin/env python3
"""Unpack the OSF archive supplied with Prihar et al. (EDM 2022).

Input
-----
data/osfstorage-archive.zip

Output
------
data/osf_unpacked/...
data/raw_experiments/*.zip
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def unzip(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path("data/osfstorage-archive.zip"))
    parser.add_argument("--out", type=Path, default=Path("data/osf_unpacked"))
    parser.add_argument("--raw-out", type=Path, default=Path("data/raw_experiments"))
    args = parser.parse_args()

    if not args.archive.exists():
        raise FileNotFoundError(f"OSF archive not found: {args.archive}")

    unzip(args.archive, args.out)
    nested = args.out / "experiment_dataset_2021-09-23.zip"
    if not nested.exists():
        raise FileNotFoundError(f"Nested raw experiment zip not found after unpack: {nested}")
    unzip(nested, args.raw_out)

    print(f"Unpacked OSF files to: {args.out}")
    print(f"Unpacked raw experiment zips to: {args.raw_out}")


if __name__ == "__main__":
    main()
