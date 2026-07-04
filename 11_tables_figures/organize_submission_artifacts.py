#!/usr/bin/env python3
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_files(files: list[Path], destination: Path, role: str) -> list[dict[str, object]]:
    rows = []
    for source in files:
        target = destination / source.name
        shutil.copy2(source, target)
        rows.append(
            {
                "role": role,
                "artifact": target.name,
                "source": source.relative_to(ROOT).as_posix(),
                "path": target.relative_to(ROOT).as_posix(),
                "bytes": target.stat().st_size,
            }
        )
    return rows


def main() -> None:
    main_tables = OUTPUTS / "main_tables"
    supplementary_tables = OUTPUTS / "supplementary_tables"
    main_figures = OUTPUTS / "main_figures"
    supplementary_figures = OUTPUTS / "supplementary_figures"
    for path in [main_tables, supplementary_tables, main_figures]:
        reset_dir(path)

    final_tables = OUTPUTS / "final_tables"
    table_files = sorted(final_tables.glob("*.csv"))
    main_table_files = [
        path
        for path in table_files
        if path.name.startswith("Table")
        and not path.name.startswith("TableS")
        and not path.name.startswith("table_")
    ]
    supplementary_table_files = [
        path
        for path in table_files
        if path.name.startswith("TableS") or path.name.startswith("Appendix")
    ]

    figure_source = OUTPUTS / "behavioral_sciences_figures"
    main_figure_files = sorted(
        path
        for path in figure_source.glob("Figure*.*")
        if path.suffix.lower() in {".png", ".svg", ".pdf", ".tiff"}
    )

    rows = []
    rows += copy_files(main_table_files, main_tables, "main_table")
    rows += copy_files(
        supplementary_table_files, supplementary_tables, "supplementary_table"
    )
    rows += copy_files(main_figure_files, main_figures, "main_figure")
    if supplementary_figures.exists():
        for path in sorted(supplementary_figures.glob("Figure*.*")):
            rows.append(
                {
                    "role": "supplementary_figure",
                    "artifact": path.name,
                    "source": path.relative_to(ROOT).as_posix(),
                    "path": path.relative_to(ROOT).as_posix(),
                    "bytes": path.stat().st_size,
                }
            )
    pd.DataFrame(rows).to_csv(OUTPUTS / "submission_artifact_manifest.csv", index=False)
    print("Separated main tables, main figures, supplementary tables, and supplementary figures.")


if __name__ == "__main__":
    main()
