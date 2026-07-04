from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
DELIVERY = WORKSPACE / "Submission_Package_Final"


def include_in_code_zip(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    parts = rel.parts
    if any(part in {".pytest_cache", "__pycache__", ".git"} for part in parts):
        return False
    if parts[0] == "data":
        return False
    if parts[0] == "tmp":
        return False
    if parts[:2] == ("outputs", "main_figures"):
        return False
    if parts[0] == "manuscript" and path.suffix.lower() in {
        ".docx", ".pdf", ".png",
    }:
        return False
    if path.suffix.lower() in {".pyc", ".log"}:
        return False
    if path.name.startswith("FULL_REPRODUCTION_AUDIT_"):
        return False
    if path.name == "SUBMISSION_READINESS_REPORT.md":
        return False
    if path.name == "manuscript_paragraphs_audit.txt":
        return False
    return True


def submission_artifact_name(source_name: str, role: str) -> str | None:
    """Return concise journal-facing names without changing reproducible sources."""
    path = Path(source_name)
    stem, suffix = path.stem, path.suffix
    patterns = {
        "main_figures": r"^(Figure\d+)_",
        "main_tables": r"^(Table\d+[a-z]?)_",
        "supplementary_figures": r"^(FigureS\d+)_",
        "supplementary_tables": r"^(TableS\d+[a-z]?)_",
    }
    match = re.match(patterns[role], stem, flags=re.IGNORECASE)
    if match:
        return f"{match.group(1)}{suffix}"
    if role == "supplementary_figures" and source_name == "figure_manifest.csv":
        return "Figure_Manifest.csv"
    # Appendix_* files duplicate numbered supplementary tables in the delivery
    # bundle. Keep them in the reproducibility archive, not in the upload folder.
    if role == "supplementary_tables" and stem.startswith("Appendix_"):
        return None
    return source_name


def build_code_zip(code_zip: Path) -> None:
    prefix = "Code_S1"
    archive_name_overrides = {
        "FINAL_SOURCE_RERUN_AND_11MODULES_REPORT.md": "Source_Rerun_Report.md",
        "QA_Report.md": "QA_Report.md",
    }
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(ROOT.rglob("*")):
            if path.is_file() and include_in_code_zip(path):
                relative = path.relative_to(ROOT)
                archive_relative = Path(archive_name_overrides.get(str(relative), str(relative)))
                archive.write(path, Path(prefix) / archive_relative)


def main() -> None:
    if DELIVERY.exists():
        shutil.rmtree(DELIVERY)
    DELIVERY.mkdir(parents=True)

    source_docs = ROOT / "manuscript" / "submission_ready"
    submission_files = {
        "Cover_Letter.docx": "Cover_Letter.docx",
        "Main_Manuscript_Submission_Ready.docx": "Manuscript.docx",
        "Main_Manuscript_Submission_Ready.pdf": "Manuscript.pdf",
        "Supplementary_Materials_Submission_Ready.docx": "Supplement.docx",
        "Supplementary_Materials_Submission_Ready.pdf": "Supplement.pdf",
    }
    for source_name, delivery_name in submission_files.items():
        shutil.copy2(source_docs / source_name, DELIVERY / delivery_name)
    artifact_root = DELIVERY / "Figures_and_Tables"
    for source_name, target_name in [
        ("main_figures", "Main_Figures"),
        ("main_tables", "Main_Tables"),
        ("supplementary_figures", "Supplementary_Figures"),
        ("supplementary_tables", "Supplementary_Tables"),
    ]:
        source_dir = ROOT / "outputs" / source_name
        target_dir = artifact_root / target_name
        target_dir.mkdir(parents=True)
        for source_path in sorted(source_dir.iterdir()):
            if not source_path.is_file():
                continue
            delivery_name = submission_artifact_name(source_path.name, source_name)
            if delivery_name is not None:
                shutil.copy2(source_path, target_dir / delivery_name)

    code_zip = DELIVERY / "Supplementary_Code_S1.zip"
    build_code_zip(code_zip)

    print(f"Submission package written to {DELIVERY}")


if __name__ == "__main__":
    main()
