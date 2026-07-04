#!/usr/bin/env python3
"""Lightweight DOCX narrative-number check for the direction-confirmed analysis.

This complements CSV-to-CSV checks by scanning the Word manuscript and
supplementary materials for the primary analysis hierarchy and key estimates.
It is intentionally conservative: it checks the presence of critical numbers and
phrases rather than parsing every table cell.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import re
import pandas as pd
from docx import Document

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAIN = ROOT / "manuscript" / "submission_ready" / "Main_Manuscript_Submission_Ready.docx"
DEFAULT_SUPP = ROOT / "manuscript" / "submission_ready" / "Supplementary_Materials_Submission_Ready.docx"


def text_from_docx(path: Path) -> str:
    doc = Document(path)
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return "\n".join(parts)


def require(text: str, needle: str, label: str) -> None:
    if needle not in text:
        raise AssertionError(f"Missing {label}: {needle}")


def forbid(text: str, needle: str, label: str) -> None:
    if needle in text:
        raise AssertionError(f"Stale {label}: {needle}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", type=Path, default=DEFAULT_MAIN)
    parser.add_argument("--supplement", type=Path, default=DEFAULT_SUPP)
    args = parser.parse_args()
    main_path = args.main.resolve()
    supp_path = args.supplement.resolve()
    if not main_path.exists():
        raise FileNotFoundError(main_path)
    if not supp_path.exists():
        raise FileNotFoundError(supp_path)
    main = text_from_docx(main_path)
    supp = text_from_docx(supp_path)
    cate = pd.read_csv(ROOT / "outputs" / "causal_ml" / "cate_model_comparison.csv")
    s10 = pd.read_csv(ROOT / "outputs" / "reviewer_sensitivity" / "S10_repeated_split_stability_summary.csv").iloc[0]
    s12 = pd.read_csv(ROOT / "outputs" / "reviewer_sensitivity" / "S12_transparent_rule_competitiveness.csv")
    fidelity = float(s12.loc[s12["policy_family"].eq("policy_tree"), "tree_fidelity_to_ml_targeting"].iloc[0])
    loeo = pd.read_csv(
        ROOT / "outputs" / "generalization" / "leave_one_experiment_out_summary.csv"
    ).iloc[0]
    for needle, label in [
        ("primary direction-confirmed sample", "primary-sample wording"),
        ("3004 observations", "primary row count"),
        ("2087 students", "primary student count"),
        ("11 experiment-pair records", "supported pair count"),
        ("five randomized experiments", "primary experiment count"),
        ("5366 observations", "expanded sample row count"),
        ("2362 observations", "manual subset row count"),
        ("0.205 SD", "primary effect"),
        (f"{cate['corr_with_dr_score'].max():.3f}", "CATE max pseudo-outcome correlation"),
        ("did not establish ML superiority", "policy caution"),
        ("0.133 SD", "20pct low-prior/ML gain"),
        ("Supplementary Table S5", "policy S5 callout"),
        ("Supplementary Table S6", "LOEO S6 callout"),
        ("Supplementary Table S14", "multiplicity callout"),
        ("200 refit-each-permutation", "formal refit count"),
        ("100 repeated student-grouped splits", "formal split count"),
        ("primary direction-confirmed, expanded recorded-direction, and manual-confirmation-required sensitivity summaries", "updated module-2 wording"),
        ("Transparent Screening of Instructional Support Needs in Online Learning", "revised title"),
        (f"mean gain of {loeo['mean_incremental_gain']:.3f} SD", "LOEO mean from current output"),
        ("essentially tied with the ML-ranked rule", "transparent-rule comparison"),
        ("Econometrica, 93(4), 1121", "published Econometrica citation"),
        ("https://doi.org/10.3982/ECTA19303", "published-method DOI"),
        ("Cheng Liu4", "fourth author"),
        ("School of Digital Business, Jiangsu Vocational Institute of Commerce", "fourth affiliation"),
        ("Fu & Weng, 2024", "2024 AI ethics citation"),
        ("Pan et al., 2024", "2024 learning analytics citation"),
        ("https://doi.org/10.1016/j.caeai.2024.100306", "AI ethics reference DOI"),
        ("https://doi.org/10.18608/jla.2023.8093", "learning analytics reference DOI"),
        ("https://doi.org/10.5281/zenodo.21186391", "Zenodo code archive DOI"),
        ("https://github.com/ZidongZhou/transparent-instructional-support-screening", "GitHub code repository"),
        ("validation, Z.Z., K.G., and C.L.", "fourth-author validation contribution"),
        ("prioritized for further evaluation or pilot support", "non-deployment introduction wording"),
        ("platform log data can inform instructional action", "platform-log wording"),
        ("was consistent with a fixed-rule signal", "bounded permutation wording"),
        ("can support useful group-level screening analyses", "bounded discussion wording"),
    ]:
        require(main, needle, label)
    abstract = next(
        p.text for p in Document(main_path).paragraphs
        if p.text.startswith("Online learning platforms record")
    )
    abstract_words = re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", abstract)
    if len(abstract_words) > 200:
        raise AssertionError(f"Abstract exceeds 200 words: {len(abstract_words)}")
    for needle, label in [
        ("Transparent Screening of Academic Support Needs", "old title"),
        ("NBER Working Paper No. 24678", "old NBER reference"),
        ("Chernozhukov et al., 2018b", "old in-text citation"),
        ("mean gain of 0.072 SD", "old LOEO narrative"),
        ("0.061 SD", "old LOEO table value"),
        ("largest 20% point estimate", "incorrect policy comparison"),
    ]:
        forbid(main, needle, label)
    require(supp, "0.052", "current PSAUK57 primary LOEO gain")
    require(supp, "-0.189 to 0.045", "current PSAUK57 primary LOEO interval")
    require(supp, "The present analysis treats", "submission-ready analysis hierarchy wording")
    version_pattern = re.compile(r"\bR[3-5]\b")
    if version_pattern.search(main) or version_pattern.search(supp):
        raise AssertionError("Stale internal revision label in submission documents")
    for needle, label in [
        ("Primary direction-confirmed sample", "supplement S3 primary row"),
        ("Expanded recorded-direction sample", "supplement expanded row"),
        ("Manual-confirmation-required exploratory subset", "supplement manual row"),
        ("0.205", "supplement primary effect"),
        ("0.187", "supplement manual effect"),
        (f"{s10['ml_gain_mean']:.3f}", "supplement repeated-split mean"),
        (f"{fidelity:.3f}", "policy-tree fidelity updated value"),
        ("Table S6B", "secondary expanded LOEO"),
        ("Table S14", "multiplicity sensitivity table"),
        ("module11_integrated_summary.json", "supplement S13 module 11 row"),
        ("integrated_summary", "supplement S13 module 11 judgment"),
    ]:
        require(supp, needle, label)
    print("DOCX narrative-number check passed.")

if __name__ == "__main__":
    main()
