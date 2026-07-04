#!/usr/bin/env python3
"""Reconstruct a processed analysis table from the OSF raw experiment logs.

This file implements the paper pipeline as far as it is recoverable from the
released data and paper text: read each per-experiment zip, compute student-level
learning outcomes, apply the Table-5 learning transformation, z-score within
experiment using a pooled within-condition SD, map documented conditions into the
research-question pairs, and attach student/class/teacher/school covariates.

Important reproducibility note
------------------------------
The OSF release includes the canonical `processed_experiment_data.csv`, but it
does not include the authors' original private extraction/cleaning script. This
reconstruction therefore runs a transparent best-effort raw-to-processed pass and
then validates it against the canonical processed file. The final statistical
reproduction script defaults to the canonical processed file for paper-faithful
figures, but this script gives a complete auditable raw-log pass.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

CONDITION_COLUMNS = [
    "No Choice",
    "Choice",
    "Text",
    "Video",
    "Non-Motivational",
    "Motivational",
    "Non-Adaptive",
    "Adaptive",
    "Answer Only",
    "Hint",
    "Video Hint",
    "Example",
    "Video Example",
    "Explanation",
    "Video Explanation",
    "Scaffolding",
    "Video Scaffolding",
    "2 Problems Required For Mastery",
    "3 Problems Required For Mastery",
    "4 Problems Required For Mastery",
    "5 Problems Required For Mastery",
    "Black Text",
    "Red Text",
    "Blue Text",
    "No Feedback",
    "Common Wrong Answer Feedback",
    "Multiple Choice",
    "Fill-In",
    "No Emotion",
    "Emotion",
]

# Pair direction follows the canonical processed file: condition 0 is the first
# side, condition 1 is the second side.
STANDARD_PAIRS = [
    ("No Choice", "Choice", "No Choice vs. Choice"),
    ("Text", "Video", "Text vs. Video"),
    ("Non-Motivational", "Motivational", "Non-Motivational vs. Motivational"),
    ("Non-Adaptive", "Adaptive", "Non-Adaptive vs. Adaptive"),
    ("No Feedback", "Common Wrong Answer Feedback", "No Feedback vs. Common Wrong Answer Feedback"),
    ("Multiple Choice", "Fill-In", "Multiple Choice vs. Fill-In"),
    ("No Emotion", "Emotion", "No Emotion vs. Emotion"),
    ("Answer Only", "Hint", "Answer Only vs. Hint"),
    ("Answer Only", "Video Hint", "Answer Only vs. Video Hint"),
    ("Answer Only", "Example", "Answer Only vs. Example"),
    ("Answer Only", "Video Example", "Answer Only vs. Video Example"),
    ("Answer Only", "Explanation", "Answer Only vs. Explanation"),
    ("Answer Only", "Scaffolding", "Answer Only vs. Scaffolding"),
    ("Answer Only", "Video Scaffolding", "Answer Only vs. Video Scaffolding"),
    ("Hint", "Video Hint", "Hint vs. Video Hint"),
    ("Example", "Video Example", "Example vs. Video Example"),
    ("Scaffolding", "Video Scaffolding", "Scaffolding vs. Video Scaffolding"),
]

PTM_COLUMNS = {
    2: "2 Problems Required For Mastery",
    3: "3 Problems Required For Mastery",
    4: "4 Problems Required For Mastery",
    5: "5 Problems Required For Mastery",
}

# High-level choice research questions that are not explicit condition columns in
# the condition spreadsheet. These are inferred from the experiment IDs in the
# canonical processed data and the experiment descriptions.
CHOICE_SUBPAIR_BY_EXPERIMENT = {
    "PSA59TP": "Problems Required for Mastery_No_Choice vs. Problems Required for Mastery_Choice",
    "PSAUTWT": "Problems Required for Mastery_No_Choice vs. Problems Required for Mastery_Choice",
    "PSATZEJ": "Video or Text_No_Choice vs. Video or Text_Choice",
    "PSAWHF4": "Video or Text_No_Choice vs. Video or Text_Choice",
    "PSA98J7": "Text Color_No_Choice vs. Text Color_Choice",
    "PSAUUKY": "Problem Difficulty_No_Choice vs. Problem Difficulty_Choice",
    "PSAUTWU": "Problem Difficulty_No_Choice vs. Problem Difficulty_Choice",
    "PSAU4JD": "Problem Difficulty_No_Choice vs. Problem Difficulty_Choice",
    "PSARZX2": "Problem Difficulty_No_Choice vs. Problem Difficulty_Choice",
}


def norm_condition_label(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    s = str(value).strip().lower()
    if s == "":
        return None
    s = s.replace(" ", "")
    return s


def parse_label_set(value: object) -> set[str]:
    if value is None or pd.isna(value):
        return set()
    return {norm_condition_label(part) for part in str(value).split(",") if norm_condition_label(part)}


def normalize_condition_columns(df: pd.DataFrame) -> pd.DataFrame:
    # The supplied CSV has one accidental trailing space in "Red Text ".
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


@dataclass(frozen=True)
class PairSpec:
    pair_name: str
    control_labels: frozenset[str]
    treatment_labels: frozenset[str]


def pair_specs_for_row(row: pd.Series) -> list[PairSpec]:
    specs: list[PairSpec] = []

    def add(col0: str, col1: str, pair_name: str) -> None:
        labels0 = parse_label_set(row.get(col0))
        labels1 = parse_label_set(row.get(col1))
        if labels0 and labels1:
            specs.append(PairSpec(pair_name, frozenset(labels0), frozenset(labels1)))

    for col0, col1, pair_name in STANDARD_PAIRS:
        add(col0, col1, pair_name)

    for low in [2, 3, 4]:
        for high in range(low + 1, 6):
            col_low = PTM_COLUMNS[low]
            col_high = PTM_COLUMNS[high]
            labels_low = parse_label_set(row.get(col_low))
            labels_high = parse_label_set(row.get(col_high))
            if labels_low and labels_high:
                specs.append(PairSpec(f"{low} PTM vs. {high} PTM", frozenset(labels_low), frozenset(labels_high)))

    eid = str(row["experiment_id"])
    if eid in CHOICE_SUBPAIR_BY_EXPERIMENT:
        labels0 = parse_label_set(row.get("No Choice"))
        labels1 = parse_label_set(row.get("Choice"))
        if labels0 and labels1:
            specs.append(PairSpec(CHOICE_SUBPAIR_BY_EXPERIMENT[eid], frozenset(labels0), frozenset(labels1)))

    # De-duplicate while preserving order.
    seen: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()
    out: list[PairSpec] = []
    for spec in specs:
        key = (spec.pair_name, tuple(sorted(spec.control_labels)), tuple(sorted(spec.treatment_labels)))
        if key not in seen:
            seen.add(key)
            out.append(spec)
    return out


def read_member(zip_path: Path, member: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as fh:
            return pd.read_csv(fh)


def to_datetime_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True)


def safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    out = pd.to_numeric(num, errors="coerce") / pd.to_numeric(den, errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def compute_scaled_learning(alogs: pd.DataFrame, dependent_measure: str) -> pd.Series:
    completed = alogs["end_time"].notna().astype(int)
    dm = str(dependent_measure).strip().lower()

    if dm in {"posttest", "posttest score"}:
        # The canonical OSF processed file is an affine z-score of the
        # attempted posttest percent correct; missing posttests are treated as 0.
        score = safe_div(alogs["posttest_correct"], alogs["posttest_problem_count"])
        return score.fillna(0)

    if dm in {"learning gains", "learning gain"}:
        pre = safe_div(alogs["pretest_correct"], alogs["pretest_problem_count"])
        post = safe_div(alogs["posttest_correct"], alogs["posttest_problem_count"])
        gain = post - pre
        return (gain + 1).where(completed.eq(1), 0).fillna(0)

    if dm in {"problem set correctness", "assignment correctness"}:
        # In the canonical processed file, problem-set correctness is normalized
        # by the full expected problem count for that experimental assignment,
        # not by the number a student happened to attempt before stopping.
        denom = pd.to_numeric(alogs["condition_problem_count"], errors="coerce").max()
        if not np.isfinite(denom) or denom == 0:
            denom = 1.0
        return (pd.to_numeric(alogs["condition_total_correct"], errors="coerce") / denom).fillna(0)

    if dm in {"completion", "assignment completion"}:
        return completed.astype(float)

    if dm in {"problems to mastery", "problems-to-mastery"}:
        # The released processed file is exactly an affine transform of
        # -log(condition_problem_count) within each experiment. This differs from
        # the simplified formula printed in the paper table, so we implement the
        # public data behavior here and document the discrepancy in README.
        ptm = pd.to_numeric(alogs["condition_problem_count"], errors="coerce")
        val = -np.log(ptm)
        val = pd.Series(val, index=alogs.index).replace([np.inf, -np.inf], np.nan)
        return val.fillna(0)

    raise ValueError(f"Unsupported dependent measure: {dependent_measure}")


def pooled_within_condition_sd(df: pd.DataFrame, value_col: str, condition_col: str) -> float:
    parts = []
    denom = 0
    for _, group in df.groupby(condition_col):
        vals = pd.to_numeric(group[value_col], errors="coerce").dropna()
        if len(vals) >= 2:
            parts.append((len(vals) - 1) * vals.var(ddof=1))
            denom += len(vals) - 1
    if denom <= 0:
        return float(pd.to_numeric(df[value_col], errors="coerce").std(ddof=1))
    return float(math.sqrt(sum(parts) / denom))


def add_covariates(alogs: pd.DataFrame, priors: pd.DataFrame) -> pd.DataFrame:
    df = alogs.merge(priors, on=["experiment_id", "student_id"], how="left", suffixes=("", "_prior"))

    # Assignment completion and dates.
    df["assignment_completed"] = df["end_time"].notna().astype(int)
    start_dt = to_datetime_utc(df["start_time"])
    class_created = to_datetime_utc(df["class_creation_date"])
    teacher_created = to_datetime_utc(df["teacher_account_creation_date"])
    df["class_age_in_days"] = ((start_dt - class_created).dt.total_seconds() / 86400.0).floordiv(1).astype("Int64")
    df["teacher_account_age_in_days"] = ((start_dt - teacher_created).dt.total_seconds() / 86400.0).floordiv(1).astype("Int64")

    # Student priors.
    df["no_student_prior_skill_builders"] = (df["student_prior_started_skill_builder_count"].fillna(0) == 0).astype(int)
    df["no_student_prior_problem_sets"] = (df["student_prior_started_problem_set_count"].fillna(0) == 0).astype(int)
    df["no_student_prior_completed_problems"] = (df["student_prior_completed_problem_count"].fillna(0) == 0).astype(int)
    df["no_student_prior_attempted_problems"] = df["no_student_prior_completed_problems"]
    df["student_prior_skill_builder_percent_completed"] = safe_div(
        df["student_prior_completed_skill_builder_count"], df["student_prior_started_skill_builder_count"]
    )
    df["student_prior_problem_set_percent_completed"] = safe_div(
        df["student_prior_completed_problem_set_count"], df["student_prior_started_problem_set_count"]
    )

    # Class priors: raw file stores assigned counts and start/completion percentages.
    df["class_prior_started_skill_builder_count"] = (
        pd.to_numeric(df["class_prior_skill_builder_count"], errors="coerce")
        * pd.to_numeric(df["class_prior_skill_builder_percent_started"], errors="coerce")
    )
    df["class_prior_started_problem_set_count"] = (
        pd.to_numeric(df["class_prior_problem_set_count"], errors="coerce")
        * pd.to_numeric(df["class_prior_problem_set_percent_started"], errors="coerce")
    )
    df["no_class_prior_skill_builders"] = (df["class_prior_started_skill_builder_count"].fillna(0) == 0).astype(int)
    df["no_class_prior_problem_sets"] = (df["class_prior_started_problem_set_count"].fillna(0) == 0).astype(int)
    df["no_class_prior_completed_problems"] = (df["class_prior_completed_problem_count"].fillna(0) == 0).astype(int)
    df["no_class_prior_attempted_problems"] = df["no_class_prior_completed_problems"]
    df["class_prior_skill_builder_percent_completed"] = pd.to_numeric(
        df["class_prior_skill_builder_percent_completed"], errors="coerce"
    )
    df["class_prior_problem_set_percent_completed"] = pd.to_numeric(
        df["class_prior_problem_set_percent_completed"], errors="coerce"
    )
    df.loc[df["no_class_prior_skill_builders"].eq(1), "class_prior_skill_builder_percent_completed"] = np.nan
    df.loc[df["no_class_prior_problem_sets"].eq(1), "class_prior_problem_set_percent_completed"] = np.nan

    keep = [
        "experiment_id",
        "student_id",
        "assignment_completed",
        "no_student_prior_skill_builders",
        "no_student_prior_problem_sets",
        "no_student_prior_attempted_problems",
        "no_student_prior_completed_problems",
        "student_prior_started_skill_builder_count",
        "student_prior_skill_builder_percent_completed",
        "student_prior_started_problem_set_count",
        "student_prior_problem_set_percent_completed",
        "student_prior_completed_problem_count",
        "student_prior_median_first_response_time",
        "student_prior_median_time_on_task",
        "student_prior_average_attempt_count",
        "student_prior_average_correctness",
        "class_age_in_days",
        "class_student_count",
        "no_class_prior_skill_builders",
        "no_class_prior_problem_sets",
        "no_class_prior_attempted_problems",
        "no_class_prior_completed_problems",
        "class_prior_started_skill_builder_count",
        "class_prior_skill_builder_percent_completed",
        "class_prior_started_problem_set_count",
        "class_prior_problem_set_percent_completed",
        "class_prior_completed_problem_count",
        "class_prior_median_first_response_time",
        "class_prior_median_time_on_task",
        "class_prior_average_attempt_count",
        "class_prior_average_correctness",
        "teacher_account_age_in_days",
        "opportunity_zone",
    ]
    return df[keep]


def build_reconstructed(raw_dir: Path, conditions_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    conditions = normalize_condition_columns(pd.read_csv(conditions_csv))
    records: list[pd.DataFrame] = []
    diagnostics = []

    for _, row in conditions.iterrows():
        eid = str(row["experiment_id"])
        zip_path = raw_dir / f"{eid}.zip"
        if not zip_path.exists():
            diagnostics.append({"experiment_id": eid, "status": "missing_raw_zip"})
            continue

        specs = pair_specs_for_row(row)
        if not specs:
            diagnostics.append({"experiment_id": eid, "status": "no_pair_specs"})
            continue

        alogs = read_member(zip_path, "exp_alogs.csv")
        priors = read_member(zip_path, "priors.csv")
        alogs = alogs.copy()
        alogs["assigned_condition_norm"] = alogs["assigned_condition"].map(norm_condition_label)
        alogs["scaled_learning"] = compute_scaled_learning(alogs, row["dependent_measure"])

        # Normalize once per experiment over all documented labels that occur in a
        # pair. This keeps a student's normalized value constant across pair rows.
        documented_labels = set()
        for spec in specs:
            documented_labels.update(spec.control_labels)
            documented_labels.update(spec.treatment_labels)
        norm_base = alogs[alogs["assigned_condition_norm"].isin(documented_labels)].copy()
        mean = float(norm_base["scaled_learning"].mean())
        sd = pooled_within_condition_sd(norm_base, "scaled_learning", "assigned_condition_norm")
        if not np.isfinite(sd) or sd == 0:
            sd = float(norm_base["scaled_learning"].std(ddof=1)) or 1.0
        alogs["normalized_student_learning"] = (alogs["scaled_learning"] - mean) / sd

        cov = add_covariates(alogs, priors)
        cov["normalized_student_learning"] = alogs["normalized_student_learning"].to_numpy()
        cov["assigned_condition_norm"] = alogs["assigned_condition_norm"].to_numpy()

        for spec in specs:
            labels = set(spec.control_labels) | set(spec.treatment_labels)
            sub = cov[cov["assigned_condition_norm"].isin(labels)].copy()
            if sub.empty:
                continue
            sub["dependent_measure"] = row["dependent_measure"]
            sub["independent_measure_pair"] = spec.pair_name
            sub["condition"] = np.where(sub["assigned_condition_norm"].isin(spec.treatment_labels), 1, 0)
            sub = sub.drop(columns=["assigned_condition_norm"])
            # Match canonical column order.
            first = [
                "experiment_id",
                "dependent_measure",
                "independent_measure_pair",
                "condition",
                "student_id",
                "assignment_completed",
                "normalized_student_learning",
            ]
            rest = [c for c in sub.columns if c not in first]
            records.append(sub[first + rest])

        diagnostics.append(
            {
                "experiment_id": eid,
                "status": "ok",
                "dependent_measure": row["dependent_measure"],
                "pair_count": len(specs),
                "raw_student_rows": int(len(alogs)),
                "documented_student_rows": int(len(norm_base)),
            }
        )

    if not records:
        raise RuntimeError("No reconstructed rows were generated.")
    out = pd.concat(records, ignore_index=True, sort=False)
    out = out.sort_values(["experiment_id", "student_id", "independent_measure_pair", "condition"]).reset_index(drop=True)
    return out, pd.DataFrame(diagnostics)


def compare_to_official(reconstructed: pd.DataFrame, official_path: Path | None) -> dict:
    report: dict = {
        "reconstructed_rows": int(len(reconstructed)),
        "reconstructed_experiments": int(reconstructed["experiment_id"].nunique()),
        "reconstructed_unique_students": int(reconstructed["student_id"].nunique()),
        "reconstructed_pairs": int(reconstructed["independent_measure_pair"].nunique()),
    }
    if official_path is None or not official_path.exists():
        report["official_processed_found"] = False
        return report

    official = pd.read_csv(official_path)
    report.update(
        {
            "official_processed_found": True,
            "official_rows": int(len(official)),
            "official_experiments": int(official["experiment_id"].nunique()),
            "official_unique_students": int(official["student_id"].nunique()),
            "official_pairs": int(official["independent_measure_pair"].nunique()),
        }
    )
    keys = ["experiment_id", "student_id", "independent_measure_pair", "condition"]
    rec_keys = reconstructed[keys].drop_duplicates()
    off_keys = official[keys].drop_duplicates()
    merged_keys = rec_keys.merge(off_keys, on=keys, how="inner")
    report["matched_key_rows"] = int(len(merged_keys))
    report["reconstructed_extra_key_rows"] = int(len(rec_keys) - len(merged_keys))
    report["official_missing_from_reconstruction_key_rows"] = int(len(off_keys) - len(merged_keys))

    # Pair-level count comparison is the most useful check for the paper tables.
    rec_counts = reconstructed.groupby("independent_measure_pair").size().rename("reconstructed_n")
    off_counts = official.groupby("independent_measure_pair").size().rename("official_n")
    pair_counts = pd.concat([off_counts, rec_counts], axis=1).fillna(0).astype(int)
    pair_counts["difference"] = pair_counts["reconstructed_n"] - pair_counts["official_n"]
    report["pair_count_max_abs_difference"] = int(pair_counts["difference"].abs().max()) if len(pair_counts) else 0
    report["pair_counts"] = pair_counts.reset_index().to_dict(orient="records")

    # Outcome comparison for exactly matching key rows.
    rec_small = reconstructed[keys + ["normalized_student_learning", "assignment_completed"]]
    off_small = official[keys + ["normalized_student_learning", "assignment_completed"]]
    both = off_small.merge(rec_small, on=keys, suffixes=("_official", "_reconstructed"), how="inner")
    if not both.empty:
        diff = (both["normalized_student_learning_official"] - both["normalized_student_learning_reconstructed"]).abs()
        report["matched_normalized_learning_mae"] = float(diff.mean())
        report["matched_normalized_learning_max_abs"] = float(diff.max())
        report["matched_assignment_completed_agreement"] = float(
            (both["assignment_completed_official"] == both["assignment_completed_reconstructed"]).mean()
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw_experiments"))
    parser.add_argument("--conditions", type=Path, default=Path("data/osf_unpacked/experiment_conditions.csv"))
    parser.add_argument("--official", type=Path, default=Path("data/osf_unpacked/processed_experiment_data.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/reconstructed_processed_experiment_data.csv"))
    parser.add_argument("--diagnostics", type=Path, default=Path("outputs/raw_reconstruction_diagnostics.csv"))
    parser.add_argument("--report", type=Path, default=Path("outputs/raw_reconstruction_validation.json"))
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    reconstructed, diagnostics = build_reconstructed(args.raw_dir, args.conditions)
    reconstructed.to_csv(args.out, index=False)
    diagnostics.to_csv(args.diagnostics, index=False)
    report = compare_to_official(reconstructed, args.official)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote reconstructed processed data: {args.out} ({len(reconstructed):,} rows)")
    print(f"Wrote diagnostics: {args.diagnostics}")
    print(f"Wrote validation report: {args.report}")
    if report.get("official_processed_found"):
        print(
            "Official processed rows: "
            f"{report['official_rows']:,}; reconstructed rows: {report['reconstructed_rows']:,}; "
            f"matched key rows: {report['matched_key_rows']:,}"
        )


if __name__ == "__main__":
    main()
