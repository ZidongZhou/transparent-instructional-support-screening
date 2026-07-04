#!/usr/bin/env python3
"""Reproduce aggregate analyses from Prihar et al. (EDM 2022).

This script uses the processed OSF dataset distributed with the paper
"Exploring Common Trends in Online Educational Experiments" and recreates the
main aggregate models and plots (Figures 2--7 style outputs).

The processed file already contains the paper's normalized learning outcome,
`normalized_student_learning`. The script therefore focuses on reproducing the
published statistical comparisons across research-question groups.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from policy_learning.common import apply_paper_style
apply_paper_style()

# ----------------------------- Configuration ----------------------------- #

OUTCOME_LEARNING = "normalized_student_learning"
OUTCOME_COMPLETION = "assignment_completed"

# Columns that should never be used as student/class/teacher/school covariates.
BASE_EXCLUDE = {
    "experiment_id",
    "dependent_measure",
    "independent_measure_pair",
    "condition",
    "student_id",
    OUTCOME_LEARNING,
    OUTCOME_COMPLETION,
}

# Pair names exactly as they appear in processed_experiment_data.csv.
MASTERY_PAIRS: Dict[Tuple[int, int], str] = {
    (2, 3): "2 PTM vs. 3 PTM",
    (2, 4): "2 PTM vs. 4 PTM",
    (2, 5): "2 PTM vs. 5 PTM",
    (3, 4): "3 PTM vs. 4 PTM",
    (3, 5): "3 PTM vs. 5 PTM",
    (4, 5): "4 PTM vs. 5 PTM",
}

TUTORING_PAIRS: List[Tuple[str, str]] = [
    ("Video Scaffolding vs. Answer Only", "Answer Only vs. Video Scaffolding"),
    ("Video Example vs. Answer Only", "Answer Only vs. Video Example"),
    ("Scaffolding vs. Answer Only", "Answer Only vs. Scaffolding"),
    ("Hint vs. Answer Only", "Answer Only vs. Hint"),
    ("Explanation vs. Answer Only", "Answer Only vs. Explanation"),
    ("Example vs. Answer Only", "Answer Only vs. Example"),
]

PRIOR_KNOWLEDGE_TUTORING_PAIRS: List[Tuple[str, str]] = [
    ("Video Scaffolding vs. Answer Only", "Answer Only vs. Video Scaffolding"),
    ("Scaffolding vs. Answer Only", "Answer Only vs. Scaffolding"),
    ("Hint vs. Answer Only", "Answer Only vs. Hint"),
    ("Example vs. Answer Only", "Answer Only vs. Example"),
]

OTHER_PAIRS: List[Tuple[str, str]] = [
    ("Video vs. Text", "Text vs. Video"),
    ("Motivational vs. Non-Motivational", "Non-Motivational vs. Motivational"),
    ("Adaptive vs. Non-Adaptive", "Non-Adaptive vs. Adaptive"),
    (
        "Common Wrong Answer Feedback vs. No Feedback",
        "No Feedback vs. Common Wrong Answer Feedback",
    ),
    ("Emotion vs. No Emotion", "No Emotion vs. Emotion"),
    ("Choice vs. No Choice", "No Choice vs. Choice"),
    ("Fill-In vs. Multiple Choice", "Multiple Choice vs. Fill-In"),
]

VIDEO_TEXT_BY_TUTORING: List[Tuple[str, str]] = [
    ("Scaffolding", "Scaffolding vs. Video Scaffolding"),
    ("Hint", "Hint vs. Video Hint"),
    ("Example", "Example vs. Video Example"),
]

# ----------------------------- Data utilities ----------------------------- #


def load_data(path: Path) -> pd.DataFrame:
    """Load processed experiment data and apply minimal type cleanup."""
    data = pd.read_csv(path)
    required = {
        "experiment_id",
        "independent_measure_pair",
        "condition",
        "student_id",
        OUTCOME_LEARNING,
        OUTCOME_COMPLETION,
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")
    data["condition"] = data["condition"].astype(int)
    return data


def summarize_research_questions(data: pd.DataFrame) -> pd.DataFrame:
    """Create a Table-2-style summary by independent-measure pair."""
    summary = (
        data.groupby("independent_measure_pair")
        .agg(
            row_count=("student_id", "size"),
            unique_students=("student_id", "nunique"),
            experiment_count=("experiment_id", "nunique"),
            treatment_fraction=("condition", "mean"),
        )
        .reset_index()
        .sort_values(["row_count", "independent_measure_pair"], ascending=[False, True])
    )
    return summary


def _numeric_covariate_columns(
    data: pd.DataFrame,
    outcome_col: str,
    include_missing_flags: bool = True,
) -> List[str]:
    """Select numeric covariates matching the paper's student/class/teacher features.

    The dataset also contains the outcome-related variable `assignment_completed`;
    it is deliberately excluded from learning models to avoid post-treatment
    adjustment. Missingness flags are available in the processed OSF data and are
    useful for reproducing the paper's reported adjusted effects.
    """
    excluded = set(BASE_EXCLUDE)
    excluded.add(outcome_col)
    candidates = []
    for col in data.columns:
        if col in excluded:
            continue
        if not include_missing_flags and col.startswith("no_"):
            continue
        if pd.api.types.is_numeric_dtype(data[col]):
            candidates.append(col)
    return candidates


def _design_matrix(
    data: pd.DataFrame,
    outcome_col: str,
    include_missing_flags: bool = True,
) -> pd.DataFrame:
    """Build an OLS design matrix.

    Predictors:
    - condition indicator;
    - fixed effects for experiment_id;
    - numeric prior/class/teacher/school covariates, mean-imputed;
    - opportunity_zone dummy variables.
    """
    x = pd.DataFrame({"condition": data["condition"].astype(float).to_numpy()}, index=data.index)

    exp_dummies = pd.get_dummies(
        data["experiment_id"].astype(str), prefix="experiment", drop_first=True, dtype=float
    )
    x = pd.concat([x, exp_dummies], axis=1)

    for col in _numeric_covariate_columns(data, outcome_col, include_missing_flags):
        s = data[col].astype(float)
        if s.notna().any():
            s = s.fillna(float(s.mean()))
        else:
            s = s.fillna(0.0)
        x[col] = s.to_numpy()

    if "opportunity_zone" in data.columns:
        oz = pd.get_dummies(
            data["opportunity_zone"].fillna("Missing").astype(str),
            prefix="opportunity_zone",
            drop_first=True,
            dtype=float,
        )
        x = pd.concat([x, oz], axis=1)

    x = sm.add_constant(x, has_constant="add")
    return x


def cohen_d(y0: pd.Series, y1: pd.Series) -> float:
    """Compute Cohen's d as mean(condition=1)-mean(condition=0) / pooled SD."""
    y0 = pd.to_numeric(y0, errors="coerce").dropna()
    y1 = pd.to_numeric(y1, errors="coerce").dropna()
    n0, n1 = len(y0), len(y1)
    if n0 < 2 or n1 < 2:
        return float("nan")
    pooled_var = ((n0 - 1) * y0.var(ddof=1) + (n1 - 1) * y1.var(ddof=1)) / (n0 + n1 - 2)
    if pooled_var <= 0:
        return float("nan")
    return float((y1.mean() - y0.mean()) / math.sqrt(pooled_var))


def fit_condition_model(
    data: pd.DataFrame,
    outcome_col: str = OUTCOME_LEARNING,
    include_missing_flags: bool = True,
) -> Dict[str, float]:
    """Fit adjusted OLS and return treatment-effect statistics.

    Effect direction is always condition=1 minus condition=0. Pair labels in the
    processed data are generally "control vs. treatment", so this direction
    matches the paper's treatment-vs-control forest plots.
    """
    if data.empty:
        raise ValueError("Cannot fit a model on an empty dataset.")
    if data["condition"].nunique() != 2:
        raise ValueError("Model requires exactly two condition values.")

    y = pd.to_numeric(data[outcome_col], errors="coerce")
    keep = y.notna()
    y = y.loc[keep].astype(float)
    model_data = data.loc[keep].copy()
    x = _design_matrix(model_data, outcome_col, include_missing_flags)

    model = sm.OLS(y, x).fit()
    conf = model.conf_int().loc["condition"]

    y0 = model_data.loc[model_data["condition"] == 0, outcome_col]
    y1 = model_data.loc[model_data["condition"] == 1, outcome_col]
    result = {
        "n": int(len(model_data)),
        "n_control": int((model_data["condition"] == 0).sum()),
        "n_treatment": int((model_data["condition"] == 1).sum()),
        "experiment_count": int(model_data["experiment_id"].nunique()),
        "coef": float(model.params["condition"]),
        "ci_low": float(conf.iloc[0]),
        "ci_high": float(conf.iloc[1]),
        "p_value": float(model.pvalues["condition"]),
        "cohen_d": cohen_d(y0, y1),
        "control_mean": float(pd.to_numeric(y0, errors="coerce").mean()),
        "treatment_mean": float(pd.to_numeric(y1, errors="coerce").mean()),
        "outcome": outcome_col,
    }
    return result


def analyze_pairs(
    data: pd.DataFrame,
    pairs: Sequence[Tuple[str, str]],
    outcome_col: str = OUTCOME_LEARNING,
    include_missing_flags: bool = True,
) -> pd.DataFrame:
    rows = []
    for display_label, pair_name in pairs:
        subset = data[data["independent_measure_pair"] == pair_name]
        res = fit_condition_model(subset, outcome_col, include_missing_flags)
        res.update({"display_label": display_label, "pair_name": pair_name, "subset": "all"})
        rows.append(res)
    return pd.DataFrame(rows)


# ----------------------------- Plot utilities ----------------------------- #


def _format_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 1e-3:
        return "<1e-3"
    return f"{p:.3f}"


def _annotate_matrix(ax, values: np.ndarray, pvals: np.ndarray) -> None:
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            p = pvals[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}\n({_format_p(p)})", ha="center", va="center", fontsize=9)


def plot_mastery_heatmap(
    matrix: pd.DataFrame,
    pvals: pd.DataFrame,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
) -> None:
    values = matrix.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    finite = values[np.isfinite(values)]
    vmax = float(max(abs(finite.min()), abs(finite.max()))) if len(finite) else 1.0
    im = ax.imshow(values, vmin=-vmax, vmax=vmax, cmap="coolwarm")
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns)
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _annotate_matrix(ax, values, pvals.to_numpy(dtype=float))
    fig.colorbar(im, ax=ax, shrink=0.8, label="Adjusted effect")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_forest(
    results: pd.DataFrame,
    title: str,
    xlabel: str,
    output_path: Path,
    xline: float = 0.0,
) -> None:
    results = results.copy().reset_index(drop=True)
    y = np.arange(len(results))
    fig_height = max(4.5, 0.75 * len(results) + 1.5)
    fig, ax = plt.subplots(figsize=(9.5, fig_height))
    ax.axvline(xline, linestyle="--", linewidth=1)
    ax.errorbar(
        results["coef"],
        y,
        xerr=[results["coef"] - results["ci_low"], results["ci_high"] - results["coef"]],
        fmt="o",
        capsize=3,
    )
    labels = []
    for _, r in results.iterrows():
        labels.append(
            f"{r['display_label']}\n"
            f"Effect={r['coef']:.3f}; n={int(r['n'])}; p={_format_p(float(r['p_value']))}"
        )
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_prior_knowledge_forest(
    results: pd.DataFrame,
    output_path: Path,
) -> None:
    labels = list(results["display_label"].drop_duplicates())
    y_base = np.arange(len(labels))
    width = 0.18
    fig, ax = plt.subplots(figsize=(10, max(5.0, len(labels) * 0.9 + 1.5)))
    ax.axvline(0, linestyle="--", linewidth=1)
    markers = {"below_average_prior": "s", "above_average_prior": "^"}
    offsets = {"below_average_prior": -width, "above_average_prior": width}
    legend_labels = {
        "below_average_prior": "Below-average prior correctness",
        "above_average_prior": "Above-average prior correctness",
    }
    for subset_name in ["below_average_prior", "above_average_prior"]:
        sub = results[results["subset"] == subset_name].set_index("display_label").loc[labels]
        y = y_base + offsets[subset_name]
        ax.errorbar(
            sub["coef"],
            y,
            xerr=[sub["coef"] - sub["ci_low"], sub["ci_high"] - sub["coef"]],
            fmt=markers[subset_name],
            capsize=3,
            label=legend_labels[subset_name],
        )
    ax.set_yticks(y_base)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Adjusted normalized student learning effect")
    ax.set_title("Tutoring effects by prior correctness group")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


# ----------------------------- Analyses ----------------------------- #


def mastery_matrices(
    data: pd.DataFrame,
    outdir: Path,
    include_missing_flags: bool,
) -> pd.DataFrame:
    rows = []

    def build_matrix(outcome_col: str, completed_only: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
        row_labels = ["2", "3", "4"]
        col_labels = ["3", "4", "5"]
        matrix = pd.DataFrame(np.nan, index=row_labels, columns=col_labels)
        pvals = pd.DataFrame(np.nan, index=row_labels, columns=col_labels)
        for (low, high), pair_name in MASTERY_PAIRS.items():
            subset = data[data["independent_measure_pair"] == pair_name].copy()
            if completed_only:
                subset = subset[subset[OUTCOME_COMPLETION] == 1]
            res = fit_condition_model(subset, outcome_col, include_missing_flags)
            # Pair names are "low PTM vs. high PTM" and condition=1 is the high-PTM group.
            # Paper-style mastery matrices show the effect of requiring fewer problems
            # compared with requiring more problems, so reverse the sign.
            effect_low_vs_high = -res["coef"]
            ci_low_rev = -res["ci_high"]
            ci_high_rev = -res["ci_low"]
            if str(low) in matrix.index and str(high) in matrix.columns:
                matrix.loc[str(low), str(high)] = effect_low_vs_high
                pvals.loc[str(low), str(high)] = res["p_value"]
            rows.append(
                {
                    "analysis": "mastery_completion_requirements",
                    "display_label": f"{low} correct for mastery vs. {high} correct for mastery",
                    "pair_name": pair_name,
                    "subset": "completed_only" if completed_only else "all",
                    "outcome": outcome_col,
                    **res,
                    "paper_oriented_coef": effect_low_vs_high,
                    "paper_oriented_ci_low": ci_low_rev,
                    "paper_oriented_ci_high": ci_high_rev,
                }
            )
        return matrix, pvals

    learning, learning_p = build_matrix(OUTCOME_LEARNING, completed_only=False)
    plot_mastery_heatmap(
        learning,
        learning_p,
        "Effect of mastery requirements on normalized student learning",
        "More problems required in a row for mastery",
        "Fewer problems required in a row for mastery",
        outdir / "figures" / "figure_2_mastery_learning.png",
    )

    completion, completion_p = build_matrix(OUTCOME_COMPLETION, completed_only=False)
    plot_mastery_heatmap(
        completion,
        completion_p,
        "Effect of mastery requirements on assignment completion",
        "More problems required in a row for mastery",
        "Fewer problems required in a row for mastery",
        outdir / "figures" / "figure_3a_mastery_completion.png",
    )

    completed_learning, completed_learning_p = build_matrix(OUTCOME_LEARNING, completed_only=True)
    plot_mastery_heatmap(
        completed_learning,
        completed_learning_p,
        "Effect of mastery requirements among assignment completers",
        "More problems required in a row for mastery",
        "Fewer problems required in a row for mastery",
        outdir / "figures" / "figure_3b_mastery_learning_completed_only.png",
    )
    return pd.DataFrame(rows)


def prior_knowledge_analysis(
    data: pd.DataFrame,
    include_missing_flags: bool,
) -> pd.DataFrame:
    rows = []
    prior_col = "student_prior_average_correctness"
    for display_label, pair_name in PRIOR_KNOWLEDGE_TUTORING_PAIRS:
        subset = data[data["independent_measure_pair"] == pair_name].copy()
        subset = subset[subset[prior_col].notna()].copy()
        if subset.empty:
            continue
        threshold = float(subset[prior_col].mean())
        groups = {
            "below_average_prior": subset[subset[prior_col] <= threshold],
            "above_average_prior": subset[subset[prior_col] > threshold],
        }
        for subset_name, group in groups.items():
            if group["condition"].nunique() != 2:
                continue
            res = fit_condition_model(group, OUTCOME_LEARNING, include_missing_flags)
            res.update(
                {
                    "analysis": "tutoring_by_prior_knowledge",
                    "display_label": display_label,
                    "pair_name": pair_name,
                    "subset": subset_name,
                    "prior_correctness_threshold": threshold,
                }
            )
            rows.append(res)
    return pd.DataFrame(rows)


def write_manifest(outdir: Path, data_path: Path, results: pd.DataFrame) -> None:
    manifest = {
        "data_file": str(data_path),
        "result_rows": int(len(results)),
        "figures": sorted(str(p.relative_to(outdir)) for p in (outdir / "figures").glob("*.png")),
        "tables": sorted(str(p.relative_to(outdir)) for p in (outdir / "tables").glob("*.csv")),
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def run(data_path: Path, outdir: Path, include_missing_flags: bool = True) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "figures").mkdir(exist_ok=True)
    (outdir / "tables").mkdir(exist_ok=True)

    data = load_data(data_path)
    summary = summarize_research_questions(data)
    summary.to_csv(outdir / "tables" / "research_question_summary.csv", index=False)

    result_frames: List[pd.DataFrame] = []

    mastery = mastery_matrices(data, outdir, include_missing_flags)
    result_frames.append(mastery)

    tutoring = analyze_pairs(data, TUTORING_PAIRS, OUTCOME_LEARNING, include_missing_flags)
    tutoring.insert(0, "analysis", "tutoring_vs_answer_only")
    result_frames.append(tutoring)
    plot_forest(
        tutoring,
        "Effects of tutoring strategies compared to answer-only feedback",
        "Adjusted normalized student learning effect",
        outdir / "figures" / "figure_4_tutoring_vs_answer_only.png",
    )

    prior = prior_knowledge_analysis(data, include_missing_flags)
    result_frames.append(prior)
    if not prior.empty:
        plot_prior_knowledge_forest(prior, outdir / "figures" / "figure_5_tutoring_by_prior_correctness.png")

    other = analyze_pairs(data, OTHER_PAIRS, OUTCOME_LEARNING, include_missing_flags)
    other.insert(0, "analysis", "other_instructional_interventions")
    result_frames.append(other)
    plot_forest(
        other,
        "Effects of other instructional interventions",
        "Adjusted normalized student learning effect",
        outdir / "figures" / "figure_6_other_instructional_interventions.png",
    )

    video_text = analyze_pairs(data, VIDEO_TEXT_BY_TUTORING, OUTCOME_LEARNING, include_missing_flags)
    video_text.insert(0, "analysis", "video_vs_text_by_tutoring_strategy")
    result_frames.append(video_text)
    plot_forest(
        video_text,
        "Effect of video instead of text by tutoring strategy",
        "Adjusted normalized student learning effect",
        outdir / "figures" / "figure_7_video_vs_text_by_tutoring.png",
    )

    all_results = pd.concat(result_frames, ignore_index=True, sort=False)
    # Stable, human-readable column order.
    preferred = [
        "analysis",
        "display_label",
        "pair_name",
        "subset",
        "outcome",
        "n",
        "experiment_count",
        "n_control",
        "n_treatment",
        "coef",
        "ci_low",
        "ci_high",
        "p_value",
        "cohen_d",
        "paper_oriented_coef",
        "paper_oriented_ci_low",
        "paper_oriented_ci_high",
        "control_mean",
        "treatment_mean",
        "prior_correctness_threshold",
    ]
    ordered = [c for c in preferred if c in all_results.columns] + [
        c for c in all_results.columns if c not in preferred
    ]
    all_results = all_results[ordered]
    all_results.to_csv(outdir / "tables" / "all_model_results.csv", index=False)

    write_manifest(outdir, data_path, all_results)
    print(f"Done. Results written to {outdir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed_experiment_data.csv"),
        help="Path to processed_experiment_data.csv.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs"),
        help="Directory for figures, tables, and manifest.",
    )
    parser.add_argument(
        "--no-missing-flags",
        action="store_true",
        help="Exclude no_* missingness indicator columns from adjusted models.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.data, args.out, include_missing_flags=not args.no_missing_flags)
