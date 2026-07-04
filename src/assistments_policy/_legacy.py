"""Stable implementation layer retained during the package-boundary migration.

Public code should import from the domain modules in ``assistments_policy``.
This file preserves the validated numerical implementations while the entry
scripts migrate away from the historical all-in-one module.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm


def apply_paper_style() -> None:
    """Apply journal-style plotting defaults.

    Figures use a Times-like serif stack, 8--9 pt text, 300 dpi, and no
    top titles.  Axis labels, tick labels, legends, and annotations remain.
    """
    import matplotlib as mpl
    from matplotlib.axes import Axes

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "figure.titlesize": 8.5,
        "savefig.dpi": 300,
        "figure.dpi": 120,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
    })

    # Plotting defaults are applied only when scripts call this function explicitly.
    # The function intentionally does not monkey-patch matplotlib methods at import time.


try:
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression, LassoCV, LogisticRegressionCV, RidgeCV
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.model_selection import KFold, GroupKFold, GroupShuffleSplit, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
except Exception as exc:  # pragma: no cover
    raise RuntimeError("scikit-learn is required for the policy-learning modules") from exc

OUTCOME = "normalized_student_learning"
COMPLETION = "assignment_completed"
TREATMENT = "treatment"

MAIN_TUTORING_PAIRS = {
    "Answer Only vs. Hint": {"display": "Hint vs Answer Only", "family": "Hint", "cost": 1, "main": True},
    "Answer Only vs. Example": {"display": "Example vs Answer Only", "family": "Example", "cost": 2, "main": True},
    "Answer Only vs. Scaffolding": {"display": "Scaffolding vs Answer Only", "family": "Scaffolding", "cost": 3, "main": True},
    "Answer Only vs. Video Example": {"display": "Video Example vs Answer Only", "family": "Video Example", "cost": 4, "main": True},
    "Answer Only vs. Video Scaffolding": {"display": "Video Scaffolding vs Answer Only", "family": "Video Scaffolding", "cost": 5, "main": True},
    "Answer Only vs. Explanation": {"display": "Explanation vs Answer Only", "family": "Explanation", "cost": 2, "main": False},
}

SECONDARY_PAIRS = {
    "Text vs. Video": {"display": "Video vs Text", "family": "Video", "cost": 4, "main": False},
    "Non-Adaptive vs. Adaptive": {"display": "Adaptive vs Non-Adaptive", "family": "Adaptive", "cost": 6, "main": False},
    "Multiple Choice vs. Fill-In": {"display": "Fill-In vs Multiple Choice", "family": "Fill-In", "cost": 1, "main": False},
}

COVARIATE_GROUPS = {
    "student": [
        "student_prior_started_skill_builder_count",
        "student_prior_skill_builder_percent_completed",
        "student_prior_started_problem_set_count",
        "student_prior_problem_set_percent_completed",
        "student_prior_completed_problem_count",
        "student_prior_median_first_response_time",
        "student_prior_median_time_on_task",
        "student_prior_average_attempt_count",
        "student_prior_average_correctness",
        "no_student_prior_skill_builders",
        "no_student_prior_problem_sets",
        "no_student_prior_attempted_problems",
        "no_student_prior_completed_problems",
    ],
    "class": [
        "class_age_in_days",
        "class_student_count",
        "class_prior_started_skill_builder_count",
        "class_prior_skill_builder_percent_completed",
        "class_prior_started_problem_set_count",
        "class_prior_problem_set_percent_completed",
        "class_prior_completed_problem_count",
        "class_prior_median_first_response_time",
        "class_prior_median_time_on_task",
        "class_prior_average_attempt_count",
        "class_prior_average_correctness",
        "no_class_prior_skill_builders",
        "no_class_prior_problem_sets",
        "no_class_prior_attempted_problems",
        "no_class_prior_completed_problems",
    ],
    "teacher": ["teacher_account_age_in_days"],
    "school": ["opportunity_zone"],
}

CORE_BALANCE_COLUMNS = [
    "student_prior_average_correctness",
    "student_prior_completed_problem_count",
    "student_prior_average_attempt_count",
    "student_prior_median_time_on_task",
    "student_prior_median_first_response_time",
    "class_prior_average_correctness",
    "class_student_count",
    "teacher_account_age_in_days",
    "opportunity_zone",
]

HTE_MODERATORS = [
    "student_prior_average_correctness",
    "student_prior_completed_problem_count",
    "student_prior_average_attempt_count",
    "student_prior_median_time_on_task",
    "class_prior_average_correctness",
    "class_student_count",
    "teacher_account_age_in_days",
    "opportunity_zone",
]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_processed(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = ["experiment_id", "independent_measure_pair", "condition", "student_id", OUTCOME]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df["condition"] = pd.to_numeric(df["condition"], errors="coerce").astype("Int64")
    return df


def treatment_taxonomy_frame(pairs: Optional[Sequence[str]] = None) -> pd.DataFrame:
    rows = []
    mapping = {**MAIN_TUTORING_PAIRS, **SECONDARY_PAIRS}
    for pair_name, m in mapping.items():
        control, treatment = pair_name.split(" vs. ", 1)
        if pairs is not None and pair_name not in set(pairs):
            continue
        rows.append(
            {
                "research_question": m["display"],
                "independent_measure_pair": pair_name,
                "condition_name": pair_name,
                "control_condition": control,
                "treatment_condition": treatment,
                "treatment_family": m["family"],
                "support_type": "tutoring" if "Answer Only" in pair_name else "secondary_instructional_design",
                "cost_level": m["cost"],
                "included_main_analysis": bool(m["main"]),
                "reason_for_inclusion": "Richer tutoring-based academic support compared with answer-only baseline" if m["main"] else "Secondary mechanism or appendix analysis",
                "reason_for_exclusion": "" if m["main"] else "Not the primary high-cost tutoring vs answer-only estimand",
            }
        )
    return pd.DataFrame(rows)


def attach_taxonomy(df: pd.DataFrame, taxonomy: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    if taxonomy is None:
        taxonomy = treatment_taxonomy_frame()
    keep = [
        "independent_measure_pair",
        "research_question",
        "treatment_family",
        "support_type",
        "cost_level",
        "included_main_analysis",
    ]
    out = df.merge(taxonomy[keep], on="independent_measure_pair", how="left")
    return out


def _normalize_bool_series(s: pd.Series) -> pd.Series:
    """Parse boolean-like audit columns safely.

    Pandas ``astype(bool)`` treats non-empty strings such as ``"False"`` as
    True.  Direction-confirmation is load-bearing in this project, so audit
    flags are parsed explicitly.
    """
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").fillna(0).astype(int).astype(bool)
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def _default_direction_audit_path() -> Optional[Path]:
    candidates = [
        Path("outputs/taxonomy/condition_coding_validation_by_experiment_pair.csv"),
        Path("../outputs/taxonomy/condition_coding_validation_by_experiment_pair.csv"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def attach_direction_support(df: pd.DataFrame, audit_path: Optional[Path] = None) -> pd.DataFrame:
    """Attach public-metadata treatment-direction confirmation flags.

    The primary analysis treats experiment-pair records with public condition metadata
    support as the primary direction-confirmed sample.  Records requiring manual
    protocol confirmation remain available for expanded/exploratory sensitivity
    analyses but do not define the primary causal estimand.
    """
    path = Path(audit_path) if audit_path is not None else _default_direction_audit_path()
    out = df.copy()
    if path is None or not path.exists():
        out["direction_independently_supported"] = np.nan
        out["requires_manual_protocol_confirmation"] = np.nan
        return out
    audit = pd.read_csv(path)
    needed = ["experiment_id", "independent_measure_pair", "direction_independently_supported", "requires_manual_protocol_confirmation"]
    missing = [c for c in needed if c not in audit.columns]
    if missing:
        raise ValueError(f"Direction audit missing required columns: {missing}")
    audit = audit[needed].drop_duplicates().copy()
    audit["direction_independently_supported"] = _normalize_bool_series(audit["direction_independently_supported"])
    audit["requires_manual_protocol_confirmation"] = _normalize_bool_series(audit["requires_manual_protocol_confirmation"])
    out = out.merge(audit, on=["experiment_id", "independent_measure_pair"], how="left")
    out["direction_independently_supported"] = out["direction_independently_supported"].fillna(False).infer_objects(copy=False).astype(bool)
    out["requires_manual_protocol_confirmation"] = out["requires_manual_protocol_confirmation"].fillna(True).infer_objects(copy=False).astype(bool)
    return out


def main_analysis_sample(
    df: pd.DataFrame,
    include_explanation: bool = False,
    include_secondary: bool = False,
    primary_sample: str = "direction_confirmed",
    audit_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Return the analysis sample.

    By default, the workflow uses the primary direction-confirmed subset: eligible
    Answer-Only-versus-support experiment-pair records for which public
    condition metadata independently supports the treatment direction.  Pass
    ``primary_sample='expanded_recorded_direction'`` to recover the full 5,366-row
    recorded-direction reconstruction, or ``primary_sample='manual_confirmation_required'``
    for the exploratory subset that requires protocol confirmation.
    """
    pairs = [p for p, v in MAIN_TUTORING_PAIRS.items() if v["main"] or include_explanation]
    if include_secondary:
        pairs += list(SECONDARY_PAIRS.keys())
    out = df[df["independent_measure_pair"].isin(pairs)].copy()
    out = attach_taxonomy(out)
    out[TREATMENT] = out["condition"].astype(float)
    sample_key = str(primary_sample or "direction_confirmed").lower().strip()
    if sample_key in {"supported", "supported_only", "direction_confirmed", "independently_supported", "primary"}:
        marked = attach_direction_support(out, audit_path)
        if "direction_independently_supported" in marked.columns and marked["direction_independently_supported"].notna().any():
            out = marked.loc[marked["direction_independently_supported"]].copy()
            out["analysis_sample"] = "primary_direction_confirmed_supported_only"
        else:
            warnings.warn("Direction audit not found; returning expanded recorded-direction sample.")
            out = marked.copy()
            out["analysis_sample"] = "expanded_recorded_direction_no_audit_available"
    elif sample_key in {"manual", "manual_confirmation", "manual_confirmation_required", "protocol_confirmation_required"}:
        marked = attach_direction_support(out, audit_path)
        out = marked.loc[~marked["direction_independently_supported"].fillna(False)].copy()
        out["analysis_sample"] = "manual_confirmation_required_exploratory"
    elif sample_key in {"full", "full_recorded", "expanded", "expanded_recorded", "expanded_recorded_direction", "recorded_direction"}:
        out = attach_direction_support(out, audit_path)
        out["analysis_sample"] = "expanded_recorded_direction"
    else:
        raise ValueError(f"Unknown primary_sample={primary_sample!r}")
    out["row_id"] = np.arange(len(out))
    return out


def existing_columns(df: pd.DataFrame, cols: Iterable[str]) -> List[str]:
    return [c for c in cols if c in df.columns]


def all_covariates(df: pd.DataFrame, include_groups: Sequence[str] = ("student", "class", "teacher", "school")) -> List[str]:
    cols: List[str] = []
    for g in include_groups:
        cols.extend(COVARIATE_GROUPS.get(g, []))
    cols = existing_columns(df, cols)
    # Keep unique order.
    seen = set(); out=[]
    for c in cols:
        if c not in seen:
            out.append(c); seen.add(c)
    return out


def impute_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        x = pd.to_numeric(s, errors="coerce")
        med = x.median()
        if not np.isfinite(med):
            med = 0.0
        return x.fillna(med)
    return s.fillna("Missing").astype(str)


def make_ols_matrix(
    df: pd.DataFrame,
    covariates: Sequence[str] = (),
    fixed_effects: Sequence[str] = (),
    treatment_col: str = TREATMENT,
    interactions: Optional[Sequence[str]] = None,
    standardize_interactions: bool = True,
) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    if treatment_col in df.columns:
        X[treatment_col] = pd.to_numeric(df[treatment_col], errors="coerce").fillna(0.0).astype(float)

    for col in covariates:
        if col not in df.columns or col == treatment_col:
            continue
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            X[col] = impute_series(s).astype(float)
        else:
            d = pd.get_dummies(impute_series(s), prefix=col, drop_first=True, dtype=float)
            X = pd.concat([X, d], axis=1)

    for fe in fixed_effects:
        if fe in df.columns:
            d = pd.get_dummies(impute_series(df[fe]), prefix=fe, drop_first=True, dtype=float)
            X = pd.concat([X, d], axis=1)

    if interactions:
        for z in interactions:
            if z not in df.columns:
                continue
            if pd.api.types.is_numeric_dtype(df[z]):
                zz = impute_series(df[z]).astype(float)
                if standardize_interactions:
                    sd = zz.std(ddof=0)
                    zz = (zz - zz.mean()) / (sd if sd > 0 else 1.0)
                X[f"{z}_std"] = zz
                X[f"{treatment_col}_x_{z}"] = pd.to_numeric(df[treatment_col], errors="coerce").fillna(0.0) * zz
            else:
                d = pd.get_dummies(impute_series(df[z]), prefix=z, drop_first=True, dtype=float)
                for dc in d.columns:
                    X[dc] = d[dc]
                    X[f"{treatment_col}_x_{dc}"] = pd.to_numeric(df[treatment_col], errors="coerce").fillna(0.0) * d[dc]
    X = X.astype(float)
    return sm.add_constant(X, has_constant="add")


def fit_ols(
    df: pd.DataFrame,
    outcome: str = OUTCOME,
    covariates: Sequence[str] = (),
    fixed_effects: Sequence[str] = (),
    treatment_col: str = TREATMENT,
    robust: Optional[str] = None,
    cluster_col: Optional[str] = None,
    interactions: Optional[Sequence[str]] = None,
):
    y = pd.to_numeric(df[outcome], errors="coerce")
    keep = y.notna() & pd.to_numeric(df[treatment_col], errors="coerce").notna()
    d = df.loc[keep].copy()
    y = y.loc[keep].astype(float)
    X = make_ols_matrix(d, covariates, fixed_effects, treatment_col, interactions)
    model = sm.OLS(y, X)
    if robust == "HC3":
        return model.fit(cov_type="HC3")
    if robust == "cluster" and cluster_col and cluster_col in d.columns:
        return model.fit(cov_type="cluster", cov_kwds={"groups": d[cluster_col].astype(str)})
    return model.fit()


def effect_row_from_model(model, term: str = TREATMENT) -> Dict[str, float]:
    if term not in model.params.index:
        return {"coef": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan}
    ci = model.conf_int().loc[term]
    return {
        "coef": float(model.params[term]),
        "se": float(model.bse[term]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "p_value": float(model.pvalues[term]),
    }


def cohen_d(y0: pd.Series, y1: pd.Series) -> float:
    y0 = pd.to_numeric(y0, errors="coerce").dropna(); y1 = pd.to_numeric(y1, errors="coerce").dropna()
    n0, n1 = len(y0), len(y1)
    if n0 < 2 or n1 < 2:
        return np.nan
    pv = ((n0-1)*y0.var(ddof=1) + (n1-1)*y1.var(ddof=1))/(n0+n1-2)
    return float((y1.mean()-y0.mean())/math.sqrt(pv)) if pv > 0 else np.nan


def experiment_propensity(df: pd.DataFrame) -> pd.Series:
    keys = ["experiment_id", "independent_measure_pair"]
    e = df.groupby(keys)[TREATMENT].transform("mean").clip(0.02, 0.98)
    return e.astype(float)


def raw_ate(df: pd.DataFrame, outcome: str = OUTCOME) -> Dict[str, float]:
    """Raw difference-in-means ATE with Welch standard error and p-value."""
    d = df[[outcome, TREATMENT]].dropna()
    y1 = pd.to_numeric(d.loc[d[TREATMENT] == 1, outcome], errors="coerce").dropna()
    y0 = pd.to_numeric(d.loc[d[TREATMENT] == 0, outcome], errors="coerce").dropna()
    diff = float(y1.mean() - y0.mean()) if len(y1) and len(y0) else np.nan
    se = math.sqrt(y1.var(ddof=1)/len(y1) + y0.var(ddof=1)/len(y0)) if len(y1)>1 and len(y0)>1 else np.nan
    p_val = np.nan
    if np.isfinite(se) and se > 0 and len(y1) > 1 and len(y0) > 1:
        v1 = y1.var(ddof=1) / len(y1); v0 = y0.var(ddof=1) / len(y0)
        df_welch = (v1 + v0)**2 / ((v1**2)/(len(y1)-1) + (v0**2)/(len(y0)-1)) if (v1 > 0 or v0 > 0) else np.nan
        try:
            from scipy import stats
            p_val = float(2 * stats.t.sf(abs(diff / se), df_welch))
        except Exception:
            # Normal fallback keeps the CSV populated if scipy is unavailable.
            p_val = float(math.erfc(abs(diff / se) / math.sqrt(2)))
    return {"coef": diff, "se": se, "ci_low": diff - 1.96*se, "ci_high": diff + 1.96*se, "p_value": p_val, "cohen_d": cohen_d(y0, y1), "n": len(d)}


def fit_meta_random_effects(per_exp: pd.DataFrame, effect_col="effect", se_col="se") -> Dict[str, float]:
    d = per_exp[[effect_col, se_col]].replace([np.inf, -np.inf], np.nan).dropna()
    d = d[d[se_col] > 0]
    if len(d) == 0:
        return {"coef": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "tau2": np.nan, "k": 0}
    yi = d[effect_col].to_numpy(float); vi = d[se_col].to_numpy(float)**2
    wi = 1 / vi
    fixed = np.sum(wi * yi) / np.sum(wi)
    Q = np.sum(wi * (yi - fixed)**2)
    c = np.sum(wi) - np.sum(wi**2) / np.sum(wi)
    tau2 = max(0.0, (Q - (len(yi)-1)) / c) if c > 0 else 0.0
    wre = 1 / (vi + tau2)
    mu = np.sum(wre * yi) / np.sum(wre)
    se = math.sqrt(1 / np.sum(wre))
    return {"coef": float(mu), "se": float(se), "ci_low": float(mu-1.96*se), "ci_high": float(mu+1.96*se), "tau2": float(tau2), "k": int(len(yi))}


def base_feature_columns(df: pd.DataFrame) -> List[str]:
    cols = all_covariates(df, ("student", "class", "teacher", "school"))
    # Avoid all missing/non-informative columns.
    return [c for c in cols if c in df.columns and df[c].nunique(dropna=True) > 1]


def encode_features(df: pd.DataFrame, feature_cols: Sequence[str]):
    num_cols = [c for c in feature_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_cols if c in df.columns and c not in num_cols]
    try:
        onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # older sklearn
        onehot = OneHotEncoder(handle_unknown="ignore", sparse=False)
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Missing")), ("onehot", onehot)]), cat_cols),
        ],
        remainder="drop",
    )
    return pre


def get_feature_names(preprocessor, feature_cols: Sequence[str]) -> List[str]:
    names = []
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return list(feature_cols)


def default_regressor(kind: str = "rf", random_state: int = 123, fast: bool = True):
    if kind == "linear":
        return Pipeline([("reg", RidgeCV(alphas=[0.1, 1.0, 10.0]))])
    if kind == "lasso":
        return Pipeline([("reg", LassoCV(cv=3, random_state=random_state, alphas=100, max_iter=5000))])
    if kind == "xgb":
        try:
            from xgboost import XGBRegressor
            return XGBRegressor(
                n_estimators=40 if fast else 300,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="reg:squarederror",
                random_state=random_state,
                n_jobs=2,
            )
        except Exception:
            return RandomForestRegressor(n_estimators=20 if fast else 300, min_samples_leaf=30, random_state=random_state, n_jobs=2)
    if kind == "lgbm":
        try:
            from lightgbm import LGBMRegressor
            return LGBMRegressor(n_estimators=20 if fast else 400, learning_rate=0.05, num_leaves=31, random_state=random_state, n_jobs=2, verbose=-1)
        except Exception:
            return RandomForestRegressor(n_estimators=20 if fast else 300, min_samples_leaf=30, random_state=random_state, n_jobs=2)
    return RandomForestRegressor(n_estimators=20 if fast else 300, min_samples_leaf=30, max_features="sqrt", random_state=random_state, n_jobs=2)


def crossfit_nuisance(
    df: pd.DataFrame,
    outcome: str,
    features: Sequence[str],
    model_kind: str = "rf",
    n_splits: int = 5,
    random_state: int = 123,
    fast: bool = True,
    group_col: Optional[str] = "student_id",
) -> Dict[str, np.ndarray]:
    d = df.dropna(subset=[outcome, TREATMENT]).copy()
    W = d[TREATMENT].to_numpy(float); Y = d[outcome].to_numpy(float)
    e = np.zeros(len(d)); m0 = np.zeros(len(d)); m1 = np.zeros(len(d))
    # Main specification uses grouped cross-fitting so that repeated student rows
    # cannot appear in both nuisance-training and nuisance-evaluation folds.
    # For robustness, callers may pass group_col="experiment_id" or None.
    # Use the requested number of folds whenever the grouping variable supports it.
    # Earlier versions scaled folds down by sample size; this is now avoided so the
    # metadata and manuscript wording can truthfully report the requested grouped
    # cross-fitting design.
    if group_col and group_col in d.columns:
        n_groups = int(d[group_col].nunique(dropna=True))
    else:
        n_groups = len(d)
    nfold = max(2, min(int(n_splits), n_groups, len(d)))
    if group_col and group_col in d.columns and d[group_col].nunique(dropna=True) >= nfold:
        splitter = GroupKFold(n_splits=nfold)
        split_iter = splitter.split(d, groups=d[group_col].fillna("Missing").astype(str))
    else:
        splitter = KFold(n_splits=nfold, shuffle=True, random_state=random_state)
        split_iter = splitter.split(d)
    for tr, te in split_iter:
        train, test = d.iloc[tr], d.iloc[te]
        # Propensity: experiment-pair specific for randomized trials; fallback classifier not needed.
        e_map = train.groupby(["experiment_id", "independent_measure_pair"])[TREATMENT].mean()
        e_te = test.set_index(["experiment_id", "independent_measure_pair"]).index.map(e_map).to_numpy(dtype=float)
        e_te = np.where(np.isfinite(e_te), e_te, train[TREATMENT].mean())
        e[te] = np.clip(e_te, 0.02, 0.98)
        for val, store in [(0, m0), (1, m1)]:
            train_v = train[train[TREATMENT] == val]
            if len(train_v) < 20:
                store[te] = train[outcome].mean()
                continue
            pre = encode_features(train_v, features)
            reg = default_regressor(model_kind, random_state=random_state, fast=fast)
            pipe = Pipeline([("pre", pre), ("reg", reg)])
            pipe.fit(train_v[list(features)], train_v[outcome])
            store[te] = pipe.predict(test[list(features)])
    return {"index": d.index.to_numpy(), "Y": Y, "W": W, "e": e, "m0": m0, "m1": m1, "tau_dr_score": m1 - m0 + W*(Y-m1)/e - (1-W)*(Y-m0)/(1-e), "nfold_used": nfold}


def fit_nuisance_on_train_predict(
    train: pd.DataFrame,
    target: pd.DataFrame,
    outcome: str,
    features: Sequence[str],
    model_kind: str = "rf",
    random_state: int = 123,
    fast: bool = True,
) -> Dict[str, np.ndarray]:
    """Fit nuisance functions only on a training split and predict on target rows.

    This supports strict train / policy-learning / evaluation designs where no
    outcome from the policy or evaluation split is used to train CATE or nuisance
    models.  Propensities are estimated from randomized experiment-pair cells in
    the training split, with conservative fallback to target-cell means if a cell
    is absent from train.
    """
    tr = train.dropna(subset=[outcome, TREATMENT]).copy()
    te = target.dropna(subset=[outcome, TREATMENT]).copy()
    if tr.empty or te.empty:
        return {"index": np.array([], dtype=int), "Y": np.array([]), "W": np.array([]), "e": np.array([]), "m0": np.array([]), "m1": np.array([]), "tau_dr_score": np.array([])}
    W = te[TREATMENT].to_numpy(float); Y = te[outcome].to_numpy(float)
    e_map = tr.groupby(["experiment_id", "independent_measure_pair"])[TREATMENT].mean()
    e_te = te.set_index(["experiment_id", "independent_measure_pair"]).index.map(e_map).to_numpy(dtype=float)
    # Fallback: if a held-out pair is not represented in train, use the target
    # randomized cell share, then global train share. This does not use outcomes.
    if np.isnan(e_te).any():
        fallback_map = te.groupby(["experiment_id", "independent_measure_pair"])[TREATMENT].mean()
        e_fb = te.set_index(["experiment_id", "independent_measure_pair"]).index.map(fallback_map).to_numpy(dtype=float)
        e_te = np.where(np.isfinite(e_te), e_te, e_fb)
    e = np.clip(np.where(np.isfinite(e_te), e_te, tr[TREATMENT].mean()), 0.02, 0.98)
    stores = []
    for val in [0, 1]:
        sub = tr[tr[TREATMENT] == val]
        if len(sub) < 20:
            stores.append(np.full(len(te), tr[outcome].mean(), dtype=float))
            continue
        pre = encode_features(sub, features)
        reg = default_regressor(model_kind, random_state=random_state, fast=fast)
        pipe = Pipeline([("pre", pre), ("reg", reg)])
        pipe.fit(sub[list(features)], sub[outcome])
        stores.append(pipe.predict(te[list(features)]))
    m0, m1 = stores[0], stores[1]
    tau_dr = m1 - m0 + W*(Y-m1)/e - (1-W)*(Y-m0)/(1-e)
    return {"index": te.index.to_numpy(), "Y": Y, "W": W, "e": e, "m0": m0, "m1": m1, "tau_dr_score": tau_dr, "training_scope": "train_split_only"}


def train_predict_cate(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: Sequence[str],
    outcome: str = OUTCOME,
    method: str = "dr_rf",
    random_state: int = 123,
    fast: bool = True,
) -> np.ndarray:
    train = train.dropna(subset=[outcome, TREATMENT]).copy()
    test = test.copy()
    if method in ["s_rf", "s_xgb"]:
        kind = "xgb" if method.endswith("xgb") else "rf"
        cols = list(features) + [TREATMENT]
        pre = encode_features(train, cols)
        reg = default_regressor(kind, random_state=random_state, fast=fast)
        pipe = Pipeline([("pre", pre), ("reg", reg)])
        pipe.fit(train[cols], train[outcome])
        x1 = test[cols].copy(); x1[TREATMENT] = 1
        x0 = test[cols].copy(); x0[TREATMENT] = 0
        return pipe.predict(x1) - pipe.predict(x0)
    if method in ["t_rf", "t_xgb"]:
        kind = "xgb" if method.endswith("xgb") else "rf"
        preds = []
        for val in [0, 1]:
            sub = train[train[TREATMENT] == val]
            pre = encode_features(sub, features)
            reg = default_regressor(kind, random_state=random_state, fast=fast)
            pipe = Pipeline([("pre", pre), ("reg", reg)])
            pipe.fit(sub[list(features)], sub[outcome])
            preds.append(pipe.predict(test[list(features)]))
        return preds[1] - preds[0]
    if method == "x_learner":
        # Impute individual treatment effects with T-models, then model each side and mix by propensity.
        tau_t = train_predict_cate(train, train, features, outcome, "t_rf", random_state, fast)
        tr = train.copy(); tr["tau_t_base"] = tau_t
        treated = tr[tr[TREATMENT] == 1].copy(); control = tr[tr[TREATMENT] == 0].copy()
        # mu0/mu1 predictions from T-learner to compute imputed effects.
        # Simpler robust implementation: fit on transformed outcome signs.
        treated["d"] = treated[outcome] - (treated[outcome].mean() - np.nanmean(tau_t))
        control["d"] = (control[outcome].mean() + np.nanmean(tau_t)) - control[outcome]
        preds=[]
        for sub in [control, treated]:
            pre = encode_features(sub, features); reg = default_regressor("rf", random_state, fast)
            pipe = Pipeline([("pre", pre), ("reg", reg)]); pipe.fit(sub[list(features)], sub["d"])
            preds.append(pipe.predict(test[list(features)]))
        e = train[TREATMENT].mean()
        return e*preds[0] + (1-e)*preds[1]
    if method == "r_learner":
        nuis = crossfit_nuisance(train, outcome, features, model_kind="rf", n_splits=5, random_state=random_state, fast=fast)
        tr = train.loc[nuis["index"]].copy()
        y_res = nuis["Y"] - (nuis["m1"]*nuis["e"] + nuis["m0"]*(1-nuis["e"]))
        w_res = nuis["W"] - nuis["e"]
        pseudo = np.divide(y_res, w_res, out=np.zeros_like(y_res), where=np.abs(w_res)>1e-3)
        weights = np.clip(w_res**2, 1e-4, None)
        pre = encode_features(tr, features); reg = default_regressor("rf", random_state, fast)
        pipe = Pipeline([("pre", pre), ("reg", reg)])
        try:
            pipe.fit(tr[list(features)], pseudo, reg__sample_weight=weights)
        except TypeError:
            pipe.fit(tr[list(features)], pseudo)
        return pipe.predict(test[list(features)])
    if method == "lasso_interactions":
        cols = list(features)
        pre = encode_features(train, cols)
        Xt = pre.fit_transform(train[cols])
        Xte = pre.transform(test[cols])
        W = train[TREATMENT].to_numpy(float)[:, None]
        X_aug = np.concatenate([Xt, W, Xt*W], axis=1)
        model = LassoCV(cv=3, alphas=100, random_state=random_state, max_iter=5000).fit(X_aug, train[outcome])
        X1 = np.concatenate([Xte, np.ones((len(test),1)), Xte*np.ones((len(test),1))], axis=1)
        X0 = np.concatenate([Xte, np.zeros((len(test),1)), Xte*np.zeros((len(test),1))], axis=1)
        return model.predict(X1)-model.predict(X0)
    if method in ["dr_score_forest", "dr_score_forest"]:
        # This is not an honest generalized random forest. It is an orthogonal
        # random-forest surrogate trained on DR pseudo-outcomes; the old method
        # name is retained only as a backward-compatible alias.
        nuis = crossfit_nuisance(train, outcome, features, model_kind="rf", n_splits=5, random_state=random_state, fast=fast)
        tr = train.loc[nuis["index"]].copy()
        pseudo = nuis["tau_dr_score"]
        pre = encode_features(tr, features); reg = RandomForestRegressor(n_estimators=25 if fast else 500, min_samples_leaf=30, max_features="sqrt", random_state=random_state, n_jobs=2)
        pipe = Pipeline([("pre", pre), ("reg", reg)]); pipe.fit(tr[list(features)], pseudo)
        return pipe.predict(test[list(features)])
    # default: DR learner final stage.
    kind = "xgb" if method == "dr_xgb" else "rf"
    nuis = crossfit_nuisance(train, outcome, features, model_kind=kind, n_splits=5, random_state=random_state, fast=fast)
    tr = train.loc[nuis["index"]].copy()
    pre = encode_features(tr, features); reg = default_regressor(kind, random_state, fast)
    pipe = Pipeline([("pre", pre), ("reg", reg)])
    pipe.fit(tr[list(features)], nuis["tau_dr_score"])
    return pipe.predict(test[list(features)])


def policy_ipw_value(df: pd.DataFrame, assign: np.ndarray, outcome: str = OUTCOME) -> Dict[str, float]:
    keep_mask = df[[outcome, TREATMENT]].notna().all(axis=1)
    d = df.loc[keep_mask].copy()
    assign_arr = np.asarray(assign, dtype=float)
    if len(assign_arr) == len(df):
        a = pd.Series(assign_arr, index=df.index).reindex(d.index).to_numpy(float)
    else:
        a = assign_arr[:len(d)]
    W = d[TREATMENT].to_numpy(float); Y = d[outcome].to_numpy(float)
    e = experiment_propensity(d).to_numpy(float)
    val = np.mean(a * W * Y / e + (1 - a) * (1 - W) * Y / (1 - e))
    treat_all = np.mean(W * Y / e)
    treat_none = np.mean((1 - W) * Y / (1 - e))
    return {"policy_value": float(val), "incremental_gain_vs_none": float(val - treat_none), "treat_all_value": float(treat_all), "treat_none_value": float(treat_none), "treatment_share": float(np.mean(a)), "estimator": "IPW"}


def select_top_k(scores: np.ndarray, k: float) -> np.ndarray:
    n = len(scores)
    m = int(round(k*n)) if k <= 1 else int(k)
    m = max(0, min(n, m))
    out = np.zeros(n, dtype=int)
    if m > 0:
        idx = np.lexsort((np.arange(len(scores)), -np.asarray(scores)))[:m]
        out[idx] = 1
    return out


def decile_labels(values: pd.Series, q: int = 10) -> pd.Series:
    try:
        return pd.qcut(values.rank(method="first"), q=q, labels=False) + 1
    except Exception:
        return pd.Series(np.ones(len(values), dtype=int), index=values.index)


def make_group_folds(df: pd.DataFrame, group_col: str = "student_id", n_splits: int = 5, seed: int = 123):
    """Return leakage-resistant cross-fitting splits.

    The main estimator groups by student_id, because the same student can
    participate in multiple experimental rows. Passing group_col="experiment_id"
    gives the stronger experiment-level robustness split.
    """
    if group_col and group_col in df.columns and df[group_col].nunique(dropna=True) >= n_splits:
        splitter = GroupKFold(n_splits=n_splits)
        return list(splitter.split(df, groups=df[group_col].fillna("Missing").astype(str)))
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(df))


def policy_family_budget(policy: str) -> Tuple[str, float]:
    """Parse policy names into comparable family and budget columns."""
    import re
    policy = str(policy)
    m = re.search(r"_(\d+)pct$", policy)
    budget = float(m.group(1))/100.0 if m else (1.0 if policy == "treat_all" else 0.0)
    family = re.sub(r"_\d+pct$", "", policy)
    return family, budget


def group_three_way_split(df: pd.DataFrame, group_col: str = "student_id", seed: int = 123,
                          train_frac: float = 0.50, policy_frac: float = 0.25) -> pd.Series:
    """Create train / policy-learning / evaluation splits at the group level."""
    rng = np.random.default_rng(seed)
    if group_col in df.columns:
        groups = pd.Series(df[group_col].fillna("Missing").astype(str).unique())
        shuffled = groups.sample(frac=1, random_state=seed).to_numpy()
        n = len(shuffled)
        n_train = int(round(train_frac*n)); n_policy = int(round(policy_frac*n))
        g_train = set(shuffled[:n_train]); g_policy = set(shuffled[n_train:n_train+n_policy])
        labels = df[group_col].fillna("Missing").astype(str).map(lambda g: "train" if g in g_train else ("policy" if g in g_policy else "evaluation"))
        return labels.astype(str)
    u = rng.random(len(df))
    return pd.Series(np.where(u < train_frac, "train", np.where(u < train_frac + policy_frac, "policy", "evaluation")), index=df.index)


def policy_aipw_score_frame(df: pd.DataFrame, assign: np.ndarray, nuisance: Optional[Dict[str, np.ndarray]] = None,
                            outcome: str = OUTCOME, cluster_col: str = "student_id") -> pd.DataFrame:
    """Return row-level AIPW/IPW scores for a binary assignment policy.

    The mean of policy_score is the policy value. The mean of
    policy_score - treat_none_score is the incremental gain versus treat-none.
    Keeping row-level scores allows paired cluster bootstraps for policy
    differences, which is the estimand reviewers usually ask for.
    """
    keep_mask = df[[outcome, TREATMENT]].notna().all(axis=1)
    d = df.loc[keep_mask].copy()
    assign_arr = np.asarray(assign, dtype=float)
    if len(assign_arr) == len(df):
        a = pd.Series(assign_arr, index=df.index).reindex(d.index).to_numpy(float)
    else:
        a = assign_arr[:len(d)]
    W = d[TREATMENT].to_numpy(float); Y = d[outcome].to_numpy(float)
    e = experiment_propensity(d).to_numpy(float)
    if nuisance is not None:
        ndf = pd.DataFrame({"orig_index": nuisance["index"], "e": nuisance["e"], "m0": nuisance["m0"], "m1": nuisance["m1"]}).set_index("orig_index")
        aligned = ndf.reindex(d.index)
        e = aligned["e"].fillna(pd.Series(e, index=d.index)).to_numpy(float).clip(0.02, 0.98)
        m0 = aligned["m0"].fillna(d.loc[d[TREATMENT] == 0, outcome].mean()).to_numpy(float)
        m1 = aligned["m1"].fillna(d.loc[d[TREATMENT] == 1, outcome].mean()).to_numpy(float)
        # Works for deterministic policies (0/1) and stochastic policies
        # represented by assignment probabilities a in [0, 1].
        policy_score = a*m1 + (1-a)*m0 + a*(W == 1)*(Y-m1)/e + (1-a)*(W == 0)*(Y-m0)/(1-e)
        treat_all_score = m1 + (W == 1)*(Y-m1)/e
        treat_none_score = m0 + (W == 0)*(Y-m0)/(1-e)
        estimator = "AIPW"
    else:
        policy_score = a*W*Y/e + (1-a)*(1-W)*Y/(1-e)
        treat_all_score = W*Y/e
        treat_none_score = (1-W)*Y/(1-e)
        estimator = "IPW"
    out = pd.DataFrame({
        "orig_index": d.index,
        "row_id": d["row_id"].to_numpy() if "row_id" in d.columns else d.index.to_numpy(),
        "cluster": d[cluster_col].fillna("Missing").astype(str).to_numpy() if cluster_col in d.columns else d.index.astype(str).to_numpy(),
        "policy_score": policy_score,
        "treat_all_score": treat_all_score,
        "treat_none_score": treat_none_score,
        "incremental_score_vs_none": policy_score - treat_none_score,
        "assignment": a,
        "estimator": estimator,
    })
    return out


def cluster_bootstrap_mean_ci(score_df: pd.DataFrame, score_col: str, cluster_col: str = "cluster",
                              n_boot: int = 200, seed: int = 123,
                              zero_tol: float = 1e-12) -> Dict[str, float]:
    """Cluster bootstrap CI for a row-level mean score or score difference.

    Near-exact zero estimates can occur when two policy labels assign the same
    evaluation rows.  In that case the bootstrap distribution may have
    machine-precision variance, making a normal-approximation p-value look
    spuriously significant.  Treat estimates inside ``zero_tol`` as an exact
    null difference and return a degenerate null interval.
    """
    if n_boot <= 0 or score_df.empty:
        return {"boot_se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan, "n_boot": 0}
    rng = np.random.default_rng(seed)
    tmp = score_df[[cluster_col, score_col]].replace([np.inf, -np.inf], np.nan).dropna()
    if tmp.empty:
        return {"boot_se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan, "n_boot": 0}
    est = float(tmp[score_col].mean())
    if np.isfinite(est) and abs(est) < zero_tol:
        return {"boot_se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0, "n_boot": int(n_boot)}
    agg = tmp.groupby(cluster_col)[score_col].agg(['sum', 'count']).reset_index()
    sums = agg['sum'].to_numpy(float); counts = agg['count'].to_numpy(float)
    n_clusters = len(agg)
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        vals[b] = sums[idx].sum() / max(counts[idx].sum(), 1.0)
    se = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else np.nan
    p = float(math.erfc(abs(est / se) / math.sqrt(2))) if np.isfinite(se) and se > zero_tol else np.nan
    return {"boot_se": se, "ci_low": float(np.nanpercentile(vals, 2.5)), "ci_high": float(np.nanpercentile(vals, 97.5)), "p_value": p, "n_boot": int(np.isfinite(vals).sum())}


def policy_aipw_value(df: pd.DataFrame, assign: np.ndarray, nuisance: Optional[Dict[str, np.ndarray]] = None, outcome: str = OUTCOME) -> Dict[str, float]:
    """Doubly robust / AIPW value for a binary treatment policy.

    If nuisance is omitted, falls back to randomized-trial IPW. If nuisance is
    supplied by crossfit_nuisance, it uses row-index-aligned m0/m1/e.
    """
    keep_mask = df[[outcome, TREATMENT]].notna().all(axis=1)
    d = df.loc[keep_mask].copy()
    assign_arr = np.asarray(assign, dtype=float)
    if len(assign_arr) == len(df):
        a = pd.Series(assign_arr, index=df.index).reindex(d.index).to_numpy(float)
    else:
        a = assign_arr[:len(d)]
    W = d[TREATMENT].to_numpy(float); Y = d[outcome].to_numpy(float)
    e = experiment_propensity(d).to_numpy(float)
    if nuisance is not None:
        ndf = pd.DataFrame({"orig_index": nuisance["index"], "e": nuisance["e"], "m0": nuisance["m0"], "m1": nuisance["m1"]}).set_index("orig_index")
        aligned = ndf.reindex(d.index)
        if aligned[["e","m0","m1"]].isna().any().any():
            # Conservative fallback for rows not present in nuisance arrays.
            aligned["e"] = aligned["e"].fillna(pd.Series(e, index=d.index))
            aligned["m0"] = aligned["m0"].fillna(d.loc[d[TREATMENT]==0, outcome].mean())
            aligned["m1"] = aligned["m1"].fillna(d.loc[d[TREATMENT]==1, outcome].mean())
        e = aligned["e"].to_numpy(float).clip(0.02,0.98)
        m0 = aligned["m0"].to_numpy(float); m1 = aligned["m1"].to_numpy(float)
        mu_pi = a*m1 + (1-a)*m0
        aug = a * (W == 1) * (Y-m1)/e + (1-a) * (W == 0) * (Y-m0)/(1-e)
        val = float(np.mean(mu_pi + aug))
        all_val = float(np.mean(m1 + (W == 1)*(Y-m1)/e))
        none_val = float(np.mean(m0 + (W == 0)*(Y-m0)/(1-e)))
        estimator = "AIPW"
    else:
        val = float(np.mean(a * W * Y / e + (1 - a) * (1 - W) * Y / (1 - e)))
        all_val = float(np.mean(W * Y / e)); none_val = float(np.mean((1-W)*Y/(1-e)))
        estimator = "IPW"
    return {"policy_value": val, "incremental_gain_vs_none": val - none_val, "treat_all_value": all_val, "treat_none_value": none_val, "treatment_share": float(np.mean(a)), "estimator": estimator}


def bootstrap_policy_value_ci(df: pd.DataFrame, assign: np.ndarray, nuisance: Optional[Dict[str, np.ndarray]] = None,
                              outcome: str = OUTCOME, cluster_col: str = "student_id", n_boot: int = 200, seed: int = 123) -> Dict[str, float]:
    """Fast cluster bootstrap confidence interval for an AIPW/IPW policy value.

    The bootstrap resamples clusters and averages precomputed row-level value
    scores, avoiding a full re-evaluation loop for every bootstrap draw.
    """
    rng = np.random.default_rng(seed)
    if n_boot <= 0 or cluster_col not in df.columns:
        return {"boot_se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_boot": 0, "cluster_col": cluster_col}
    keep_mask = df[[outcome, TREATMENT]].notna().all(axis=1)
    d = df.loc[keep_mask].copy()
    assign_arr = np.asarray(assign, dtype=float)
    if len(assign_arr) == len(df):
        a = pd.Series(assign_arr, index=df.index).reindex(d.index).to_numpy(float)
    else:
        a = assign_arr[:len(d)]
    W = d[TREATMENT].to_numpy(float); Y = d[outcome].to_numpy(float)
    if nuisance is not None:
        ndf = pd.DataFrame({"orig_index": nuisance["index"], "e": nuisance["e"], "m0": nuisance["m0"], "m1": nuisance["m1"]}).set_index("orig_index")
        aligned = ndf.reindex(d.index)
        e = aligned["e"].fillna(pd.Series(experiment_propensity(d).to_numpy(float), index=d.index)).to_numpy(float).clip(0.02,0.98)
        m0 = aligned["m0"].fillna(d.loc[d[TREATMENT]==0, outcome].mean()).to_numpy(float)
        m1 = aligned["m1"].fillna(d.loc[d[TREATMENT]==1, outcome].mean()).to_numpy(float)
        mu_pi = a*m1 + (1-a)*m0
        scores = mu_pi + a * (W == 1) * (Y-m1)/e + (1-a) * (W == 0) * (Y-m0)/(1-e)
    else:
        e = experiment_propensity(d).to_numpy(float)
        scores = a * W * Y / e + (1 - a) * (1 - W) * Y / (1 - e)
    cl = d[cluster_col].fillna("Missing").astype(str).to_numpy()
    tmp = pd.DataFrame({"cluster": cl, "score": scores})
    agg = tmp.groupby("cluster")["score"].agg(['sum','count']).reset_index()
    sums = agg['sum'].to_numpy(float); counts = agg['count'].to_numpy(float); n_clusters = len(agg)
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        vals[b] = sums[idx].sum() / max(counts[idx].sum(), 1.0)
    return {"boot_se": float(np.nanstd(vals, ddof=1)), "ci_low": float(np.nanpercentile(vals,2.5)), "ci_high": float(np.nanpercentile(vals,97.5)), "n_boot": int(np.isfinite(vals).sum()), "cluster_col": cluster_col}


def plot_forest(df: pd.DataFrame, label_col: str, coef_col: str, low_col: str, high_col: str, out: Path, title: str) -> None:
    ensure_dir(out.parent)
    d = df.copy().reset_index(drop=True)
    y = np.arange(len(d))
    plt.figure(figsize=(9, max(4, 0.42*len(d)+1.8)))
    plt.axvline(0, linestyle="--", linewidth=1)
    plt.errorbar(d[coef_col], y, xerr=[d[coef_col]-d[low_col], d[high_col]-d[coef_col]], fmt="o", capsize=3)
    plt.yticks(y, d[label_col])
    plt.xlabel("Estimated treatment effect")
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()


def plot_line(df: pd.DataFrame, x: str, y: str, out: Path, title: str, hue: Optional[str] = None, xlabel: Optional[str]=None, ylabel: Optional[str]=None) -> None:
    ensure_dir(out.parent)
    plt.figure(figsize=(8,5))
    if hue and hue in df.columns:
        for name, g in df.groupby(hue):
            g = g.sort_values(x)
            plt.plot(g[x], g[y], marker="o", label=str(name))
        plt.legend()
    else:
        d = df.sort_values(x)
        plt.plot(d[x], d[y], marker="o")
    plt.xlabel(xlabel or x); plt.ylabel(ylabel or y)
    plt.tight_layout(); plt.savefig(out, dpi=300); plt.close()


def plot_bar(df: pd.DataFrame, x: str, y: str, out: Path, title: str, rotation: int = 45) -> None:
    ensure_dir(out.parent)
    plt.figure(figsize=(9,5))
    plt.bar(df[x].astype(str), df[y])
    plt.xticks(rotation=rotation, ha="right")
    plt.ylabel(y)
    plt.tight_layout(); plt.savefig(out, dpi=300); plt.close()


def read_cate_predictions(path: Path, df: pd.DataFrame, preferred: str = "cate_dr_rf") -> pd.DataFrame:
    pred = pd.read_csv(path)
    if "row_id" in df.columns and "row_id" in pred.columns:
        # Keep original analysis columns from df; attach only prediction columns and validation scores.
        attach_cols = [c for c in pred.columns if c == "row_id" or c.startswith("cate_") or c.endswith("_score_for_validation") or c == "dr_score_for_validation"]
        out = df.merge(pred[attach_cols], on="row_id", how="left")
    else:
        out = df.copy()
        for c in pred.columns:
            out[c] = pred[c].values[:len(out)]
    if preferred not in out.columns:
        cate_cols = [c for c in out.columns if c.startswith("cate_")]
        if not cate_cols:
            raise ValueError("No CATE columns found.")
        out[preferred] = out[cate_cols[0]]
    return out
