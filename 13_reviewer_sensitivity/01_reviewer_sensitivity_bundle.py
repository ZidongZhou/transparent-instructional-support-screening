#!/usr/bin/env python3
"""Reviewer-facing supplementary robustness analyses.

This script provides reviewer-facing robustness analyses. Formal runs use
submission-grade repetition counts; fast runs retain reduced counts for software checks.
It uses the strict train/policy/evaluation data set produced by
07_policy_learning/01_policy_baselines.py and adds diagnostics requested by
reviewers: treatment-direction stress tests, supported-only refit sensitivity,
AIPW GATES, refit-each-permutation and repeated-split stability, completion/cost
utility, and transparent-rule competitiveness.
"""
from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from policy_learning.common import (
    OUTCOME, COMPLETION, TREATMENT,
    ensure_dir, load_processed, main_analysis_sample, raw_ate, fit_ols, effect_row_from_model, base_feature_columns,
    train_predict_cate, fit_nuisance_on_train_predict, policy_aipw_value,
    policy_aipw_score_frame, cluster_bootstrap_mean_ci, select_top_k, group_three_way_split,
    apply_paper_style, encode_features, experiment_propensity,
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline


def _load_analysis_data(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    if "treatment" not in d.columns and "condition" in d.columns:
        d["treatment"] = pd.to_numeric(d["condition"], errors="coerce")
    if "row_id" not in d.columns:
        d["row_id"] = np.arange(len(d))
    return d


def _experiment_pair_col(d: pd.DataFrame) -> pd.Series:
    return d["experiment_id"].astype(str) + "|" + d["independent_measure_pair"].astype(str)


def _fe_effect(d: pd.DataFrame, outcome: str = OUTCOME) -> Dict[str, float]:
    tmp = d.copy()
    tmp["experiment_pair"] = _experiment_pair_col(tmp)
    try:
        m = fit_ols(tmp, outcome=outcome, covariates=[], fixed_effects=["experiment_pair"], robust="cluster", cluster_col="student_id")
        return effect_row_from_model(m)
    except Exception as exc:
        return {"coef": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan, "error": str(exc)[:240]}


def _interaction_effect(d: pd.DataFrame, moderator: str = "student_prior_average_correctness") -> Dict[str, float]:
    tmp = d.copy()
    tmp["experiment_pair"] = _experiment_pair_col(tmp)
    if moderator not in tmp.columns:
        return {"coef": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan}
    m = fit_ols(tmp, outcome=OUTCOME, covariates=[moderator], fixed_effects=["experiment_pair"], interactions=[moderator], robust="HC3")
    return effect_row_from_model(m, term=f"treatment_x_{moderator}")


def _supported_keys(audit_path: Path) -> Tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    audit = pd.read_csv(audit_path)
    key_cols = ["experiment_id", "independent_measure_pair"]
    # Parse booleans explicitly: astype(bool) would incorrectly treat the string "False" as True.
    sup_mask = audit["direction_independently_supported"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
    unc_mask = audit["requires_manual_protocol_confirmation"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
    supported = set(map(tuple, audit.loc[sup_mask, key_cols].astype(str).to_numpy()))
    uncertain = set(map(tuple, audit.loc[unc_mask, key_cols].astype(str).to_numpy()))
    return supported, uncertain


def _mark_direction_support(d: pd.DataFrame, audit_path: Path) -> pd.DataFrame:
    supported, uncertain = _supported_keys(audit_path)
    out = d.copy()
    keys = list(zip(out["experiment_id"].astype(str), out["independent_measure_pair"].astype(str)))
    out["direction_independently_supported"] = [k in supported for k in keys]
    out["requires_manual_protocol_confirmation"] = [k in uncertain for k in keys]
    return out


def _flip_pairs(d: pd.DataFrame, pairs: Iterable[tuple[str, str]]) -> pd.DataFrame:
    pair_set = set(pairs)
    out = d.copy()
    keys = list(zip(out["experiment_id"].astype(str), out["independent_measure_pair"].astype(str)))
    mask = np.array([k in pair_set for k in keys], dtype=bool)
    out.loc[mask, TREATMENT] = 1 - pd.to_numeric(out.loc[mask, TREATMENT], errors="coerce")
    if "condition" in out.columns:
        out.loc[mask, "condition"] = 1 - pd.to_numeric(out.loc[mask, "condition"], errors="coerce")
    return out


def treatment_direction_stress_test(d: pd.DataFrame, audit_path: Path, outdir: Path) -> pd.DataFrame:
    d = _mark_direction_support(d, audit_path)
    supported_pairs, uncertain_pairs = _supported_keys(audit_path)
    rows: List[Dict[str, object]] = []

    def add(label: str, data: pd.DataFrame, flipped: str = "none") -> None:
        fe = _fe_effect(data)
        raw = raw_ate(data)
        rows.append({
            "scenario": label,
            "flipped_pairs": flipped,
            "rows": int(len(data)),
            "unique_students": int(data["student_id"].nunique()),
            "experiment_pairs": int(data.groupby(["experiment_id", "independent_measure_pair"]).ngroups),
            "raw_difference_sd": raw.get("coef", np.nan),
            "experiment_pair_fe_estimate_sd": fe.get("coef", np.nan),
            "ci_low": fe.get("ci_low", np.nan),
            "ci_high": fe.get("ci_high", np.nan),
            "p_value": fe.get("p_value", np.nan),
        })

    add("Main coding", d)
    add("Independently supported coding only", d.loc[d["direction_independently_supported"]].copy())
    add("Manual-confirmation-required only", d.loc[d["requires_manual_protocol_confirmation"]].copy())
    uncertain_sorted = sorted(uncertain_pairs)
    for pair in uncertain_sorted:
        add(f"Flip uncertain pair: {pair[0]} | {pair[1]}", _flip_pairs(d, [pair]), flipped=f"{pair[0]}|{pair[1]}")
    if uncertain_sorted:
        add("All uncertain pairs flipped", _flip_pairs(d, uncertain_sorted), flipped="ALL_UNCERTAIN")
        # Exhaustive worst-case over the eight uncertain pairs is cheap and gives a
        # transparent lower-bound stress test.
        best_min = None
        best_combo: tuple[tuple[str, str], ...] | None = None
        for bits in itertools.product([0, 1], repeat=len(uncertain_sorted)):
            combo = tuple(p for p, bit in zip(uncertain_sorted, bits) if bit)
            if not combo:
                continue
            fe = _fe_effect(_flip_pairs(d, combo))
            coef = fe.get("coef", np.nan)
            if np.isfinite(coef) and (best_min is None or coef < best_min):
                best_min = float(coef); best_combo = combo
        if best_combo is not None:
            label = ";".join([f"{a}|{b}" for a, b in best_combo])
            add("Worst-case coefficient over all uncertain-pair flip combinations", _flip_pairs(d, best_combo), flipped=label)
    out = pd.DataFrame(rows)
    out.to_csv(outdir / "S7_treatment_direction_stress_test.csv", index=False)
    return out



def _quick_refit_cate(train: pd.DataFrame, target: pd.DataFrame, features: List[str], seed: int, fast: bool = True) -> np.ndarray:
    """Fast reviewer diagnostic learner trained on an IPW pseudo-outcome.

    This is intentionally lighter than the formal DR learner and is used only for
    refit-each-permutation and repeated-split stability diagnostics.
    """
    tr = train.dropna(subset=[OUTCOME, TREATMENT]).copy()
    te = target.copy()
    if tr.empty or te.empty:
        return np.zeros(len(te), dtype=float)
    e = experiment_propensity(tr).to_numpy(float).clip(0.02, 0.98)
    w = tr[TREATMENT].to_numpy(float)
    y = tr[OUTCOME].to_numpy(float)
    pseudo = w*y/e - (1-w)*y/(1-e)
    pre = encode_features(tr, features)
    reg = RandomForestRegressor(n_estimators=20 if fast else 80, min_samples_leaf=40, max_features="sqrt", random_state=seed, n_jobs=1)
    pipe = Pipeline([("pre", pre), ("reg", reg)])
    pipe.fit(tr[list(features)], pseudo)
    return pipe.predict(te[list(features)])

def _score_series(d: pd.DataFrame, policy_family: str, cate_col: str, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(d)
    if policy_family == "random":
        return rng.random(n)
    if policy_family == "low_prior" and "student_prior_average_correctness" in d.columns:
        s = pd.to_numeric(d["student_prior_average_correctness"], errors="coerce")
        return -s.fillna(s.median()).to_numpy(float)
    if policy_family == "low_class" and "class_prior_average_correctness" in d.columns:
        s = pd.to_numeric(d["class_prior_average_correctness"], errors="coerce")
        return -s.fillna(s.median()).to_numpy(float)
    if policy_family == "combined_low_student_class" and {"student_prior_average_correctness", "class_prior_average_correctness"}.issubset(d.columns):
        a = pd.to_numeric(d["student_prior_average_correctness"], errors="coerce")
        b = pd.to_numeric(d["class_prior_average_correctness"], errors="coerce")
        return -(a.fillna(a.median()).rank(pct=True) + b.fillna(b.median()).rank(pct=True)).to_numpy(float)
    if policy_family == "opportunity_zone_priority" and "opportunity_zone" in d.columns:
        return d["opportunity_zone"].fillna("Missing").astype(str).str.lower().eq("yes").astype(float).to_numpy() + rng.random(n)*1e-9
    if policy_family == "ml_targeted":
        s = pd.to_numeric(d[cate_col], errors="coerce")
        return s.fillna(s.median()).to_numpy(float)
    return rng.random(n)


def _policy_assignments(d: pd.DataFrame, budget: float, cate_col: str, seed: int = 123) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {
        "treat_none": np.zeros(len(d), dtype=float),
        "random_expected": np.full(len(d), float(budget), dtype=float),
    }
    for fam in ["low_prior", "low_class", "combined_low_student_class", "opportunity_zone_priority", "ml_targeted"]:
        if fam == "ml_targeted" and cate_col not in d.columns:
            continue
        scores = _score_series(d, fam, cate_col, seed=seed)
        out[fam] = select_top_k(scores, budget).astype(float)
    return out


def supported_only_pipeline_sensitivity(d: pd.DataFrame, audit_path: Path, outdir: Path, cate_col: str, fast: bool, seed: int) -> pd.DataFrame:
    marked = _mark_direction_support(d, audit_path)
    sup = marked.loc[marked["direction_independently_supported"]].copy().reset_index(drop=True)
    if len(sup) < 100:
        out = pd.DataFrame([{"component": "supported_only_pipeline", "status": "insufficient_rows", "n": len(sup)}])
        out.to_csv(outdir / "S7b_supported_only_pipeline_sensitivity.csv", index=False)
        return out
    if "analysis_split" not in sup.columns:
        sup["analysis_split"] = group_three_way_split(sup, group_col="student_id", seed=seed).to_numpy()
    # If a split is too sparse after filtering, recompute group split within supported-only rows.
    if sup["analysis_split"].value_counts().min() < 50:
        sup["analysis_split"] = group_three_way_split(sup, group_col="student_id", seed=seed).to_numpy()
    features = base_feature_columns(sup)
    train = sup[sup["analysis_split"].eq("train")].copy()
    ev = sup[sup["analysis_split"].eq("evaluation")].copy()
    if len(train) < 100 or len(ev) < 100:
        sup["analysis_split"] = group_three_way_split(sup, group_col="student_id", seed=seed+11).to_numpy()
        train = sup[sup["analysis_split"].eq("train")].copy(); ev = sup[sup["analysis_split"].eq("evaluation")].copy()
    sup[cate_col] = np.nan
    if len(train) and len(ev):
        sup.loc[ev.index, cate_col] = train_predict_cate(train, ev, features, OUTCOME, "dr_rf", random_state=seed, fast=fast)
    ev = sup[sup["analysis_split"].eq("evaluation")].copy()
    nuis = fit_nuisance_on_train_predict(train, ev, OUTCOME, features, model_kind="rf", random_state=seed, fast=fast)
    rows: List[Dict[str, object]] = []
    fe = _fe_effect(sup); inter = _interaction_effect(sup)
    comp = _fe_effect(sup, outcome=COMPLETION) if COMPLETION in sup.columns else {}
    rows.extend([
        {"component": "ATE", "estimate": fe.get("coef"), "ci_low": fe.get("ci_low"), "ci_high": fe.get("ci_high"), "n": len(sup), "details": "experiment-pair FE, student-clustered SE"},
        {"component": "student_prior_interaction", "estimate": inter.get("coef"), "ci_low": inter.get("ci_low"), "ci_high": inter.get("ci_high"), "n": len(sup), "details": "treatment by student prior correctness"},
        {"component": "completion_process", "estimate": comp.get("coef"), "ci_low": comp.get("ci_low"), "ci_high": comp.get("ci_high"), "n": len(sup), "details": "assignment completion as process outcome"},
    ])
    for name, assign in _policy_assignments(ev, 0.20, cate_col, seed=seed).items():
        if name == "treat_none":
            continue
        val = policy_aipw_value(ev, assign, nuis)
        rows.append({"component": f"policy_20pct_{name}", "estimate": val["incremental_gain_vs_none"], "ci_low": np.nan, "ci_high": np.nan, "n": len(ev), "details": "AIPW gain versus treat-none on supported-only evaluation split"})
    out = pd.DataFrame(rows)
    out.to_csv(outdir / "S7b_supported_only_pipeline_sensitivity.csv", index=False)
    return out


def aipw_gates(d: pd.DataFrame, outdir: Path, cate_col: str, seed: int, fast: bool) -> pd.DataFrame:
    if "analysis_split" not in d.columns:
        d = d.copy(); d["analysis_split"] = group_three_way_split(d, group_col="student_id", seed=seed).to_numpy()
    train = d[d["analysis_split"].eq("train")].copy()
    ev = d[d["analysis_split"].eq("evaluation")].copy()
    features = base_feature_columns(d)
    nuis = fit_nuisance_on_train_predict(train, ev, OUTCOME, features, model_kind="rf", random_state=seed, fast=fast)
    scores = pd.to_numeric(ev[cate_col], errors="coerce")
    labels = ["Very low", "Low", "Medium", "High", "Very high"]
    ev = ev.copy()
    try:
        ev["gate"] = pd.qcut(scores.rank(method="first"), q=5, labels=labels)
    except Exception:
        ev["gate"] = labels[2]
    rows = []
    for order, (gate, sub) in enumerate(ev.groupby("gate", observed=False), start=1):
        if sub.empty:
            continue
        all_v = policy_aipw_value(sub, np.ones(len(sub)), nuis)
        none_v = policy_aipw_value(sub, np.zeros(len(sub)), nuis)
        # Row-level AIPW contrast for CI.
        sf_all = policy_aipw_score_frame(sub, np.ones(len(sub)), nuis)
        effect_scores = sf_all["treat_all_score"] - sf_all["treat_none_score"]
        sf = pd.DataFrame({"cluster": sf_all["cluster"], "effect_score": effect_scores})
        ci = cluster_bootstrap_mean_ci(sf, "effect_score", n_boot=200, seed=seed + order)
        rows.append({
            "gate": f"{gate} benefit",
            "order": order,
            "n": int(len(sub)),
            "mean_predicted_cate": float(pd.to_numeric(sub[cate_col], errors="coerce").mean()),
            "aipw_effect_sd": all_v["policy_value"] - none_v["policy_value"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "estimator": "AIPW within predicted-benefit group",
        })
    out = pd.DataFrame(rows)
    out.to_csv(outdir / "S8_aipw_gates_validation.csv", index=False)
    return out


def refit_each_permutation(d: pd.DataFrame, outdir: Path, cate_col: str, n_permutations: int, seed: int, fast: bool) -> pd.DataFrame:
    if "analysis_split" not in d.columns:
        d = d.copy(); d["analysis_split"] = group_three_way_split(d, group_col="student_id", seed=seed).to_numpy()
    features = base_feature_columns(d)
    train = d[d["analysis_split"].eq("train")].copy()
    ev = d[d["analysis_split"].eq("evaluation")].copy()
    rng = np.random.default_rng(seed)

    # Observed IPW gain after refitting on observed train labels.
    obs_cate = _quick_refit_cate(train, ev, features, seed=seed, fast=fast)
    obs_assign = select_top_k(obs_cate, 0.20).astype(float)
    observed = policy_aipw_value(ev, obs_assign, nuisance=None)
    rows = [{"replicate": "observed", "incremental_gain_vs_none": observed["incremental_gain_vs_none"], "right_tail_p_value": np.nan}]
    keys = ["experiment_id", "independent_measure_pair"]
    for b in range(int(n_permutations)):
        tp = train.copy(); ep = ev.copy()
        # Permute treatment labels within experiment-pair strata separately in train and evaluation.
        for _, idx in tp.groupby(keys).groups.items():
            tp.loc[idx, TREATMENT] = rng.permutation(tp.loc[idx, TREATMENT].to_numpy(float))
        for _, idx in ep.groupby(keys).groups.items():
            ep.loc[idx, TREATMENT] = rng.permutation(ep.loc[idx, TREATMENT].to_numpy(float))
        try:
            pcate = _quick_refit_cate(tp, ep, features, seed=seed + b + 1, fast=True)
            assign = select_top_k(pcate, 0.20).astype(float)
            val = policy_aipw_value(ep, assign, nuisance=None)
            rows.append({"replicate": b, "incremental_gain_vs_none": val["incremental_gain_vs_none"], "right_tail_p_value": np.nan})
        except Exception as exc:
            rows.append({"replicate": b, "incremental_gain_vs_none": np.nan, "right_tail_p_value": np.nan, "error": str(exc)[:160]})
    out = pd.DataFrame(rows)
    perm_vals = pd.to_numeric(out.loc[out["replicate"].ne("observed"), "incremental_gain_vs_none"], errors="coerce").dropna()
    if len(perm_vals):
        p = float((1 + (perm_vals >= observed["incremental_gain_vs_none"]).sum()) / (len(perm_vals) + 1))
        out.loc[out["replicate"].eq("observed"), "right_tail_p_value"] = p
    out.to_csv(outdir / "S9_refit_each_permutation_diagnostic.csv", index=False)
    return out


def repeated_split_stability(d: pd.DataFrame, outdir: Path, cate_col: str, n_splits: int, seed: int, fast: bool) -> pd.DataFrame:
    features = base_feature_columns(d)
    rows = []
    for j in range(int(n_splits)):
        s = seed + j * 17
        tmp = d.copy()
        tmp["analysis_split"] = group_three_way_split(tmp, group_col="student_id", seed=s).to_numpy()
        tr = tmp[tmp["analysis_split"].eq("train")].copy()
        ev = tmp[tmp["analysis_split"].eq("evaluation")].copy()
        try:
            ev = ev.copy()
            ev[cate_col] = _quick_refit_cate(tr, ev, features, seed=s, fast=fast)
            nuis = fit_nuisance_on_train_predict(tr, ev, OUTCOME, features, model_kind="rf", random_state=s, fast=fast)
            vals = {}
            for name, assign in _policy_assignments(ev, 0.20, cate_col, seed=s).items():
                if name in {"ml_targeted", "low_prior", "random_expected"}:
                    vals[name] = policy_aipw_value(ev, assign, nuis)["incremental_gain_vs_none"]
            rows.append({
                "seed": s, "n_train": len(tr), "n_eval": len(ev),
                "ml_gain": vals.get("ml_targeted", np.nan),
                "random_gain": vals.get("random_expected", np.nan),
                "low_prior_gain": vals.get("low_prior", np.nan),
                "ml_minus_random": vals.get("ml_targeted", np.nan) - vals.get("random_expected", np.nan),
                "ml_minus_low_prior": vals.get("ml_targeted", np.nan) - vals.get("low_prior", np.nan),
            })
        except Exception as exc:
            rows.append({"seed": s, "error": str(exc)[:160]})
    out = pd.DataFrame(rows)
    out.to_csv(outdir / "S10_repeated_split_stability.csv", index=False)
    summary = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["ml_gain"], how="all")
    if len(summary):
        summ = pd.DataFrame([{
            "n_splits": int(len(summary)),
            "ml_gain_mean": float(summary["ml_gain"].mean()),
            "ml_gain_sd": float(summary["ml_gain"].std(ddof=1)),
            "ml_gain_iqr_low": float(summary["ml_gain"].quantile(0.25)),
            "ml_gain_iqr_high": float(summary["ml_gain"].quantile(0.75)),
            "ml_gain_positive_rate": float((summary["ml_gain"] > 0).mean()),
            "ml_minus_random_positive_rate": float((summary["ml_minus_random"] > 0).mean()),
            "ml_minus_low_prior_positive_rate": float((summary["ml_minus_low_prior"] > 0).mean()),
        }])
        summ.to_csv(outdir / "S10_repeated_split_stability_summary.csv", index=False)
    return out


def completion_cost_utility(policy_table: Path, completion_table: Path, outdir: Path) -> pd.DataFrame:
    pol = pd.read_csv(policy_table)
    pol = pol[(pd.to_numeric(pol["budget"], errors="coerce") == 0.20) & (pol.get("budget_feasible", True).astype(bool) if "budget_feasible" in pol.columns else True)].copy()
    comp_loss = 0.034
    if completion_table.exists():
        ct = pd.read_csv(completion_table)
        hit = ct[ct["analysis"].astype(str).str.contains("Completion", case=False, na=False)]
        if len(hit):
            comp_loss = max(0.0, -float(hit.iloc[0].get("experiment_pair_fe_estimate", -0.034)))
    lambdas = [0.0, 0.25, 0.5, 1.0]
    gammas = [0.0, 0.01, 0.025, 0.05]
    rows = []
    for _, r in pol.iterrows():
        fam = str(r.get("policy_family", r.get("policy", "")))
        mean_cost = float(r.get("mean_scenario_cost_index", np.nan)) if "mean_scenario_cost_index" in r else np.nan
        if not np.isfinite(mean_cost):
            # Conservative approximate cost exposure: treatment share times average ordinal support index in the evaluation data.
            mean_cost = float(r.get("treatment_share", 0.0)) * 3.0
        for lam in lambdas:
            for gam in gammas:
                gain = float(r.get("incremental_gain_vs_none", np.nan))
                tshare = float(r.get("treatment_share", 0.0))
                completion_penalty = lam * comp_loss * tshare
                cost_penalty = gam * mean_cost
                rows.append({
                    "policy": r.get("policy"), "policy_family": fam, "budget": r.get("budget"),
                    "incremental_learning_gain_sd": gain,
                    "treatment_share": tshare,
                    "assumed_completion_loss_per_treated": comp_loss,
                    "lambda_completion": lam, "gamma_cost": gam,
                    "mean_ordinal_cost_exposure": mean_cost,
                    "net_utility": gain - completion_penalty - cost_penalty,
                    "interpretation": "utility = learning gain - lambda*completion loss*treatment share - gamma*ordinal cost exposure; cost is not monetary",
                })
    out = pd.DataFrame(rows)
    out.to_csv(outdir / "S11_completion_cost_utility_sensitivity.csv", index=False)
    return out


def transparent_rule_competitiveness(policy_table: Path, pairwise_table: Path, simple_table: Path, outdir: Path) -> pd.DataFrame:
    rows = []
    pol = pd.read_csv(policy_table)
    p20 = pol[pd.to_numeric(pol["budget"], errors="coerce").eq(0.20)].copy()
    for fam in ["ml_targeted", "low_prior", "low_class", "random", "opportunity_zone_priority"]:
        sub = p20[p20["policy_family"].astype(str).eq(fam)]
        if len(sub):
            r = sub.iloc[0]
            rows.append({
                "policy_family": fam,
                "policy": r.get("policy"),
                "incremental_gain_vs_none": r.get("incremental_gain_vs_none"),
                "incremental_ci_low": r.get("incremental_ci_low", np.nan),
                "incremental_ci_high": r.get("incremental_ci_high", np.nan),
                "complexity": "black-box ranking" if fam == "ml_targeted" else ("transparent rule" if fam not in {"random"} else "expected random baseline"),
            })
    if simple_table.exists():
        simple = pd.read_csv(simple_table)
        for _, r in simple.iterrows():
            rows.append({
                "policy_family": r.get("policy_family"),
                "policy": r.get("policy"),
                "incremental_gain_vs_none": r.get("incremental_gain_vs_none"),
                "incremental_ci_low": np.nan,
                "incremental_ci_high": np.nan,
                "complexity": "interpretable tree approximation" if str(r.get("policy_family")) == "policy_tree" else "policy comparison",
                "tree_fidelity_to_ml_targeting": r.get("tree_fidelity_to_ml_targeting", np.nan),
            })
    out = pd.DataFrame(rows)
    # Add pairwise ML differences where available.
    if pairwise_table.exists() and len(out):
        pair = pd.read_csv(pairwise_table)
        pair20 = pair[pd.to_numeric(pair["budget"], errors="coerce").eq(0.20)]
        diffs = []
        for _, pr in pair20.iterrows():
            if str(pr.get("policy_a_family")) == "ml_targeted":
                diffs.append({
                    "policy_family": pr.get("policy_b_family"),
                    "ml_minus_this_rule": pr.get("difference_in_incremental_gain"),
                    "ml_minus_ci_low": pr.get("ci_low"),
                    "ml_minus_ci_high": pr.get("ci_high"),
                })
        if diffs:
            out = out.merge(pd.DataFrame(diffs), on="policy_family", how="left")
    out.to_csv(outdir / "S12_transparent_rule_competitiveness.csv", index=False)
    return out


def make_supplement_figures(outdir: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    })
    colors = {
        "ml_targeted": "#0F4D92",
        "low_prior": "#42949E",
        "random": "#A8A8A8",
        "low_class": "#B8DDDF",
        "opportunity_zone_priority": "#9A4D8E",
        "policy_tree": "#767676",
        "neutral": "#D8D8D8",
    }
    labels = {
        "ml_targeted": "ML targeted",
        "low_prior": "Low prior",
        "low_class": "Low class prior",
        "random": "Expected random",
        "opportunity_zone_priority": "Opportunity-zone priority",
        "policy_tree": "Policy tree",
    }
    line_styles = {
        "ml_targeted": "-",
        "low_prior": "--",
        "random": "-",
    }

    def save_supp(fig, stem: str) -> None:
        fig.tight_layout(pad=0.8)
        fig.savefig(outdir / f"{stem}.svg", bbox_inches="tight")
        fig.savefig(outdir / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(
            outdir / f"{stem}.tiff", dpi=600, bbox_inches="tight",
            pil_kwargs={"compression": "tiff_lzw"},
        )
        fig.savefig(outdir / f"{stem}.png", dpi=600, bbox_inches="tight")
        plt.close(fig)

    # Repeated split distribution
    s10 = outdir / "S10_repeated_split_stability.csv"
    if s10.exists():
        d = pd.read_csv(s10)
        if "ml_gain" in d.columns and d["ml_gain"].notna().any():
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            ax.hist(pd.to_numeric(d["ml_gain"], errors="coerce").dropna(), bins=16,
                    color=colors["neutral"], edgecolor="white", linewidth=0.5)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.axvline(pd.to_numeric(d["ml_gain"], errors="coerce").mean(), color=colors["ml_targeted"], linewidth=1.1)
            ax.set_xlabel("ML-targeted gain vs treat-none (SD)")
            ax.set_ylabel("Repeated splits")
            save_supp(fig, "FigureS3_repeated_split_distribution")
    s11 = outdir / "S11_completion_cost_utility_sensitivity.csv"
    if s11.exists():
        d = pd.read_csv(s11)
        p = d[(d["policy_family"].isin(["ml_targeted", "low_prior", "random"])) & (d["lambda_completion"].eq(0.5))]
        if len(p):
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            for fam, g in p.groupby("policy_family"):
                gg = g.sort_values("gamma_cost")
                ax.plot(gg["gamma_cost"], gg["net_utility"], marker="o",
                        linestyle=line_styles.get(fam, "-"),
                        color=colors.get(fam, "#767676"), label=labels.get(fam, fam))
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Ordinal cost penalty weight")
            ax.set_ylabel("Net utility (SD-equivalent)")
            ax.legend(frameon=False)
            save_supp(fig, "FigureS4_net_utility_sensitivity")
    s12 = outdir / "S12_transparent_rule_competitiveness.csv"
    if s12.exists():
        d = pd.read_csv(s12)
        if "incremental_gain_vs_none" in d.columns:
            d = d.drop_duplicates("policy_family")
            d["policy_label"] = d["policy_family"].astype(str).map(labels).fillna(d["policy_family"].astype(str))
            fig, ax = plt.subplots(figsize=(5.5, 3.2))
            bar_colors = [colors.get(str(x), "#B4C0E4") for x in d["policy_family"]]
            ax.barh(d["policy_label"], pd.to_numeric(d["incremental_gain_vs_none"], errors="coerce"), color=bar_colors)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Incremental gain vs treat-none (SD)")
            ax.set_ylabel("Policy family")
            save_supp(fig, "FigureS5_transparent_rule_competitiveness")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-data", type=Path, default=Path("outputs/policy_learning/policy_three_way_analysis_dataset.csv"))
    ap.add_argument("--raw-data", type=Path, default=None, help="Optional processed data path used to compute expanded recorded-direction stress tests.")
    ap.add_argument("--audit", type=Path, default=Path("outputs/taxonomy/condition_coding_validation_by_experiment_pair.csv"))
    ap.add_argument("--policy-table", type=Path, default=Path("outputs/policy_learning/aipw_policy_value_with_bootstrap_ci.csv"))
    ap.add_argument("--pairwise-table", type=Path, default=Path("outputs/policy_learning/policy_pairwise_differences.csv"))
    ap.add_argument("--simple-table", type=Path, default=Path("outputs/policy_learning/simple_policy_vs_ml_policy.csv"))
    ap.add_argument("--completion-table", type=Path, default=Path("outputs/diagnostics/completion_process_sensitivity.csv"))
    ap.add_argument("--outdir", type=Path, default=Path("outputs/reviewer_sensitivity"))
    ap.add_argument("--cate-col", default="cate_strict_dr_rf")
    ap.add_argument("--n-permutations", type=int, default=200)
    ap.add_argument("--n-splits", type=int, default=100)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    ensure_dir(args.outdir)
    d = _load_analysis_data(args.analysis_data)
    if not args.audit.exists():
        raise SystemExit(f"Missing condition-coding audit: {args.audit}")
    # Treatment-direction stress tests must retain the expanded recorded-direction sample;
    # the primary policy/CATE data set is direction-confirmed.
    if args.raw_data is not None and args.raw_data.exists():
        stress_data = main_analysis_sample(load_processed(args.raw_data), primary_sample="expanded_recorded_direction", audit_path=args.audit).reset_index(drop=True)
    else:
        stress_data = d
    treatment_direction_stress_test(stress_data, args.audit, args.outdir)
    supported_only_pipeline_sensitivity(d, args.audit, args.outdir, args.cate_col, fast=args.fast, seed=args.seed)
    aipw_gates(d, args.outdir, args.cate_col, seed=args.seed, fast=args.fast)
    refit_each_permutation(d, args.outdir, args.cate_col, n_permutations=args.n_permutations, seed=args.seed, fast=args.fast)
    repeated_split_stability(d, args.outdir, args.cate_col, n_splits=args.n_splits, seed=args.seed, fast=args.fast)
    if args.policy_table.exists():
        completion_cost_utility(args.policy_table, args.completion_table, args.outdir)
        transparent_rule_competitiveness(args.policy_table, args.pairwise_table, args.simple_table, args.outdir)
    make_supplement_figures(args.outdir)
    print(f"wrote reviewer sensitivity bundle to {args.outdir}")


if __name__ == "__main__":
    main()
