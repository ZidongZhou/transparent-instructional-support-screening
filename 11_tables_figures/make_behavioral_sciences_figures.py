"""
The main-text figures are deliberately regenerated from CSV outputs rather than
hand-edited. This keeps the manuscript figures tied to the formal analysis tables.
Generate Behavioral Sciences (MDPI) main-text figures.

The figures are regenerated from CSV outputs produced by the analysis pipeline.
They are intended for initial manuscript review in Microsoft Word. MDPI may
reformat accepted figures during production; authors should upload the PNG/TIF
files from outputs/behavioral_sciences_figures/ separately during submission.
"""
from __future__ import annotations

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import textwrap
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs" / "behavioral_sciences_figures"
OUT.mkdir(parents=True, exist_ok=True)
for pattern in ("Figure*.png", "Figure*.svg", "Figure*.pdf", "Figure*.tiff"):
    for old in OUT.glob(pattern):
        old.unlink()

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
})

COLORS = {
    "hero": "#0F4D92",
    "hero_soft": "#B4C0E4",
    "transparent": "#42949E",
    "transparent_soft": "#B8DDDF",
    "random": "#A8A8A8",
    "neutral": "#767676",
    "neutral_light": "#D8D8D8",
    "positive": "#2E9E44",
    "negative": "#B64342",
    "accent": "#9A4D8E",
    "black": "#272727",
}

POLICY_COLORS = {
    "random": COLORS["random"],
    "low_prior": COLORS["transparent"],
    "low_class": COLORS["transparent_soft"],
    "opportunity_zone_priority": COLORS["accent"],
    "ml_targeted": COLORS["hero"],
}

POLICY_LINESTYLES = {
    "ml_targeted": "-",
    "low_prior": "--",
    "low_class": ":",
    "random": "-",
    "opportunity_zone_priority": "-.",
}


def save(fig, name: str, tight: bool = True):
    stem = Path(name).stem
    if tight:
        fig.tight_layout(pad=0.8)
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(
        OUT / f"{stem}.tiff", dpi=600, bbox_inches="tight", facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def p(path):
    return BASE / "outputs" / path



def fig1_taxonomy():
    split = pd.read_csv(p("policy_learning/split_support_by_experiment_pair.csv"))
    tax = pd.read_csv(p("taxonomy/treatment_taxonomy.csv"))
    main_tax = tax[tax["included_main_analysis"] == True].copy()
    counts = split.groupby("independent_measure_pair", as_index=False)["n_rows"].sum()
    df = main_tax.merge(counts, on="independent_measure_pair", how="left")
    df = df.sort_values("cost_level")
    labels = df["treatment_condition"].tolist()
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    norm = mpl.colors.Normalize(df["cost_level"].min(), df["cost_level"].max())
    bar_colors = plt.cm.Blues(0.35 + 0.5 * norm(df["cost_level"]))
    ax.barh(y, df["n_rows"], height=0.58, color=bar_colors, edgecolor="white", linewidth=0.8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Rows in primary sample")
    for i, (n, c) in enumerate(zip(df["n_rows"], df["cost_level"])):
        ax.text(
            n + max(df["n_rows"])*0.02,
            i,
            f"n={int(n):,}; cost={int(c)}",
            va="center",
            fontsize=7,
        )
    ax.set_xlim(0, max(df["n_rows"])*1.30)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "Figure1_treatment_taxonomy_and_sample_size.png")


def fig2_ate():
    """Average-effect and experiment-level forest plots.

    Figure 2 is the most information-dense main-text figure.  The layout uses
    short labels, panel letters inside the plotting area, and a slightly taller
    canvas so it remains readable after insertion into the MDPI Word template.
    """
    robust = pd.read_csv(p("final_tables/Table4_ATE_robustness.csv"))
    models = [
        "raw_difference_in_means",
        "OLS",
        "OLS + experiment FE",
        "OLS + all covariates",
        "OLS + all covariates + cluster-robust SE by experiment",
        "random-effects meta-analysis",
    ]
    label_map = {
        "raw_difference_in_means": "Raw difference",
        "OLS": "OLS",
        "OLS + experiment FE": "OLS + experiment FE",
        "OLS + all covariates": "OLS + covariates",
        "OLS + all covariates + cluster-robust SE by experiment": "OLS + covariates\n+ experiment-cluster SE",
        "random-effects meta-analysis": "Random-effects\nmeta-analysis",
    }
    robust = robust[robust["model"].isin(models)].copy()
    robust["_order"] = robust["model"].map({m: i for i, m in enumerate(models)})
    robust = robust.sort_values("_order")
    robust["model_label"] = robust["model"].map(label_map)

    per = pd.read_csv(p("diagnostics/random_effects_meta_by_experiment.csv"))
    per = per.sort_values("effect", ascending=False)

    fig, axes = plt.subplots(
        1, 2, figsize=(7.53, 4.13),
        gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.42},
    )

    ax = axes[0]
    y = np.arange(len(robust))
    ax.errorbar(
        robust["coef"], y,
        xerr=[robust["coef"] - robust["ci_low"], robust["ci_high"] - robust["coef"]],
        fmt="o", color=COLORS["hero"], ecolor=COLORS["hero_soft"],
        markersize=4.2, capsize=3, linewidth=1.3,
    )
    ax.axvline(0, lw=0.9, color="black")
    ax.set_yticks(y, robust["model_label"])
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 0.31)
    ax.set_xlabel("Effect on normalized learning (SD)")
    ax.grid(True, axis="x", alpha=0.25, linewidth=0.6)
    ax.grid(False, axis="y")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    ax = axes[1]
    y = np.arange(len(per))
    ax.errorbar(
        per["effect"], y,
        xerr=[per["effect"] - per["ci_low"], per["ci_high"] - per["effect"]],
        fmt="o", color=COLORS["transparent"], ecolor=COLORS["transparent_soft"],
        markersize=4.2, capsize=3, linewidth=1.3,
    )
    ax.axvline(0, lw=0.9, color="black")
    ax.set_yticks(y, per["experiment_id"])
    ax.invert_yaxis()
    ax.set_xlim(-0.35, 0.65)
    ax.set_xlabel("Experiment-level effect (SD)")
    ax.grid(True, axis="x", alpha=0.25, linewidth=0.6)
    ax.grid(False, axis="y")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    # Panel labels are placed in the figure margin rather than next to the
    # first y-axis labels, matching journal-style multi-panel figures.
    fig.text(0.08, 0.985, "(a)", fontweight="bold", ha="left", va="top")
    fig.text(0.58, 0.985, "(b)", fontweight="bold", ha="left", va="top")
    fig.subplots_adjust(left=0.26, right=0.985, bottom=0.16, top=0.97, wspace=0.43)
    save(fig, "Figure2_average_effects_and_meta_analysis.png", tight=False)


def fig3_hte_prior():
    dec = pd.read_csv(p("hte_traditional/treatment_effect_by_student_prior_average_correctness.csv"))
    inter = pd.read_csv(p("final_tables/Table5_OLS_interaction_heterogeneity.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.7))
    ax=axes[0]
    if "group" in dec.columns:
        x=np.arange(len(dec))
        ax.errorbar(x, dec["ate"], yerr=[dec["ate"]-dec["ci_low"], dec["ci_high"]-dec["ate"]], fmt="o-", color=COLORS["hero"], ecolor=COLORS["hero_soft"], capsize=3)
        group_labels = (
            pd.to_numeric(dec["group"], errors="coerce")
            .round()
            .astype("Int64")
            .astype(str)
            .where(pd.to_numeric(dec["group"], errors="coerce").notna(), dec["group"].astype(str))
        )
        ax.set_xticks(x, group_labels, rotation=0)
    else:
        x=np.arange(len(dec))
        ax.errorbar(x, dec.iloc[:,0], fmt="o-")
    ax.axhline(0, lw=0.8, color="black")
    ax.set_ylabel("Observed treatment effect (SD)")
    ax.text(0.0, 1.02, "(a)", transform=ax.transAxes, fontweight="bold", va="bottom")
    ax=axes[1]
    mods = inter[inter["moderator"].isin(["student_prior_average_correctness","class_prior_average_correctness","student_prior_completed_problem_count","teacher_account_age_in_days","class_student_count"])]
    labels = mods["moderator"].str.replace("_", " ").str.replace("student prior average correctness","student prior correctness").str.replace("class prior average correctness","class prior correctness")
    y=np.arange(len(mods))
    sig = mods.get("significant_bh_fdr_0_05", pd.Series(False, index=mods.index)).astype(bool)
    for yi, (_, row), is_sig in zip(y, mods.iterrows(), sig):
        color = COLORS["hero"] if is_sig else COLORS["neutral"]
        ax.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=color, lw=1.3)
        ax.plot(row["coef"], yi, "o", color=color, ms=4.2)
    ax.axvline(0, lw=0.8, color="black")
    ax.set_yticks(y, [textwrap.fill(s, 22) for s in labels])
    ax.invert_yaxis()
    ax.set_xlabel("Treatment-by-moderator interaction")
    ax.text(0.0, 1.02, "(b)", transform=ax.transAxes, fontweight="bold", va="bottom")
    save(fig, "Figure3_prior_performance_heterogeneity.png")


def fig4_cate_validation():
    comp=pd.read_csv(p("final_tables/Table6_CATE_model_comparison.csv")).head(8)
    gates=pd.read_csv(p("cate_validation/gates_results.csv")).sort_values("order")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8), gridspec_kw={"width_ratios":[1,1.1]})
    ax=axes[0]
    comp=comp.sort_values("corr_with_dr_score")
    colors = [COLORS["hero"] if "dr_rf" in str(m) else COLORS["hero_soft"] for m in comp["model"]]
    ax.barh(np.arange(len(comp)), comp["corr_with_dr_score"], color=colors)
    ax.set_yticks(np.arange(len(comp)), comp["model"])
    ax.set_xlabel("Correlation with DR pseudo-outcome")
    ax.text(0.0, 1.02, "(a)", transform=ax.transAxes, fontweight="bold", va="bottom")
    ax=axes[1]
    x=np.arange(len(gates))
    ax.errorbar(x, gates["coef"], yerr=[gates["coef"]-gates["ci_low"], gates["ci_high"]-gates["coef"]], fmt="o-", color=COLORS["hero"], ecolor=COLORS["hero_soft"], capsize=3)
    ax.axhline(0, lw=0.8, color="black")
    ax.set_xticks(x, ["Very low", "Low", "Medium", "High", "Very high"], rotation=25, ha="right")
    ax.set_ylabel("Observed treatment effect (SD)")
    ax.text(0.0, 1.02, "(b)", transform=ax.transAxes, fontweight="bold", va="bottom")
    save(fig, "Figure4_cate_model_comparison_and_gates.png")


def fig5_policy_values():
    pv=pd.read_csv(p("policy_learning/policy_value_under_budgets.csv"))
    fams=["random","low_prior","low_class","opportunity_zone_priority","ml_targeted"]
    labels={"random":"Expected random", "low_prior":"Low prior", "low_class":"Low class prior", "opportunity_zone_priority":"Opportunity-zone priority", "ml_targeted":"ML targeted"}
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    for fam in fams:
        d=pv[pv["policy_family"]==fam].sort_values("budget")
        ax.plot(d["budget"]*100, d["incremental_gain_vs_none"], marker="o",
                color=POLICY_COLORS[fam], lw=1.6 if fam == "ml_targeted" else 1.1,
                linestyle=POLICY_LINESTYLES[fam], ms=4.2, label=labels[fam])
    ax.axhline(0, lw=0.8, color="black")
    ax.set_xlabel("Treatment budget (% of evaluation observations assigned support)")
    ax.set_ylabel("Incremental gain versus treat none (SD)")
    ax.legend(ncol=2, frameon=False, loc="best")
    save(fig, "Figure5_budget_constrained_policy_values.png")


def fig6_policy_inference():
    pair=pd.read_csv(p("policy_learning/policy_pairwise_differences.csv"))
    d=pair[(pair["budget"]==0.20)&(pair["policy_a_family"]=="ml_targeted")].copy()
    keep=["treat_none","random","low_prior","low_class","opportunity_zone_priority"]
    d=d[d["policy_b_family"].isin(keep)]
    order={k:i for i,k in enumerate(keep)}
    d=d.sort_values("policy_b_family", key=lambda s:s.map(order))
    labels=[s.replace("treat_none","Treat none").replace("random","Expected random").replace("low_prior","Low prior").replace("low_class","Low class prior").replace("opportunity_zone_priority","OZ priority") for s in d["policy_b_family"]]
    perm=pd.read_csv(p("cate_validation/permutation_policy_value_distribution.csv"))
    summ=pd.read_csv(p("cate_validation/permutation_test_summary.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.7))
    ax=axes[0]
    y=np.arange(len(d))
    ax.errorbar(d["difference_in_incremental_gain"], y, xerr=[d["difference_in_incremental_gain"]-d["ci_low"], d["ci_high"]-d["difference_in_incremental_gain"]], fmt="o", color=COLORS["hero"], ecolor=COLORS["hero_soft"], capsize=3)
    ax.axvline(0, lw=0.8, color="black")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("ML-targeted advantage (SD)")
    ax.text(0.0, 1.02, "(a)", transform=ax.transAxes, fontweight="bold", va="bottom")
    ax=axes[1]
    if "permuted_incremental_gain" in perm.columns:
        col = "permuted_incremental_gain"
    elif "incremental_gain_vs_none" in perm.columns:
        col = "incremental_gain_vs_none"
    else:
        # Fall back to the first non-index numeric column.
        col = [c for c in perm.select_dtypes(include=[float, int]).columns if c != "permutation"][0]
    ax.hist(perm[col], bins=30, color=COLORS["neutral_light"], edgecolor="white", linewidth=0.5)
    if "observed_incremental_gain" in summ.columns:
        obs = float(summ.iloc[0]["observed_incremental_gain"])
    elif "observed_incremental_gain_vs_none" in perm.columns:
        obs = float(perm["observed_incremental_gain_vs_none"].dropna().iloc[0])
    else:
        raise ValueError(
            "Observed permutation gain is missing from permutation_test_summary.csv; "
            "refusing to use a hard-coded fallback."
        )
    ax.axvline(obs, lw=1.4, color=COLORS["hero"])
    vals = pd.to_numeric(perm[col], errors="coerce").dropna()
    if len(vals) > 0:
        lo, hi = np.quantile(vals, [0.01, 0.99])
        pad = max(0.015, (hi - lo) * 0.15)
        ax.set_xlim(min(lo - pad, obs - pad), max(hi + pad, obs + pad))
    ax.set_xlabel("Permuted fixed-policy gain (SD)")
    ax.set_ylabel("Count")
    ax.text(0.0, 1.02, "(b)", transform=ax.transAxes, fontweight="bold", va="bottom")
    save(fig, "Figure6_policy_inference_and_permutation.png")


def fig7_generalization_equity():
    loe=pd.read_csv(p("generalization/leave_one_experiment_out_results.csv"))
    eq=pd.read_csv(p("equity/equity_efficiency_frontier.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9), gridspec_kw={"width_ratios":[1.2,1]})
    ax=axes[0]
    loe=loe.sort_values("incremental_gain_vs_none")
    y=np.arange(len(loe))
    point_colors = np.where(loe["incremental_gain_vs_none"].ge(0), COLORS["hero"], COLORS["negative"])
    for yi, (_, row), color in zip(y, loe.iterrows(), point_colors):
        ax.plot([row["incremental_gain_vs_none"]-1.96*row["boot_se"], row["incremental_gain_vs_none"]+1.96*row["boot_se"]], [yi, yi], color=color, lw=1.2)
        ax.plot(row["incremental_gain_vs_none"], yi, "o", color=color, ms=4.2)
    ax.axvline(0, lw=0.8, color="black")
    ax.set_yticks(y, loe["heldout_experiment"])
    ax.set_xlabel("Incremental gain versus treat none (SD)")
    ax.text(0.0, 1.02, "(a)", transform=ax.transAxes, fontweight="bold", va="bottom")
    ax=axes[1]
    eq=eq.sort_values("protected_allocation_share")
    ax.plot(eq["protected_allocation_share"]*100, eq["incremental_gain_vs_none"], marker="o", color=COLORS["transparent"], lw=1.5)
    labeled_high_weight = False
    for _,r in eq.iterrows():
        weight = float(r["equity_weight"])
        label = None
        if np.isclose(weight, 0.0):
            label = "w=0"
        elif np.isclose(weight, 0.1):
            label = "w=0.1"
        elif np.isclose(weight, 0.2):
            label = "w=0.2"
        elif weight >= 0.5 and not labeled_high_weight:
            label = "w\u22650.5"
            labeled_high_weight = True
        if label is None:
            continue
        x = float(r["protected_allocation_share"]*100)
        dx = -1.1 if x >= 96 else 0.7
        ha = "right" if x >= 96 else "left"
        ax.text(
            x + dx,
            r["incremental_gain_vs_none"],
            label,
            fontsize=7,
            va="center",
            ha=ha,
        )
    ax.set_xlabel("Protected allocation share (%)")
    ax.set_ylabel("Incremental gain (SD)")
    ax.text(0.0, 1.02, "(b)", transform=ax.transAxes, fontweight="bold", va="bottom")
    save(fig, "Figure7_generalization_and_equity_audit.png")


if __name__ == "__main__":
    fig1_taxonomy()
    fig2_ate()
    fig3_hte_prior()
    fig4_cate_validation()
    fig5_policy_values()
    fig6_policy_inference()
    fig7_generalization_equity()
    contracts = [
        ("Figure1", "The primary sample spans five richer-support families with explicitly ordinal implementation complexity.", "quantitative grid", "sample/taxonomy"),
        ("Figure2", "The positive average effect is estimator-robust but heterogeneous across experiments.", "quantitative grid", "primary effect"),
        ("Figure3", "Prior performance is the clearest interpretable moderator after multiplicity sensitivity.", "quantitative grid", "moderation"),
        ("Figure4", "CATE ranking signal is weak and grouped validation is non-monotone.", "quantitative grid", "exploratory validation"),
        ("Figure5", "Transparent low-prior rules remain competitive with ML ranking across fixed capacities.", "quantitative grid", "policy screening"),
        ("Figure6", "Pairwise and permutation uncertainty do not support a strong ML-superiority claim.", "quantitative grid", "robustness"),
        ("Figure7", "Cross-experiment transport is exploratory and equity trade-offs are scenario-based.", "quantitative grid", "transport/equity"),
    ]
    pd.DataFrame(contracts, columns=["figure","core_conclusion","archetype","evidence_role"]).to_csv(
        OUT / "figure_contracts.csv", index=False
    )
    manifest=[]
    for f in sorted(OUT.glob("Figure*.png")):
        stem=f.stem
        manifest.append({
            "figure": f.name,
            "path": f.relative_to(BASE).as_posix(),
            "svg": (OUT/f"{stem}.svg").relative_to(BASE).as_posix(),
            "pdf": (OUT/f"{stem}.pdf").relative_to(BASE).as_posix(),
            "tiff": (OUT/f"{stem}.tiff").relative_to(BASE).as_posix(),
            "dpi": 600,
            "base_font_pt": 8,
            "journal": "Behavioral Sciences (MDPI)",
            "backend": "Python/matplotlib",
        })
    pd.DataFrame(manifest).to_csv(OUT/"behavioral_sciences_figure_manifest.csv", index=False)
    print(f"Wrote {len(manifest)} figures to {OUT}")
