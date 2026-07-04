from __future__ import annotations

import argparse
import importlib.metadata as metadata
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
from docx import Document


ROOT = Path(__file__).resolve().parents[1]


def find_paragraph(document: Document, startswith: str):
    for paragraph in document.paragraphs:
        if paragraph.text.strip().startswith(startswith):
            return paragraph
    raise ValueError(f"Paragraph not found: {startswith}")


def replace_text(document: Document, old: str, new: str) -> None:
    for paragraph in document.paragraphs:
        if old in paragraph.text:
            paragraph.text = paragraph.text.replace(old, new)
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if old in cell.text:
                    cell.text = cell.text.replace(old, new)


def append_sentence(paragraph, sentence: str) -> None:
    text = paragraph.text.rstrip()
    if sentence not in text:
        paragraph.text = f"{text} {sentence}".strip()


def set_table(table, headers: list[str], rows: list[list[str]]) -> None:
    while len(table.rows) < len(rows) + 1:
        table.add_row()
    while len(table.rows) > len(rows) + 1:
        table._tbl.remove(table.rows[-1]._tr)
    for j, header in enumerate(headers):
        table.cell(0, j).text = header
    for i, row in enumerate(rows, start=1):
        for j, value in enumerate(row):
            table.cell(i, j).text = str(value)


def add_table_block_after(
    document: Document, anchor, caption: str, headers, rows, note: str,
    page_break_before: bool = False,
):
    caption_p = document.add_paragraph(caption)
    caption_p.paragraph_format.page_break_before = page_break_before
    table = document.add_table(rows=1, cols=len(headers))
    if document.tables:
        try:
            table.style = document.tables[0].style
        except Exception:
            pass
    for j, header in enumerate(headers):
        table.cell(0, j).text = str(header)
    for row in rows:
        cells = table.add_row().cells
        for j, value in enumerate(row):
            cells[j].text = str(value)
    note_p = document.add_paragraph(note)
    anchor._p.addnext(caption_p._p)
    caption_p._p.addnext(table._tbl)
    table._tbl.addnext(note_p._p)
    return note_p


def insert_reference_after(document: Document, anchor_prefix: str, reference: str) -> None:
    if any(reference.split(". (")[0] in p.text for p in document.paragraphs):
        return
    anchor = find_paragraph(document, anchor_prefix)
    paragraph = document.add_paragraph(reference)
    paragraph.style = anchor.style
    anchor._p.addnext(paragraph._p)


def image_part_names(document_path: Path) -> list[str]:
    doc = Document(document_path)
    names = []
    for shape in doc.inline_shapes:
        rid = shape._inline.graphic.graphicData.pic.blipFill.blip.embed
        names.append(str(doc.part.related_parts[rid].partname).lstrip("/"))
    return names


def replace_embedded_images(document_path: Path, images: list[Path]) -> None:
    part_names = image_part_names(document_path)
    if len(part_names) != len(images):
        raise ValueError(
            f"Image count mismatch for {document_path.name}: "
            f"document={len(part_names)}, replacements={len(images)}"
        )
    replacements = {name: image.read_bytes() for name, image in zip(part_names, images)}
    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        with zipfile.ZipFile(document_path, "r") as source, zipfile.ZipFile(
            temp_path, "w", zipfile.ZIP_DEFLATED
        ) as target:
            for item in source.infolist():
                data = replacements.get(item.filename, source.read(item.filename))
                target.writestr(item, data)
        shutil.move(temp_path, document_path)
    finally:
        temp_path.unlink(missing_ok=True)


def update_main(source: Path, destination: Path) -> None:
    doc = Document(source)
    outputs = ROOT / "outputs"
    doc.core_properties.title = (
        "Transparent Screening of Instructional Support Needs in Online Learning: "
        "Evidence from ASSISTments/E-TRIALS Experiments"
    )
    doc.core_properties.author = "Zidong Zhou; Yue Meng; Kun Gao; Cheng Liu"

    covariate = find_paragraph(doc, "Pre-treatment covariates included")
    append_sentence(
        covariate,
        "Covariate balance across primary eligible comparison families is summarized in Table 3.",
    )

    software = find_paragraph(doc, "Analyses were conducted in Python")
    versions = {
        package: metadata.version(package)
        for package in [
            "pandas", "numpy", "scikit-learn", "statsmodels",
            "matplotlib", "xgboost", "lightgbm",
        ]
    }
    software_prefix = (
        f"Analyses were conducted in Python 3.11 using pandas {versions['pandas']}, "
        f"NumPy {versions['numpy']}, scikit-learn {versions['scikit-learn']}, "
        f"statsmodels {versions['statsmodels']}, matplotlib {versions['matplotlib']}, "
        f"XGBoost {versions['xgboost']}, and LightGBM {versions['lightgbm']} "
        "(Chen & Guestrin, 2016; Harris et al., 2020; Hunter, 2007; McKinney, 2010; "
        "Pedregosa et al., 2011). The submitted code archive contains a cross-platform "
        "workflow, environment and lock files, package metadata, provenance and hash "
        "manifests, figure and table manifests, sensitivity scripts, and manuscript "
        "number/output-contract checks."
    )
    software.text = (
        software_prefix
        + " The full formal run used 300 bootstrap draws, 500 fixed-policy permutations, "
        "200 refit-each-permutation draws, 100 repeated student-grouped splits, and "
        "1000 random-allocation replicates."
    )

    heterogeneity = find_paragraph(doc, "Observed subgroup effects and interaction models")
    hte = pd.read_csv(outputs / "hte_traditional" / "ols_interaction_results.csv")
    bh = hte.loc[hte["significant_bh_fdr_0_05"].astype(bool), "moderator"].tolist()
    holm = hte.loc[hte["significant_holm_0_05"].astype(bool), "moderator"].tolist()
    append_sentence(
        heterogeneity,
        "A multiplicity sensitivity across all prespecified moderator interactions "
        f"retained {len(bh)} interaction(s) under Benjamini–Hochberg FDR control and "
        f"{len(holm)} under Holm family-wise error control (Supplementary Table S14).",
    )
    table5_note = find_paragraph(doc, "Note: Interaction analyses are exploratory")
    table5_note.text = (
        "Note: Interaction analyses are exploratory. Table entries report unadjusted "
        "p values; Holm family-wise error and Benjamini–Hochberg false-discovery-rate "
        "sensitivities across the prespecified moderator family are reported in "
        "Supplementary Table S14 (Benjamini & Hochberg, 1995; Holm, 1979)."
    )

    policy = find_paragraph(doc, "Under the primary 20% treatment-share constraint")
    policy_values = pd.read_csv(outputs / "policy_learning" / "aipw_policy_value_with_bootstrap_ci.csv")
    p20 = policy_values[pd.to_numeric(policy_values["budget"], errors="coerce").eq(0.20)]
    pairwise = pd.read_csv(outputs / "policy_learning" / "policy_pairwise_differences.csv")
    pair20 = pairwise[
        pairwise["budget"].eq(0.20) & pairwise["policy_a_family"].eq("ml_targeted")
    ]
    def prow(family: str):
        return p20.loc[p20["policy_family"].eq(family)].iloc[0]
    ml, low, rnd = prow("ml_targeted"), prow("low_prior"), prow("random")
    analysis_data = pd.read_csv(outputs / "policy_learning" / "policy_three_way_analysis_dataset.csv")
    n_eval = int(analysis_data["analysis_split"].astype(str).eq("evaluation").sum())
    ml_random = pair20.loc[pair20["policy_b_family"].eq("random")].iloc[0]
    ml_low = pair20.loc[pair20["policy_b_family"].eq("low_prior")].iloc[0]
    policy.text = (
        "Under the primary 20% treatment-share constraint in the direction-confirmed "
        f"sample, the low-prior transparent rule estimated a gain of {low['incremental_gain_vs_none']:.3f} "
        f"SD (95% CI, {low['incremental_ci_low']:.3f} to {low['incremental_ci_high']:.3f}), "
        f"while the ML-targeted rule estimated {ml['incremental_gain_vs_none']:.3f} SD "
        f"(95% CI, {ml['incremental_ci_low']:.3f} to {ml['incremental_ci_high']:.3f}). "
        f"Expected random allocation estimated {rnd['incremental_gain_vs_none']:.3f} SD "
        f"(95% CI, {rnd['incremental_ci_low']:.3f} to {rnd['incremental_ci_high']:.3f}). "
        "Pairwise bootstrap comparisons did not establish ML superiority: ML minus "
        f"random was {ml_random['difference_in_incremental_gain']:.3f} SD "
        f"(95% CI, {ml_random['ci_low']:.3f} to {ml_random['ci_high']:.3f}), and ML "
        f"minus low-prior was {ml_low['difference_in_incremental_gain']:.3f} SD "
        f"(95% CI, {ml_low['ci_low']:.3f} to {ml_low['ci_high']:.3f}). Figure 5 shows "
        "the capacity-limited screening curve, and Table 8 reports the primary held-out "
        "screening-rule value estimates. Supplementary Table S5 provides the compact "
        "primary-budget pairwise bootstrap comparisons."
    )
    loeo = find_paragraph(doc, "Leave-one-experiment-out validation")
    loeo_summary = pd.read_csv(outputs / "generalization" / "leave_one_experiment_out_summary.csv").iloc[0]
    loeo.text = (
        "Leave-one-experiment-out validation in the primary direction-confirmed sample "
        "was suggestive but limited by the smaller experiment count. The ML-targeted "
        f"policy showed positive incremental gain in {int(round(loeo_summary['positive_share'] * loeo_summary['heldout_experiments']))} "
        f"of {int(loeo_summary['heldout_experiments'])} held-out experiments, with a mean "
        f"gain of {loeo_summary['mean_incremental_gain']:.3f} SD. These diagnostics are "
        "exploratory transport checks rather than evidence of uniform generalization. "
        "The experiment-specific primary LOEO rows are reported in Supplementary Table S6; "
        "Supplementary Table S6B reports a secondary expanded recorded-direction LOEO "
        "that is explicitly coding-assumption-dependent."
    )

    cate = pd.read_csv(outputs / "causal_ml" / "cate_model_comparison.csv")
    max_corr = float(cate["corr_with_dr_score"].max())
    find_paragraph(doc, "CATE model diagnostics supported only weak").text = (
        "CATE model diagnostics supported only weak unit-level pseudo-outcome correlations. "
        f"The highest observed correlation with the doubly robust pseudo-outcome was {max_corr:.3f} "
        "in the primary direction-confirmed sample. This is not evidence for precise "
        "unit-level causal prediction. The models are therefore interpreted as noisy "
        "benefit-ranking functions, with transparent alternatives retained as serious comparators."
    )
    gates = pd.read_csv(outputs / "cate_validation" / "gates_results.csv")
    low_gate = gates.sort_values("order").iloc[0]
    high_gate = gates.sort_values("order").iloc[-1]
    find_paragraph(doc, "Grouped validation did not show").text = (
        "Grouped validation did not show a reliable monotone gradient across predicted-benefit "
        f"groups. The very high predicted-benefit group had an observed effect of {high_gate['coef']:.3f} "
        f"SD, whereas the very low group also had a positive observed effect of {low_gate['coef']:.3f} "
        "SD; intermediate groups were non-monotone. Supplementary AIPW grouped validation "
        "was likewise non-monotone. Figure 4, Table 6, and Table 7 summarize the main "
        "diagnostics; Supplementary Table S8 and Figure S1 provide AIPW and decile diagnostics."
    )
    repeated = pd.read_csv(outputs / "reviewer_sensitivity" / "S10_repeated_split_stability_summary.csv").iloc[0]
    find_paragraph(doc, "The fixed-policy permutation diagnostic").text = (
        "The fixed-policy permutation diagnostic was consistent with a held-out fixed-rule "
        "signal, but it does not refit the learning algorithm. The 200-draw refit-each-permutation "
        f"diagnostic yielded an empirical right-tail p value of "
        f"{pd.read_csv(outputs / 'reviewer_sensitivity' / 'S9_refit_each_permutation_diagnostic.csv').iloc[0]['right_tail_p_value']:.4f}. "
        f"Across {int(repeated['n_splits'])} repeated student-grouped splits, ML gain was "
        f"positive in {repeated['ml_gain_positive_rate']:.0%} of splits, exceeded expected random "
        f"allocation in {repeated['ml_minus_random_positive_rate']:.0%}, and exceeded the low-prior "
        f"rule in {repeated['ml_minus_low_prior_positive_rate']:.0%}. These results support "
        "exploratory screening stability, not ML superiority. Figure 6 and Table 8 report "
        "the primary inference; Supplementary Tables S9, S10, S12, and S13 and Figures S2–S4 "
        "report the reviewer-facing robustness summaries."
    )

    # Refresh the main model, GATES, policy, and LOEO tables from the formal outputs.
    table6_rows = [[
        str(r["model"]), f"{r['mean_cate']:.3f}", f"{r['sd_cate']:.3f}",
        f"{r['p90_minus_p10']:.3f}", f"{r['corr_with_dr_score']:.3f}",
    ] for _, r in cate.iterrows()]
    set_table(doc.tables[5], ["Model", "Mean CATE", "SD CATE", "P90-P10", "Correlation with DR pseudo-outcome"], table6_rows)
    table7_rows = [[
        str(r["gate"]), str(int(r["n"])), f"{r['mean_predicted_cate']:.3f}",
        f"{r['coef']:.3f}", f"{r['ci_low']:.3f} to {r['ci_high']:.3f}",
    ] for _, r in gates.sort_values("order").iterrows()]
    set_table(doc.tables[6], ["Predicted-benefit group", "n", "Mean predicted CATE", "Observed effect (SD)", "95% CI"], table7_rows)
    policy_rows = []
    labels = {
        "random": "Expected random", "low_prior": "Low-prior rule",
        "low_class": "Low-class-prior rule",
        "opportunity_zone_priority": "Opportunity-zone-priority rule",
        "ml_targeted": "ML-targeted rule",
    }
    for family in ["random", "low_prior", "low_class", "opportunity_zone_priority", "ml_targeted"]:
        r = prow(family)
        policy_rows.append([
            labels[family], f"{r['treatment_share']:.3f}",
            f"{r['policy_value']:.3f} ({r['ci_low']:.3f} to {r['ci_high']:.3f})",
            f"{r['incremental_gain_vs_none']:.3f} ({r['incremental_ci_low']:.3f} to {r['incremental_ci_high']:.3f})",
            str(n_eval),
        ])
    for label, row in [("ML - expected random", ml_random), ("ML - low-prior rule", ml_low)]:
        policy_rows.append([
            label, "0.200", "Pairwise contrast",
            f"{row['difference_in_incremental_gain']:.3f} ({row['ci_low']:.3f} to {row['ci_high']:.3f})",
            str(int(row["n_eval_rows"])),
        ])
    set_table(doc.tables[7], ["Policy or contrast", "Treatment share", "Policy value", "Gain vs. none", "n eval"], policy_rows)

    replace_text(doc, "lightweight refit-each-permutation diagnostic", "refit-each-permutation diagnostic")
    replace_text(doc, "precise individualized causal prediction", "precise unit-level causal prediction")
    replace_text(doc, "precise individual treatment-effect prediction", "precise unit-level treatment-effect prediction")
    replace_text(doc, "individualized treatment-effect prediction", "unit-level treatment-effect prediction")
    replace_text(doc, "individualized algorithmic deployment", "automated algorithmic allocation")
    replace_text(doc, "individualized algorithmic instructional-support allocation", "automated instructional-support allocation")
    replace_text(doc, "cost-effectiveness analyses", "completion- and ordinal-cost-adjusted utility analyses")
    replace_text(doc, "prospective personalization evidence", "prospective allocation evidence")
    replace_text(doc, "prospective personalization", "prospective allocation")
    replace_text(doc, "ML-targeted rule", "ML-ranked rule")

    supplement_list = find_paragraph(doc, "Supplementary Materials:")
    replace_text(
        doc,
        "Table S6, leave-one-experiment-out diagnostics;",
        "Table S6, primary leave-one-experiment-out diagnostics; Table S6B, secondary expanded-sample coding-assumption-dependent leave-one-experiment-out diagnostics;",
    )
    replace_text(
        doc,
        "Table S13, integrated 11-module robustness and sensitivity summary;",
        "Table S13, integrated 11-module robustness and sensitivity summary; Table S14, moderator multiplicity sensitivity;",
    )

    insert_reference_after(
        doc,
        "Bang, H., & Robins",
        "Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: "
        "A practical and powerful approach to multiple testing. Journal of the Royal "
        "Statistical Society: Series B (Methodological), 57(1), 289–300. "
        "https://doi.org/10.2307/2346101",
    )
    insert_reference_after(
        doc,
        "Holmes, W.",
        "Holm, S. (1979). A simple sequentially rejective multiple test procedure. "
        "Scandinavian Journal of Statistics, 6(2), 65–70. "
        "https://doi.org/10.2307/4615733",
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    doc.save(destination)
    images = [
        outputs / "main_figures" / f"Figure{i}_{suffix}.png"
        for i, suffix in [
            (1, "treatment_taxonomy_and_sample_size"),
            (2, "average_effects_and_meta_analysis"),
            (3, "prior_performance_heterogeneity"),
            (4, "cate_model_comparison_and_gates"),
            (5, "budget_constrained_policy_values"),
            (6, "policy_inference_and_permutation"),
            (7, "generalization_and_equity_audit"),
        ]
    ]
    replace_embedded_images(destination, images)


def update_supplement(source: Path, destination: Path) -> None:
    doc = Document(source)
    outputs = ROOT / "outputs"
    doc.core_properties.title = (
        "Supplementary Materials: Transparent Screening of Instructional Support Needs "
        "in Online Learning"
    )
    doc.core_properties.author = "Zidong Zhou; Yue Meng; Kun Gao; Cheng Liu"
    reviewer = outputs / "reviewer_sensitivity"
    pairwise = pd.read_csv(outputs / "policy_learning" / "policy_pairwise_differences.csv")
    s5 = pairwise[
        pairwise["budget"].eq(0.20)
        & pairwise["policy_a_family"].eq("ml_targeted")
        & pairwise["policy_b_family"].isin(
            ["treat_none", "random", "low_prior", "low_class", "opportunity_zone_priority"]
        )
    ]
    names = {
        "treat_none": "ML - treat none", "random": "ML - random",
        "low_prior": "ML - low prior", "low_class": "ML - low class prior",
        "opportunity_zone_priority": "ML - opportunity-zone priority",
    }
    set_table(doc.tables[4], ["Contrast", "Difference", "95% CI", "p", "n eval", "Boot. draws"], [[
        names[r["policy_b_family"]], f"{r['difference_in_incremental_gain']:.3f}",
        f"{r['ci_low']:.3f} to {r['ci_high']:.3f}", f"{r['p_value']:.3f}",
        str(int(r["n_eval_rows"])), str(int(r["n_boot"])),
    ] for _, r in s5.iterrows()])

    s6 = pd.read_csv(outputs / "generalization" / "leave_one_experiment_out_results.csv")
    set_table(doc.tables[5], ["Held-out exp.", "n", "Treated/control", "Gain vs none", "Policy value CI", "Positive"], [[
        str(r["heldout_experiment"]), str(int(r["n"])),
        f"{int(r['n_treated_observed'])}/{int(r['n_control_observed'])}",
        f"{r['incremental_gain_vs_none']:.3f}",
        f"{r['ci_low']:.3f} to {r['ci_high']:.3f}",
        str(bool(r["positive_incremental_gain"])),
    ] for _, r in s6.iterrows()])

    s8 = pd.read_csv(reviewer / "S8_aipw_gates_validation.csv")
    set_table(doc.tables[7], ["GATE group", "Order", "n", "Mean CATE", "AIPW effect (95% CI)"], [[
        str(r["gate"]), str(int(r["order"])), str(int(r["n"])),
        f"{r['mean_predicted_cate']:.3f}",
        f"{r['aipw_effect_sd']:.3f} ({r['ci_low']:.3f} to {r['ci_high']:.3f})",
    ] for _, r in s8.iterrows()])

    s9 = pd.read_csv(reviewer / "S9_refit_each_permutation_diagnostic.csv")
    observed = s9.loc[s9["replicate"].astype(str).eq("observed")].iloc[0]
    null = pd.to_numeric(
        s9.loc[~s9["replicate"].astype(str).eq("observed"), "incremental_gain_vs_none"],
        errors="coerce",
    ).dropna()
    s9_rows = [
        ["Observed policy gain", f"{observed['incremental_gain_vs_none']:.3f}"],
        ["Permutation draws", f"{len(null)}"],
        ["Right-tail p value", f"{observed['right_tail_p_value']:.4f}"],
        ["Null mean", f"{null.mean():.3f}"],
        ["Null 2.5th percentile", f"{null.quantile(0.025):.3f}"],
        ["Null 97.5th percentile", f"{null.quantile(0.975):.3f}"],
    ]
    set_table(doc.tables[8], ["Diagnostic", "Value"], s9_rows)
    find_paragraph(doc, "Table S9.").text = "Table S9. Refit-each-permutation diagnostic."
    find_paragraph(doc, "Note: This reviewer's diagnostic used").text = (
        f"This reviewer diagnostic used {len(null)} refit permutations. It complements, "
        "but does not replace, the primary fixed-policy permutation analysis."
    )

    s10 = pd.read_csv(reviewer / "S10_repeated_split_stability_summary.csv").iloc[0]
    s10_rows = [[
        f"{int(s10['n_splits'])}",
        f"{s10['ml_gain_mean']:.3f}",
        f"{s10['ml_gain_sd']:.3f}",
        f"{s10['ml_gain_iqr_low']:.3f} to {s10['ml_gain_iqr_high']:.3f}",
        f"{s10['ml_gain_positive_rate']:.3f}",
        f"{s10['ml_minus_random_positive_rate']:.3f}",
        f"{s10['ml_minus_low_prior_positive_rate']:.3f}",
    ]]
    set_table(
        doc.tables[9],
        [
            "Splits", "ML gain mean", "ML gain SD", "ML gain IQR",
            "ML positive rate", "ML > random rate", "ML > low-prior rate",
        ],
        s10_rows,
    )
    find_paragraph(doc, "Note: Repeated-split diagnostics").text = (
        f"Across {int(s10['n_splits'])} student-grouped splits, ML gains were summarized "
        "as a stability distribution. These results assess exploratory ranking stability "
        "and do not establish ML superiority over transparent rules."
    )

    s11 = pd.read_csv(reviewer / "S11_completion_cost_utility_sensitivity.csv")
    idx = s11.groupby(["lambda_completion", "gamma_cost"])["net_utility"].idxmax()
    best = s11.loc[idx, ["lambda_completion", "gamma_cost", "policy_family", "net_utility"]]
    ml = s11[s11["policy_family"].eq("ml_targeted")][["lambda_completion", "gamma_cost", "net_utility"]]
    low = s11[s11["policy_family"].eq("low_prior")][["lambda_completion", "gamma_cost", "net_utility"]]
    merged = best.merge(ml, on=["lambda_completion", "gamma_cost"], suffixes=("_best", "_ml"))
    merged = merged.merge(low, on=["lambda_completion", "gamma_cost"]).rename(columns={"net_utility": "net_utility_low"})
    set_table(doc.tables[10], ["lambda", "gamma", "Best policy", "Best net utility", "ML net utility", "Low-prior net utility"], [[
        f"{r['lambda_completion']:.2f}", f"{r['gamma_cost']:.3f}", str(r["policy_family"]),
        f"{r['net_utility_best']:.3f}", f"{r['net_utility_ml']:.3f}", f"{r['net_utility_low']:.3f}",
    ] for _, r in merged.iterrows()])

    s12 = pd.read_csv(reviewer / "S12_transparent_rule_competitiveness.csv")
    set_table(doc.tables[11], ["Policy family", "Policy", "Gain vs none (95% CI)", "ML minus rule (95% CI)", "Interpretation", "Tree fidelity"], [[
        str(r["policy_family"]), str(r["policy"]),
        (f"{r['incremental_gain_vs_none']:.3f} ({r['incremental_ci_low']:.3f} to {r['incremental_ci_high']:.3f})"
         if pd.notna(r["incremental_ci_low"]) else f"{r['incremental_gain_vs_none']:.3f}"),
        (f"{r['ml_minus_this_rule']:.3f} ({r['ml_minus_ci_low']:.3f} to {r['ml_minus_ci_high']:.3f})"
         if pd.notna(r.get("ml_minus_this_rule")) else ""),
        str(r["complexity"]),
        (f"{r['tree_fidelity_to_ml_targeting']:.3f}" if pd.notna(r["tree_fidelity_to_ml_targeting"]) else ""),
    ] for _, r in s12.iterrows()])

    s6b = pd.read_csv(
        outputs / "generalization" / "leave_one_experiment_out_results_expanded_secondary.csv"
    )
    s6b_rows = []
    for _, row in s6b.iterrows():
        s6b_rows.append([
            str(row["heldout_experiment"]),
            str(int(row["n"])),
            f"{int(row['n_treated_observed'])}/{int(row['n_control_observed'])}",
            f"{row['incremental_gain_vs_none']:.3f}",
            f"{row['ci_low']:.3f} to {row['ci_high']:.3f}",
            str(bool(row["positive_incremental_gain"])),
        ])
    s6_anchor = find_paragraph(doc, "Note: LOEO diagnostics are exploratory")
    add_table_block_after(
        doc,
        s6_anchor,
        "Table S6B. Secondary expanded recorded-direction LOEO diagnostics.",
        ["Held-out exp.", "n", "Treated/control", "Gain vs none", "Policy value 95% CI", "Positive"],
        s6b_rows,
        "This secondary analysis uses the expanded recorded-direction sample and is "
        "coding-assumption-dependent; it does not replace the primary direction-confirmed LOEO.",
    )

    hte = pd.read_csv(outputs / "hte_traditional" / "ols_interaction_results.csv")
    s14_rows = []
    for _, row in hte.iterrows():
        moderator_label = str(row["moderator"]).replace("_", " ")
        if moderator_label == "opportunity zone":
            moderator_label = str(row["term"]).replace("treatment_x_opportunity_zone_", "opportunity zone: ")
        s14_rows.append([
            moderator_label,
            f"{row['coef']:.3f}",
            f"{row['p_value']:.3f}",
            f"{row['p_value_holm']:.3f}",
            f"{row['p_value_bh_fdr']:.3f}",
            str(bool(row["significant_holm_0_05"])),
            str(bool(row["significant_bh_fdr_0_05"])),
        ])
    s13_note = find_paragraph(doc, "Note: The complete machine-readable files")
    add_table_block_after(
        doc,
        s13_note,
        "Table S14. Moderator-interaction multiplicity sensitivity.",
        ["Moderator", "Coef.", "Raw p", "Holm p", "BH-FDR p", "Holm < .05", "BH < .05"],
        s14_rows,
        "Holm controls the family-wise error rate and Benjamini–Hochberg controls the "
        "false discovery rate across the prespecified moderator-interaction family.",
        page_break_before=True,
    )

    replace_text(doc, "completion-cost utility sensitivity", "completion- and ordinal-cost-adjusted utility sensitivity")
    destination.parent.mkdir(parents=True, exist_ok=True)
    doc.save(destination)
    images = [
        outputs / "supplementary_figures" / name
        for name in [
            "FigureS1_CATE_decile_validation.png",
            "FigureS2_repeated_split_distribution.png",
            "FigureS3_net_utility_sensitivity.png",
            "FigureS4_transparent_rule_competitiveness.png",
        ]
    ]
    replace_embedded_images(destination, images)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, required=True)
    parser.add_argument(
        "--outdir", type=Path, default=ROOT / "manuscript" / "submission_ready"
    )
    args = parser.parse_args()
    update_main(args.main.resolve(), args.outdir / "Main_Manuscript_Submission_Ready.docx")
    update_supplement(
        args.supplement.resolve(),
        args.outdir / "Supplementary_Materials_Submission_Ready.docx",
    )
    print(f"Updated submission documents in {args.outdir}")


if __name__ == "__main__":
    main()
