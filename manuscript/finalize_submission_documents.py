from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Pt


MAIN_TITLE = (
    "Transparent Screening of Instructional Support Needs in Online Learning: "
    "Evidence from ASSISTments/E-TRIALS Experiments"
)
SUPPLEMENT_TITLE = (
    "Supplementary Materials: Transparent Screening of Instructional Support Needs "
    "in Online Learning"
)
AUTHORS = "Zidong Zhou; Yue Meng; Kun Gao; Cheng Liu"
ROOT = Path(__file__).resolve().parents[1]


def iter_paragraphs(document: Document):
    yield from document.paragraphs
    for section in document.sections:
        yield from section.header.paragraphs
        yield from section.footer.paragraphs
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                yield from cell.paragraphs


def replace_all(document: Document, old: str, new: str) -> None:
    for paragraph in iter_paragraphs(document):
        if old in paragraph.text:
            paragraph.text = paragraph.text.replace(old, new)


def set_startswith(document: Document, prefix: str, text: str) -> None:
    for paragraph in iter_paragraphs(document):
        if paragraph.text.strip().startswith(prefix):
            paragraph.text = text
            return
    raise ValueError(f"Paragraph not found: {prefix}")


def upsert_after(document: Document, anchor_prefix: str, paragraph_prefix: str, text: str) -> None:
    for paragraph in iter_paragraphs(document):
        if paragraph.text.strip().startswith(paragraph_prefix):
            paragraph.text = text
            return
    for paragraph in document.paragraphs:
        if paragraph.text.strip().startswith(anchor_prefix):
            new_paragraph = document.add_paragraph(style=paragraph.style)
            paragraph._p.addnext(new_paragraph._p)
            new_paragraph.text = text
            return
    raise ValueError(f"Anchor paragraph not found: {anchor_prefix}")


def finalize_main(path: Path) -> None:
    document = Document(path)
    document.core_properties.title = MAIN_TITLE
    document.core_properties.subject = "Transparent retrospective support-needs screening"
    document.core_properties.author = AUTHORS

    replace_all(document, "Academic Support Needs", "Instructional Support Needs")
    replace_all(document, "Academic support needs", "Instructional support needs")
    replace_all(document, "academic support needs", "instructional support needs")
    replace_all(document, "academic-support", "instructional-support")
    replace_all(document, "ML-targeted rule", "ML-ranked screening rule")
    replace_all(document, "Chernozhukov et al., 2018b", "Chernozhukov et al., 2025")
    replace_all(document, "Chernozhukov et al., 2018a", "Chernozhukov et al., 2018")

    set_startswith(
        document,
        "Zidong Zhou1,*,",
        "Zidong Zhou1,*, Yue Meng2, Kun Gao3 and Cheng Liu4",
    )
    upsert_after(
        document,
        "3\tSchool of Culture and Tourism",
        "4\tSchool of Digital Business",
        "4\tSchool of Digital Business, Jiangsu Vocational Institute of Commerce, "
        "Nanjing 211168, Jiangsu, China",
    )

    set_startswith(
        document,
        "Online learning platforms record",
        "Online learning platforms record early behavioral signals relevant to students' "
        "instructional support needs in online assignments. This retrospective secondary "
        "analysis examined public, deidentified ASSISTments/E-TRIALS comparisons between "
        "answer-only feedback and tutoring-based instructional support in online mathematics "
        "learning. We framed the problem as transparent support-needs screening under limited "
        "capacity and treatment-direction uncertainty. The primary analysis used a "
        "direction-confirmed sample in which public condition metadata supported the "
        "answer-only-versus-support contrast (3004 observations from 2087 students across 11 "
        "experiment-pair records and five randomized experiments). Richer support formats were "
        "associated with an average learning-effect estimate of about 0.205 SD. Expanded "
        "recorded-direction conclusions depended on treatment-direction assumptions. Lower "
        "prior correctness provided the clearest interpretable screening signal, although "
        "multiplicity-adjusted moderator evidence was limited. Conditional average treatment "
        "effect models showed weak individual-level signal, and machine-learning rankings did "
        "not clearly outperform transparent low-prior-performance rules. Richer support was "
        "also associated with lower assignment completion, indicating a performance-persistence "
        "trade-off. The findings support transparent retrospective evaluation of candidate "
        "instructional-support rules under limited capacity.",
    )
    set_startswith(
        document,
        "Keywords:",
        "Keywords: instructional support needs; online learning; ASSISTments; E-TRIALS; "
        "learning analytics; behavioral traces; scaffolding; transparent screening; "
        "mathematics education",
    )
    set_startswith(
        document,
        "This article examines eligible ASSISTments/E-TRIALS",
        "This article examines eligible ASSISTments/E-TRIALS support-format comparisons as a "
        "retrospective study of behavioral responses to richer instructional support under "
        "explicit coding and capacity constraints. The analysis focuses on how observable "
        "learning histories relate to responses to hints, examples, scaffolding, and video-based "
        "explanations. Its main contribution is to evaluate whether transparent behavioral "
        "screening rules can identify useful group-level support signals without relying on "
        "unverifiable individual-level CATE predictions. Four questions organize the analysis:",
    )
    set_startswith(
        document,
        "Online learning platforms increasingly make instructional support observable",
        "Online learning platforms increasingly make instructional support observable while "
        "students work through assignments. During routine practice, these systems record prior "
        "correctness, completed practice, and persistence across earlier tasks. Such traces are "
        "not direct measures of motivation, cognitive load, or need, but they make a more targeted "
        "behavioral question possible: when hints, examples, scaffolding, or video explanations "
        "cannot be supplied everywhere, which student-assignment contexts should be prioritized "
        "for further evaluation or pilot support? Reviews of learning analytics interventions "
        "show how platform log data can inform instructional action, while also documenting "
        "variation in how "
        "these interventions are designed and evaluated (Pan et al., 2024).",
    )
    set_startswith(
        document,
        "This question differs from estimating whether an instructional format works on average",
        "This question differs from estimating whether an instructional format works on average. "
        "Average treatment effects describe aggregate improvement, but they do not show whether "
        "limited support should be directed toward students with weaker prior performance, "
        "particular classrooms, or groups identified by machine-learning rankings. The present "
        "study therefore treats instructional-support screening as a transparent retrospective "
        "evidence problem. It asks whether public ASSISTments/E-TRIALS experiments contain enough "
        "behavioral signal to evaluate candidate group-level screening rules while accounting for "
        "treatment-direction uncertainty, weak individual prediction, and completion costs.",
    )
    set_startswith(
        document,
        "ASSISTments provides a practical setting for this analysis",
        "ASSISTments provides a practical setting for this analysis because it combines routine "
        "online mathematics practice with minimally invasive randomized research (Heffernan & "
        "Heffernan, 2014; Roschelle et al., 2016; Selent et al., 2016). The experiments analyzed "
        "here come from ASSISTments and the public common-trends/E-TRIALS data infrastructure "
        "described by Prihar and colleagues (Prihar et al., 2022a; Prihar et al., 2022b).",
    )
    set_startswith(
        document,
        "Causal inference and machine learning provide",
        "Causal inference and machine learning provide complementary tools for this problem. "
        "Randomized experiments support average treatment-effect estimation under known "
        "assignment mechanisms (Athey & Imbens, 2017; Holland, 1986; Imbens & Rubin, 2015; "
        "Rubin, 1974). Machine-learning estimators can examine heterogeneous effects (Athey & "
        "Imbens, 2016; Athey et al., 2019; Chernozhukov et al., 2018; Chernozhukov et al., 2025; "
        "K\u00fcnzel et al., 2019; Nie & Wager, 2021; Wager & Athey, 2018). Because CATE "
        "estimates can be noisy, this study evaluates them as group-level ranking functions and "
        "compares them with transparent behavioral rules.",
    )
    set_startswith(
        document,
        "RQ4.",
        "RQ4. How sensitive are these findings to treatment-direction coding and "
        "cross-experiment transfer?",
    )
    set_startswith(
        document,
        "The primary outcome was normalized_student_learning",
        "The primary outcome was normalized_student_learning from the official processed "
        "dataset, with effects reported in standard-deviation units. Because outcome "
        "construction was inherited from the public processed file, the analysis targets the "
        "processed row-level learning outcome rather than item-level mastery or latent skill "
        "acquisition. The analysis did not reconstruct item-level scoring or impute outcomes "
        "beyond the processed dataset. Assignment completion was excluded from primary CATE and "
        "screening-rule predictors because it may occur after treatment assignment. Completion "
        "was analyzed separately as a persistence outcome.",
    )
    set_startswith(
        document,
        "Average effects were estimated using raw differences",
        "Average effects were estimated using raw differences in means, ordinary least squares "
        "(OLS), experiment fixed effects, covariate-adjusted OLS, cluster-robust standard errors, "
        "mixed-effects models, and random-effects meta-analysis. These estimators separate "
        "descriptive contrasts, regression adjustment, cluster uncertainty, and experiment-level "
        "heterogeneity. Cluster-robust estimates with five experiment clusters are reported "
        "descriptively and are not treated as the sole basis for inference. Moderator analyses "
        "followed randomized-trial interaction logic. Bootstrap intervals, cluster-robust "
        "inference, random-effects synthesis, and doubly robust screening-rule scores followed "
        "standard resampling, meta-analytic, and semiparametric estimation principles (Bang & "
        "Robins, 2005; Cameron & Miller, 2015; DerSimonian & Laird, 1986; Efron & Tibshirani, "
        "1993; Imbens & Rubin, 2015; Kraemer et al., 2002).",
    )
    set_startswith(
        document,
        "Screening-rule values were estimated",
        "Screening-rule values were estimated on a held-out evaluation split using AIPW and IPW "
        "estimators. The ranking model was trained on a student-grouped training split within "
        "the primary direction-confirmed sample. The ML-ranked screening rule prioritized richer "
        "support formats for the top 20% of evaluation observations by predicted benefit. "
        "Comparator rules included treat-none, expected random prioritization, low-prior-performance, "
        "low-class-prior, and opportunity-zone-priority rules. Student-cluster bootstrap samples "
        "were used for pairwise uncertainty. The exact split seed, nuisance-model specifications, "
        "and output contracts are documented in Supplementary Code S1.",
    )

    loeo_summary = pd.read_csv(
        ROOT / "outputs" / "generalization" / "leave_one_experiment_out_summary.csv"
    ).iloc[0]
    loeo_mean = float(loeo_summary["mean_incremental_gain"])
    loeo_count = int(loeo_summary["heldout_experiments"])
    loeo_positive = int(round(float(loeo_summary["positive_share"]) * loeo_count))
    set_startswith(
        document,
        "Leave-one-experiment-out validation",
        "Leave-one-experiment-out validation in the primary direction-confirmed sample was "
        f"suggestive but limited by the small number of experiments. The ML-ranked screening "
        f"rule showed positive incremental gain in {loeo_positive} of {loeo_count} held-out "
        f"experiments, with a mean gain of {loeo_mean:.3f} SD. These diagnostics assess "
        "cross-experiment transfer rather than uniform generalization. The experiment-specific "
        "primary LOEO rows are reported in Supplementary Table S6; Supplementary Table S6B "
        "reports the coding-assumption-dependent expanded analysis.",
    )
    for table in document.tables:
        for row in table.rows:
            if row.cells and row.cells[0].text.strip() == "Mean incremental gain":
                row.cells[1].text = f"{loeo_mean:.3f} SD"

    set_startswith(
        document,
        "The transparent support-screening results",
        "The transparent support-screening results show that the low-prior rule was essentially "
        "tied with the ML-ranked rule at the primary 20% budget. Their estimated gains were "
        "0.133 and 0.135 SD, respectively, and the ML-minus-low-prior bootstrap interval crossed "
        "zero. Repeated-split analyses reached the same practical conclusion: ML gains were "
        "usually positive relative to random prioritization, but the advantage over the "
        "transparent rule varied across splits. The low-prior rule is therefore a credible, "
        "interpretable alternative when support capacity is limited. Prospective studies can "
        "test whether ML ranking adds a consistent benefit in local learning settings.",
    )
    set_startswith(
        document,
        "The primary direction-confirmed sample included five experiments",
        "The primary direction-confirmed sample included five experiments, 11 experiment-pair "
        "records, and five comparison families rather than the full E-TRIALS collection. This "
        "restriction improves confidence in treatment direction but reduces experiment coverage "
        "and power for CATE and screening-rule analyses. The primary outcome is the normalized "
        "learning measure supplied in the public processed file, so it does not provide item-level "
        "mastery or cognitive-process measures. Eight records requiring manual confirmation remain "
        "in the expanded sensitivity analyses but do not define the primary estimand. Balance "
        "diagnostics are descriptive, and inference with five experiment clusters is necessarily "
        "limited.",
    )
    upsert_after(
        document,
        "The primary direction-confirmed sample included five experiments",
        "The modeling results also have clear limits.",
        "The modeling results also have clear limits. CATE pseudo-outcome correlations were "
        "small, grouped validation was non-monotone, and cross-experiment transfer was assessed "
        "with only five direction-confirmed experiments. The cost index was ordinal rather than "
        "a direct measure of money, time, staffing, or student burden. The completion and cost "
        "analyses should therefore be read as implementation scenarios. Prospective local trials "
        "with protocol-confirmed treatment coding and direct completion and cost measures are the "
        "next test of these screening rules.",
    )
    set_startswith(
        document,
        "Randomized online educational experiments can inform",
        "Randomized online educational experiments can inform transparent screening of "
        "instructional support needs beyond average-effect estimation. In the primary "
        "direction-confirmed ASSISTments/E-TRIALS subset, richer support formats were associated "
        "with higher normalized learning outcomes and lower assignment completion. Lower prior "
        "correctness provided the clearest interpretable screening signal. ML ranking also "
        "identified positive capacity-limited gains, but it did not improve reliably on the "
        "transparent low-prior rule. Together, these results support transparent, group-level "
        "screening as a practical basis for prospective local testing, with learning and "
        "completion evaluated jointly.",
    )
    set_startswith(
        document,
        "The study connects instructional theory",
        "The study connects instructional theory, randomized platform experiments, and "
        "capacity-limited screening. It suggests that routine learning histories can support "
        "useful group-level screening analyses even when individual CATE estimates are weak. The comparison "
        "between ML ranking and a transparent low-prior rule also clarifies that additional "
        "model complexity added little in this primary direction-confirmed setting. This "
        "combination of positive learning effects, weak individual prediction, and lower "
        "completion defines the main behavioral result.",
    )

    set_startswith(
        document,
        "The study also raises behavioral and ethical questions.",
        "The study also raises behavioral and ethical questions. Prioritizing richer instructional "
        "support could improve resource use, but it could also stigmatize students, reduce agency, "
        "or rely too heavily on noisy prior-performance histories. Any rule should remain "
        "teacher-reviewable and should not be used to restrict students' opportunities. Evaluation "
        "should therefore address transparency, contestability, fairness, student burden, and local "
        "feasibility alongside predictive or causal accuracy (Baker & Hawn, 2022; Fu & Weng, 2024; "
        "Holmes et al., 2022).",
    )

    set_startswith(
        document,
        "Chernozhukov, V., Demirer, M., Duflo, E., &",
        "Chernozhukov, V., Demirer, M., Duflo, E., & Fern\u00e1ndez-Val, I. (2025). "
        "Fisher\u2013Schultz Lecture: Generic machine learning inference on heterogeneous "
        "treatment effects in randomized experiments, with an application to immunization in "
        "India. Econometrica, 93(4), 1121\u20131164. https://doi.org/10.3982/ECTA19303",
    )
    set_startswith(
        document,
        "Chernozhukov, V., Chetverikov, D., Demirer, M.",
        "Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., "
        "& Robins, J. (2018). Double/debiased machine learning for treatment and structural "
        "parameters. The Econometrics Journal, 21(1), C1-C68. "
        "https://doi.org/10.1111/ectj.12097",
    )
    upsert_after(
        document,
        "Efron, B., & Tibshirani",
        "Fu, Y., & Weng, Z.",
        "Fu, Y., & Weng, Z. (2024). Navigating the ethical terrain of AI in education: "
        "A systematic review on framing responsible human-centered AI practices. Computers "
        "and Education: Artificial Intelligence, 7, Article 100306. "
        "https://doi.org/10.1016/j.caeai.2024.100306",
    )
    upsert_after(
        document,
        "Nie, X., & Wager",
        "Pan, Z., Biegley, L., Taylor, A., & Zheng, H.",
        "Pan, Z., Biegley, L., Taylor, A., & Zheng, H. (2024). A systematic review of "
        "learning analytics incorporated instructional interventions on learning management "
        "systems. Journal of Learning Analytics, 11(2), 52-72. "
        "https://doi.org/10.18608/jla.2023.8093",
    )

    set_startswith(
        document,
        "The held-out screening-rule permutation diagnostic",
        "The held-out screening-rule permutation diagnostic was consistent with a fixed-rule signal. The "
        "200-draw refit-each-permutation analysis yielded an empirical right-tail p value of "
        "0.0050. Across 100 repeated student-grouped splits, ML gain was positive in 98% of "
        "splits and exceeded expected random screening in 84%. It exceeded the low-prior rule "
        "in 53%, indicating stable gains relative to random allocation but no consistent "
        "advantage over the transparent comparator. Figure 6 and Table 8 report the primary "
        "inference; Supplementary Tables S9, S10, S12, and S13 and Figures S2-S4 report the "
        "robustness analyses.",
    )
    set_startswith(
        document,
        "Figure 6.",
        "Figure 6. Pairwise inference and held-out screening-rule permutation diagnostic under "
        "the primary 20% capacity limit. (a) Differences between the ML-ranked screening rule "
        "and comparators with 95% bootstrap intervals. (b) Permutation distribution for the "
        "fixed learned rule. ML = machine learning; OZ = opportunity zone; SD = standard deviation.",
    )
    set_startswith(
        document,
        "The rule-comparison modules",
        "The rule-comparison modules produced positive capacity-limited gains across several "
        "treatment-share constraints. Transparent low-prior rules remained competitive with ML "
        "rankings, while completion- and ordinal-cost-adjusted scenarios showed how implementation "
        "preferences can change the preferred rule. Balance, falsification, and reproducibility "
        "modules provide additional audit evidence. Supplementary Table S13 summarizes these "
        "results.",
    )
    set_startswith(
        document,
        "3.7. Cross-Experiment Transfer",
        "3.7. Cross-Experiment Transfer and Exploratory Priority-Group Audit",
    )
    set_startswith(
        document,
        "The exploratory priority-group audit defined",
        "The exploratory priority-group audit defined a broad priority group as observations "
        "with low prior performance or opportunity-zone status. This group covered 69.7% of "
        "the evaluation population, so the frontier is a descriptive sensitivity analysis, "
        "not a formal fairness or equity constraint. Requiring a larger share of screened "
        "support to reach this group could reduce point-estimated learning gain at higher "
        "priority weights. Figure 7 and Table 9 summarize the cross-experiment transfer and "
        "priority-group diagnostics.",
    )
    set_startswith(
        document,
        "Figure 7.",
        "Figure 7. Cross-experiment generalization and exploratory priority-group audit in the "
        "primary direction-confirmed sample. (a) Leave-one-experiment-out transfer with "
        "approximate 95% intervals. (b) Screening frontier for a composite priority group. "
        "In panel (b), w denotes the priority-group weight used in the exploratory frontier. "
        "CI = confidence interval; SD = standard deviation.",
    )
    set_startswith(
        document,
        "Note: The priority group was defined",
        "Note: The priority group was defined as low prior performance or opportunity-zone "
        "status. Because this group is broad, the frontier is exploratory and should not be "
        "interpreted as a formal fairness analysis.",
    )
    set_startswith(
        document,
        "The study connects instructional theory",
        "The study connects instructional theory, randomized platform experiments, and "
        "capacity-limited screening. It suggests that routine learning histories can support "
        "useful group-level screening analyses even when individual CATE estimates are weak. The comparison "
        "between ML ranking and a transparent low-prior rule also clarifies that additional "
        "model complexity added little in this primary direction-confirmed setting. This "
        "combination of positive learning effects, weak individual prediction, and lower "
        "completion defines the main behavioral result.",
    )
    set_startswith(
        document,
        "Author Contributions:",
        "Author Contributions: Conceptualization, Z.Z. and Y.M.; methodology, Z.Z.; software, "
        "Z.Z.; validation, Z.Z., K.G., and C.L.; formal analysis, Z.Z.; investigation, Z.Z., "
        "Y.M., K.G., and C.L.; resources, Y.M.; data curation, Z.Z.; writing-original draft "
        "preparation, Z.Z.; writing-review and editing, Z.Z., Y.M., K.G., and C.L.; "
        "visualization, Z.Z.; supervision, Y.M.; project administration, Z.Z. and K.G.; "
        "funding acquisition, Z.Z. All authors have "
        "read and agreed to the published version of the manuscript.",
    )
    set_startswith(
        document,
        "Data Availability Statement:",
        "Data Availability Statement: The data analyzed in this study are publicly available "
        "from the Open Science Framework project \"Exploring Common Trends in Online "
        "Educational Experiments\" (https://osf.io/59shv/, accessed on 17 June 2026; "
        "Prihar et al., 2022b). The analysis code, generated tables and figures, provenance "
        "manifests, and quality-check scripts are available on GitHub "
        "(https://github.com/ZidongZhou/transparent-instructional-support-screening) and "
        "permanently archived on Zenodo at the specific-version DOI "
        "https://doi.org/10.5281/zenodo.21186391. The submitted Supplementary Code S1 "
        "contains the same reproducibility materials used for manuscript verification. "
        "The original public ASSISTments/E-TRIALS source data are not redistributed in the "
        "code archive.",
    )
    document.save(path)


def finalize_supplement(path: Path) -> None:
    document = Document(path)
    document.core_properties.title = SUPPLEMENT_TITLE
    document.core_properties.subject = "Supplementary materials for transparent support-needs screening"
    document.core_properties.author = AUTHORS
    replace_all(document, "Academic Support Needs", "Instructional Support Needs")
    replace_all(document, "Academic support needs", "Instructional support needs")
    replace_all(document, "academic support needs", "instructional support needs")
    replace_all(document, "academic-support", "instructional-support")
    set_startswith(
        document,
        "This supplementary file provides",
        "This supplementary file provides reviewer-readable summaries of the supplemental "
        "tables and figures cited in the manuscript. The present analysis treats the "
        "public-metadata-supported direction-confirmed subset as the primary analysis for "
        "transparent screening of instructional support needs, defined narrowly as likely "
        "benefit from additional instructional support in online assignments. Expanded "
        "recorded-direction and manual-confirmation-required records remain visible as "
        "secondary and exploratory consistency evidence. Machine-readable CSV and PNG files, "
        "provenance outputs, full diagnostic tables, and the 11-module robustness and "
        "sensitivity outputs remain in Supplementary Code S1.",
    )
    s6 = pd.read_csv(ROOT / "outputs" / "generalization" / "leave_one_experiment_out_results.csv")
    for table in document.tables:
        if not table.rows or table.rows[0].cells[0].text.strip() != "Held-out exp.":
            continue
        if len(table.rows) != len(s6) + 1:
            continue
        by_experiment = {str(row["heldout_experiment"]): row for _, row in s6.iterrows()}
        for row in table.rows[1:]:
            experiment = row.cells[0].text.strip()
            if experiment not in by_experiment:
                continue
            source = by_experiment[experiment]
            values = [
                experiment,
                str(int(source["n"])),
                f"{int(source['n_treated_observed'])}/{int(source['n_control_observed'])}",
                f"{source['incremental_gain_vs_none']:.3f}",
                f"{source['ci_low']:.3f} to {source['ci_high']:.3f}",
                str(bool(source["positive_incremental_gain"])),
            ]
            for cell, value in zip(row.cells, values):
                cell.text = value
    # Keep the compact pairwise-comparison table together as far as the page allows.
    # This avoids a nearly empty continuation at the top of the following page.
    if len(document.tables) > 4:
        for row in document.tables[4].rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_before = Pt(0)
                    paragraph.paragraph_format.space_after = Pt(0)
                    paragraph.paragraph_format.line_spacing = 1
                    for run in paragraph.runs:
                        run.font.size = Pt(8)
    set_startswith(
        document,
        "Figure S1.",
        "Figure S1. Supplementary CATE decile validation. Points show predicted CATE and "
        "observed effects by predicted-benefit decile; error bars indicate 95% confidence "
        "intervals.",
    )
    set_startswith(
        document,
        "Figure S3.",
        "Figure S3. Net utility sensitivity. Lines show net utility when the completion-loss "
        "penalty is fixed at lambda = 0.50 and the ordinal cost penalty varies.",
    )
    set_startswith(
        document,
        "Figure S4.",
        "Figure S4. Transparent-rule competitiveness. Bars compare incremental gains versus "
        "treat-none for ML targeting and transparent comparator rules.",
    )
    document.save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, required=True)
    args = parser.parse_args()
    finalize_main(args.main.resolve())
    finalize_supplement(args.supplement.resolve())


if __name__ == "__main__":
    main()
