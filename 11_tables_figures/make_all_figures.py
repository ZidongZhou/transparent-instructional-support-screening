#!/usr/bin/env python3
from __future__ import annotations
import argparse, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from policy_learning.common import ensure_dir, apply_paper_style

apply_paper_style()

def figure_copy_map() -> dict[str, str]:
    """Return the reviewer-facing supplementary figure bundle.

    The manuscript Supplementary Materials section refers to Figures S1-S4.
    The small policy-tree approximation is retained in the code archive as
    outputs/policy_learning/policy_tree.png, but it is no longer copied into
    the reviewer-facing supplementary-materials document because its node labels
    are not legible at journal-page size.
    """
    return {
        'FigureS1_CATE_decile_validation.png': 'outputs/cate_validation/cate_decile_plot.png',
        'FigureS2_repeated_split_distribution.png': 'outputs/reviewer_sensitivity/FigureS3_repeated_split_distribution.png',
        'FigureS3_net_utility_sensitivity.png': 'outputs/reviewer_sensitivity/FigureS4_net_utility_sensitivity.png',
        'FigureS4_transparent_rule_competitiveness.png': 'outputs/reviewer_sensitivity/FigureS5_transparent_rule_competitiveness.png',
    }

def save_framework(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.axis('off')
    labels = [
        'Multi-experiment\nRCT data',
        'High-cost support\ntaxonomy',
        'CATE\nestimation',
        'Budget / cost /\nfairness policies',
        'Offline policy\nevaluation'
    ]
    xs = np.linspace(0.06, 0.82, len(labels))
    for x, lab in zip(xs, labels):
        box = FancyBboxPatch((x, 0.38), 0.15, 0.28, boxstyle='round,pad=0.02', linewidth=0.8, facecolor='white', edgecolor='black')
        ax.add_patch(box)
        ax.text(x + 0.075, 0.52, lab, ha='center', va='center', fontsize=8.5)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        ax.annotate('', xy=(x1-0.01, 0.52), xytext=(x0+0.16, 0.52), arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.text(0.5, 0.16, 'Estimand: expected learning gain from assigning high-cost support under platform constraints', ha='center', va='center', fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)

def save_structure(out: Path) -> None:
    sample = pd.read_csv('outputs/policy_paper_tables/table1_sample_description.csv')
    vals = sample.set_index('sample').loc[['full_processed','main_high_cost_tutoring'], ['rows','unique_students','experiments','research_question_pairs']]
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    x = np.arange(len(vals.columns)); width = 0.35
    ax.bar(x-width/2, vals.iloc[0].to_numpy(dtype=float), width, label='Full processed')
    ax.bar(x+width/2, vals.iloc[1].to_numpy(dtype=float), width, label='Main tutoring sample')
    ax.set_yscale('log')
    ax.set_xticks(x); ax.set_xticklabels(['Rows','Students','Experiments','Pairs'])
    ax.set_ylabel('Count (log scale)')
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)

def save_taxonomy(out: Path) -> None:
    tax = pd.read_csv('outputs/taxonomy/treatment_taxonomy.csv')
    tax = tax.sort_values(['cost_level','treatment_family'])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.barh(tax['research_question'], tax['cost_level'])
    ax.set_xlabel('Scenario-based platform cost index')
    ax.set_ylabel('Treatment family')
    ax.axvline(3, linestyle='--', linewidth=0.8)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)

def save_gap(out: Path) -> None:
    d = pd.read_csv('outputs/generalization/in_sample_vs_out_of_experiment_gap.csv')
    d = d.sort_values('incremental_gain_vs_none')
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.axhline(0, linestyle='--', linewidth=0.8)
    ax.bar(range(len(d)), d['incremental_gain_vs_none'])
    ax.set_xticks(range(len(d))); ax.set_xticklabels(d['heldout_experiment'].astype(str), rotation=90)
    ax.set_ylabel('Out-of-experiment gain vs treat-none')
    ax.set_xlabel('Held-out experiment')
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)

def save_oz_benefit(out: Path) -> None:
    d = pd.read_csv('outputs/equity/opportunity_zone_equity.csv')
    d = d[d['group'].astype(str).eq('Opportunity Zone')].copy()
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    benefit_col = 'benefit_share_positive_incremental_score' if 'benefit_share_positive_incremental_score' in d.columns else 'benefit_share'
    ax.bar(d['policy_family'] if 'policy_family' in d.columns else d['policy'], d[benefit_col])
    ax.axhline(float(d['population_share'].iloc[0]), linestyle='--', linewidth=0.8, label='Population share')
    ax.set_ylabel('Opportunity Zone benefit share')
    ax.set_xlabel('Policy')
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(d['policy_family'] if 'policy_family' in d.columns else d['policy'], rotation=30, ha='right')
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)

def generated_figure_map() -> dict[str, object]:
    feature_importance = Path('outputs/causal_ml/cate_feature_importance.png')
    if feature_importance.exists():
        return {
            'Figure1_average_to_policy_learning_framework.png': save_framework,
            'Figure2_multi_experiment_randomization_structure.png': save_structure,
            'Figure3_treatment_cost_taxonomy_map.png': save_taxonomy,
            'Figure12_in_distribution_vs_out_of_experiment_gap.png': save_gap,
            'Figure14_opportunity_zone_benefit_share.png': save_oz_benefit,
        }
    return {
        'Figure1_average_to_policy_learning_framework.png': save_framework,
        'Figure2_multi_experiment_randomization_structure.png': save_structure,
        'Figure3_treatment_cost_taxonomy_map.png': save_taxonomy,
        'Figure11_in_distribution_vs_out_of_experiment_gap.png': save_gap,
        'Figure13_opportunity_zone_benefit_share.png': save_oz_benefit,
    }

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--outdir',type=Path,default=Path('outputs/supplementary_figures')); args=ap.parse_args(); ensure_dir(args.outdir)
    for old in args.outdir.glob('Figure*.png'):
        old.unlink()
    rows=[]
    for fig,src in figure_copy_map().items():
        p=Path(src)
        if p.exists():
            shutil.copy2(p,args.outdir/fig); rows.append({'figure':fig,'source':src,'status':'copied'})
        else:
            rows.append({'figure':fig,'source':src,'status':'missing'})
    pd.DataFrame(rows).to_csv(args.outdir/'figure_manifest.csv',index=False)
    print(f'wrote supplementary figure bundle to {args.outdir}')
if __name__=='__main__': main()
