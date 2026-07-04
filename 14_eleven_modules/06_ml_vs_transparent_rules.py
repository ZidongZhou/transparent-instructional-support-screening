from _module_utils import *

def main():
    paths=[ROOT/'outputs/final_tables/Appendix_S12_transparent_rule_competitiveness.csv', ROOT/'outputs/policy_learning/transparent_rule_competitiveness.csv']
    comp=read_csv_any(paths)
    if comp is None:
        comp=read_csv_any([ROOT/'outputs/policy_learning/policy_baseline_values.csv', ROOT/'outputs/policy_learning/aipw_policy_value_with_bootstrap_ci.csv'], required=True)
    cate=read_csv_any([ROOT/'outputs/causal_ml/cate_model_comparison.csv', ROOT/'outputs/final_tables/Table6_CATE_model_comparison.csv', ROOT/'outputs/causal_ml/cate_model_diagnostics.csv', ROOT/'outputs/final_tables/Table6_cate_model_diagnostics.csv'])
    outdir=OUT
    if comp is not None: comp.to_csv(outdir/'module06_transparent_rule_competitiveness_source.csv', index=False)
    if cate is not None: cate.to_csv(outdir/'module06_cate_model_diagnostics_source.csv', index=False)
    # Robust interpretive extraction.
    judgment='ml_should_be_reported_as_exploratory_benchmark_not_deployment_rule'
    notes=[]
    if cate is not None:
        corr_cols=[c for c in cate.columns if 'correlation' in c.lower() or 'pseudo' in c.lower() or 'corr' in c.lower()]
        if corr_cols:
            max_corr=float(pd.to_numeric(cate[corr_cols[0]], errors='coerce').max())
            notes.append(f'max pseudo-outcome correlation={max_corr:.3f}')
            if max_corr < .15: judgment='weak_individual_signal_use_group_ranking_only'
    write_json({'module':6,'status':'completed','judgment':judgment,'notes':notes}, OUT/'module06_ml_transparent_summary.json')
    print({'judgment':judgment,'notes':notes})
if __name__=='__main__': main()
