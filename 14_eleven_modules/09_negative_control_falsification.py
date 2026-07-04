from _module_utils import *

def main():
    bal=read_csv_any([ROOT/'outputs/final_tables/Appendix_experiment_pair_level_balance.csv', ROOT/'outputs/diagnostics/experiment_pair_balance.csv', ROOT/'outputs/diagnostics/balance_diagnostics.csv'])
    placebo=read_csv_any([ROOT/'outputs/cate_validation/placebo_tests.csv', ROOT/'outputs/cate_validation/placebo_test_results.csv'])
    outputs={}
    if bal is not None:
        bal.to_csv(OUT/'module09_balance_falsification_source.csv', index=False)
        max_cols=[c for c in bal.columns if 'smd' in c.lower()]
        flags=0
        if max_cols:
            vals=pd.to_numeric(bal[max_cols[-1]], errors='coerce')
            flags=int((vals.abs()>0.20).sum())
        outputs['balance_rows']=int(len(bal)); outputs['balance_flags_gt_0.20']=flags
    if placebo is not None:
        placebo.to_csv(OUT/'module09_placebo_source.csv', index=False)
        outputs['placebo_rows']=int(len(placebo))
    judgment='partial_support_descriptive_only_not_protocol_validation'
    write_json({'module':9,'status':'completed','judgment':judgment, **outputs}, OUT/'module09_negative_control_summary.json')
    print(json.dumps({'judgment':judgment, **outputs}, indent=2))
if __name__=='__main__': main()
