from _module_utils import *

def main():
    pv=read_csv_any([ROOT/'outputs/policy_learning/policy_value_under_budgets.csv', ROOT/'outputs/final_tables/Table8_policy_values.csv'], required=True)
    pv.to_csv(OUT/'module07_multi_budget_policy_curve.csv', index=False)
    # Identify budgets and policies if columns have standard names.
    cols=list(pv.columns)
    policy_col=next((c for c in cols if 'policy' in c.lower()), None)
    budget_col=next((c for c in cols if 'budget' in c.lower() or 'treatment_share' in c.lower()), None)
    gain_col=next((c for c in cols if 'gain' in c.lower() and 'ci' not in c.lower()), None)
    summary={'module':7,'status':'completed','rows':int(len(pv)),'columns':cols,'policy_col':policy_col,'budget_col':budget_col,'gain_col':gain_col}
    if policy_col and budget_col and gain_col:
        best=pv.loc[pd.to_numeric(pv[gain_col], errors='coerce').idxmax()].to_dict()
        summary['best_row']=best
    write_json(summary, OUT/'module07_multi_budget_summary.json')
    print(json.dumps(summary, indent=2, default=str))
if __name__=='__main__': main()
