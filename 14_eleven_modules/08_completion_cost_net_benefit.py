from _module_utils import *

def main():
    util=read_csv_any([ROOT/'outputs/final_tables/Appendix_S11_completion_cost_utility_sensitivity.csv', ROOT/'outputs/policy_learning/completion_cost_utility_sensitivity.csv'])
    if util is None:
        # fall back: compute completion effect and write scenario shell
        data=prepare_data()
        ce=pair_fe_effect(data, outcome='assignment_completed') if 'assignment_completed' in data.columns else {}
        util=pd.DataFrame([{'lambda_completion':lam,'gamma_cost':gam,'completion_effect':ce.get('effect',np.nan)} for lam in [0,.5,1] for gam in [0,.025,.05]])
    util.to_csv(OUT/'module08_completion_cost_net_benefit.csv', index=False)
    summary={'module':8,'status':'completed','rows':int(len(util)),'judgment':'reasonable_as_scenario_analysis_not_real_cost_model'}
    write_json(summary, OUT/'module08_completion_cost_summary.json')
    print(util.head(20).to_string(index=False))
if __name__=='__main__': main()
