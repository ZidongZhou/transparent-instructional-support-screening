from _module_utils import *

def main():
    data = prepare_data()
    audit = audit_table()
    audit['direction_independently_supported'] = audit['direction_independently_supported'].astype(str).str.lower().isin(['true','1','yes'])
    audit['pair_key'] = audit['experiment_id'].astype(str) + ' / ' + audit['independent_measure_pair'].astype(str)
    supported = set(audit.loc[audit['direction_independently_supported'], 'pair_key'])
    uncertain = set(audit.loc[~audit['direction_independently_supported'], 'pair_key'])
    rows = []
    for label, subset in [('full_recorded_direction', data), ('independently_supported_only', data[data['pair_key'].isin(supported)]), ('manual_confirmation_required_only', data[data['pair_key'].isin(uncertain)])]:
        eff = pair_fe_effect(subset)
        eff.update({'sample': label, 'students': int(subset['student_id'].nunique()), 'judgment': classify(eff['effect'], eff['ci_low'], eff['ci_high'])})
        rows.append(eff)
    out = pd.DataFrame(rows)
    out.to_csv(OUT/'module02_confirmed_only_sensitivity.csv', index=False)
    write_json({'module':2, 'status':'completed', 'results': out.to_dict(orient='records')}, OUT/'module02_confirmed_only_sensitivity.json')
    print(out.to_string(index=False))
if __name__ == '__main__': main()
