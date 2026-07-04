from _module_utils import *

def main(n_draws=1000, seed=202602):
    rng = np.random.default_rng(seed)
    data = prepare_data()
    audit = audit_table(); audit['direction_independently_supported'] = audit['direction_independently_supported'].astype(str).str.lower().isin(['true','1','yes'])
    audit['pair_key'] = audit['experiment_id'].astype(str) + ' / ' + audit['independent_measure_pair'].astype(str)
    uncertain = list(audit.loc[~audit['direction_independently_supported'], 'pair_key'])
    rows=[]
    rows.append({'scenario':'main_recorded_direction', **pair_fe_effect(data)})
    for pk in uncertain:
        rows.append({'scenario':'flip_one:' + pk, **pair_fe_effect(flip_pairs(data, [pk]))})
    rows.append({'scenario':'all_uncertain_flipped', **pair_fe_effect(flip_pairs(data, uncertain))})
    det = pd.DataFrame(rows)
    det['judgment'] = det.apply(lambda r: classify(r.effect, r.ci_low, r.ci_high), axis=1)
    det.to_csv(OUT/'module03_direction_deterministic_flips.csv', index=False)
    # Multiverse random flips by probability grid. Fast exact beta for pair FE coefficient; CI is not recomputed for each draw.
    comp = fast_pair_fe_components(data)
    mrows=[]
    for p in [0, .10, .20, .30, .40, .50, .75, 1.0]:
        reps = 1 if p in [0,1.0] else n_draws
        for i in range(reps):
            flip = [pk for pk in uncertain if rng.random() < p]
            beta = fast_pair_fe_beta_from_components(comp, flip)
            mrows.append({'flip_probability':p, 'draw':i, 'n_pairs_flipped':len(flip), 'effect': beta, 'n': int(len(data)), 'k_pair': int(data.pair_key.nunique())})
    mult = pd.DataFrame(mrows)
    mult.to_csv(OUT/'module03_direction_random_flip_multiverse.csv', index=False)
    tipping = mult.groupby('n_pairs_flipped').agg(draws=('effect','size'), mean_effect=('effect','mean'), min_effect=('effect','min'), max_effect=('effect','max'), positive_rate=('effect', lambda x: float(np.mean(np.array(x)>0))), positive_rate_repeat=('effect', lambda x: float(np.mean(np.array(x)>0)))).reset_index()
    tipping.to_csv(OUT/'module03_tipping_point_by_number_flipped.csv', index=False)
    write_json({'module':3, 'status':'completed', 'uncertain_pairs': uncertain, 'main': rows[0], 'all_flipped': rows[-1], 'tipping': tipping.to_dict(orient='records')}, OUT/'module03_direction_multiverse_summary.json')
    print(det.to_string(index=False))
    print(tipping.to_string(index=False))
if __name__ == '__main__': main()
