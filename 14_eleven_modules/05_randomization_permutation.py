from _module_utils import *

def main(n_perm=500, seed=202603):
    rng=np.random.default_rng(seed)
    data=prepare_data()
    obs=pair_fe_effect(data)
    vals=[]
    keys=data['pair_key'].unique()
    # Use fast pair fixed-effect coefficient after pair-wise permutation.
    for b in range(n_perm):
        d=data[[OUTCOME,TREATMENT,'pair_key']].copy()
        for pk in keys:
            idx=d.index[d['pair_key']==pk].to_numpy()
            d.loc[idx,TREATMENT]=rng.permutation(d.loc[idx,TREATMENT].to_numpy())
        comp=fast_pair_fe_components(d)
        beta=fast_pair_fe_beta_from_components(comp, [])
        vals.append({'draw':b, 'effect':beta, 'n': int(len(d)), 'k_pair': int(len(keys))})
    perm=pd.DataFrame(vals)
    perm.to_csv(OUT/'module05_pair_stratified_permutation_ate.csv', index=False)
    p_right=float((np.sum(perm.effect >= obs['effect'])+1)/(len(perm)+1))
    p_two=float((np.sum(np.abs(perm.effect) >= abs(obs['effect']))+1)/(len(perm)+1))
    summ={'module':5,'status':'completed','n_permutations':n_perm,'observed_effect':obs,'null_mean':float(perm.effect.mean()),'null_2.5':float(perm.effect.quantile(.025)),'null_97.5':float(perm.effect.quantile(.975)),'right_tail_p':p_right,'two_sided_p':p_two,'judgment':'reasonable_randomization_signal' if p_right<.05 else 'not_significant_under_permutation'}
    write_json(summ, OUT/'module05_permutation_summary.json')
    print(json.dumps(summ, indent=2))
if __name__=='__main__': main()
