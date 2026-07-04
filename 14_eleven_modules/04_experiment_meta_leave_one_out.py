from _module_utils import *

def meta_random(per):
    d = per.replace([np.inf,-np.inf], np.nan).dropna(subset=['effect','se'])
    d = d[d['se']>0]
    yi=d.effect.to_numpy(float); vi=d.se.to_numpy(float)**2
    wi=1/vi; fixed=np.sum(wi*yi)/np.sum(wi)
    Q=np.sum(wi*(yi-fixed)**2); c=np.sum(wi)-np.sum(wi**2)/np.sum(wi)
    tau2=max(0,(Q-(len(yi)-1))/c) if c>0 else 0
    w=1/(vi+tau2); mu=np.sum(w*yi)/np.sum(w); se=math.sqrt(1/np.sum(w))
    i2=max(0, (Q-(len(yi)-1))/Q) if Q>0 else 0
    return {'effect':float(mu),'se':float(se),'ci_low':float(mu-1.96*se),'ci_high':float(mu+1.96*se),'tau2':float(tau2),'I2':float(i2),'k':int(len(yi))}

def raw_exp_effect(g):
    y1 = pd.to_numeric(g.loc[g[TREATMENT]==1, OUTCOME], errors='coerce').dropna()
    y0 = pd.to_numeric(g.loc[g[TREATMENT]==0, OUTCOME], errors='coerce').dropna()
    diff = float(y1.mean()-y0.mean())
    se = math.sqrt(y1.var(ddof=1)/len(y1) + y0.var(ddof=1)/len(y0)) if len(y1)>1 and len(y0)>1 else np.nan
    return pd.Series({'effect':diff, 'se':se, 'n':len(g), 'treated':int((g[TREATMENT]==1).sum()), 'control':int((g[TREATMENT]==0).sum())})

def main():
    data=prepare_data()
    per=data.groupby('experiment_id', as_index=False).apply(raw_exp_effect, include_groups=False).reset_index(drop=True)
    per.to_csv(OUT/'module04_experiment_level_effects.csv', index=False)
    m=meta_random(per)
    rows=[]
    for exp in sorted(data.experiment_id.unique()):
        loo = data[data.experiment_id != exp]
        p=loo.groupby('experiment_id', as_index=False).apply(raw_exp_effect, include_groups=False).reset_index(drop=True)
        mm=meta_random(p); mm['left_out_experiment']=exp; rows.append(mm)
    loo_df=pd.DataFrame(rows)
    loo_df.to_csv(OUT/'module04_leave_one_experiment_out_meta.csv', index=False)
    write_json({'module':4,'status':'completed','random_effects_meta':m,'judgment':classify(m['effect'],m['ci_low'],m['ci_high'])}, OUT/'module04_meta_summary.json')
    print('Random effects meta:', m)
    print(loo_df.to_string(index=False))
if __name__=='__main__': main()
