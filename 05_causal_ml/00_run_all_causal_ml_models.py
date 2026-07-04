#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from policy_learning.common import ensure_dir, load_processed, main_analysis_sample, base_feature_columns, train_predict_cate, crossfit_nuisance, encode_features, default_regressor, decile_labels, OUTCOME, TREATMENT, save_json, make_group_folds

METHODS_FULL = ['ols_interactions','lasso_interactions','s_rf','s_xgb','t_rf','t_xgb','r_learner','dr_rf','dr_xgb','dr_score_forest']
METHODS_FAST = ['t_rf','dr_rf','dr_score_forest']

def ols_interaction_predict(train, test, features):
    # A compact linear interaction learner implemented through lasso_interactions with weak regularization fallback.
    return train_predict_cate(train, test, features, method='lasso_interactions')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=Path('data/osf_unpacked/processed_experiment_data.csv'))
    ap.add_argument('--outdir', type=Path, default=Path('outputs/causal_ml'))
    ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--fast', action='store_true', help='Use smaller ensembles for quick iteration.')
    ap.add_argument('--include-explanation', action='store_true')
    ap.add_argument('--group-col', default='student_id', help='Main cross-fitting group. Use student_id to avoid repeated-student leakage; use experiment_id for robustness.')
    ap.add_argument('--n-splits', type=int, default=None, help='Cross-fitting folds. Defaults to 3 in fast mode and 5 in full mode.')
    ap.add_argument('--skip-feature-importance', action='store_true', help='Skip optional feature importance plot for faster validation runs.')
    args=ap.parse_args(); ensure_dir(args.outdir)
    df=main_analysis_sample(load_processed(args.data), include_explanation=args.include_explanation).reset_index(drop=True)
    features=base_feature_columns(df)
    df['row_id']=np.arange(len(df))
    preds=pd.DataFrame({'row_id':df['row_id'], 'student_id':df['student_id'], 'experiment_id':df['experiment_id'], 'independent_measure_pair':df['independent_measure_pair'], 'treatment':df[TREATMENT], 'outcome':df[OUTCOME]})
    n_splits = args.n_splits or (3 if args.fast else 5)
    folds=make_group_folds(df, group_col=args.group_col, n_splits=n_splits, seed=args.seed)
    comparison=[]
    # DR score for model-agnostic pseudo-outcome evaluation.
    dr_nuis=crossfit_nuisance(df, OUTCOME, features, model_kind='rf', n_splits=n_splits, random_state=args.seed, fast=args.fast, group_col=args.group_col)
    dr_score=pd.Series(dr_nuis['tau_dr_score'], index=dr_nuis['index'])
    preds['dr_score_for_validation']=df.index.to_series().map(dr_score)
    methods = METHODS_FAST if args.fast else METHODS_FULL
    for method_i, method in enumerate(methods, start=1):
        print(f'CATE progress: method {method_i}/{len(methods)} {method}', flush=True)
        col='cate_'+method.replace('ols_interactions','ols')
        tau=np.zeros(len(df))*np.nan
        for fold,(tr,te) in enumerate(folds):
            print(f'CATE progress: {method} fold {fold+1}/{len(folds)}', flush=True)
            train=df.iloc[tr].copy(); test=df.iloc[te].copy()
            try:
                if method=='ols_interactions':
                    tau[te]=ols_interaction_predict(train,test,features)
                else:
                    tau[te]=train_predict_cate(train,test,features,OUTCOME,method,random_state=args.seed+fold,fast=args.fast)
            except Exception as e:
                print(f'WARN {method} fold {fold} failed: {e}', flush=True)
                tau[te]=np.nanmean(df.loc[df[TREATMENT]==1,OUTCOME])-np.nanmean(df.loc[df[TREATMENT]==0,OUTCOME])
        preds[col]=tau
        valid=np.isfinite(tau) & np.isfinite(preds['dr_score_for_validation'])
        corr=float(np.corrcoef(tau[valid], preds.loc[valid,'dr_score_for_validation'])[0,1]) if valid.sum()>5 else np.nan
        spread=float(np.nanpercentile(tau,90)-np.nanpercentile(tau,10))
        comparison.append({'model':method,'prediction_column':col,'n':int(valid.sum()),'mean_cate':float(np.nanmean(tau)),'sd_cate':float(np.nanstd(tau)),'p90_minus_p10':spread,'corr_with_dr_score':corr})
    preds.to_csv(args.outdir/'cate_predictions.csv',index=False)
    comp=pd.DataFrame(comparison).sort_values('corr_with_dr_score', ascending=False)
    comp.to_csv(args.outdir/'cate_model_comparison.csv',index=False)
    # Main distribution and decile figures for the preferred DR learner.
    pref='cate_dr_rf' if 'cate_dr_rf' in preds.columns else [c for c in preds.columns if c.startswith('cate_')][0]
    plt.figure(figsize=(8,5)); plt.hist(preds[pref].dropna(), bins=40); plt.axvline(0,linestyle='--',linewidth=1); plt.title('Predicted CATE distribution'); plt.xlabel('Predicted treatment benefit'); plt.ylabel('Students'); plt.tight_layout(); plt.savefig(args.outdir/'cate_distribution.png',dpi=300); plt.close()
    tmp=df.copy(); tmp[pref]=preds[pref]
    if 'student_prior_average_correctness' in tmp.columns:
        tmp['prior_decile']=decile_labels(pd.to_numeric(tmp['student_prior_average_correctness'], errors='coerce'),10)
        dec=tmp.groupby('prior_decile')[pref].mean().reset_index()
        plt.figure(figsize=(8,5)); plt.plot(dec['prior_decile'], dec[pref], marker='o'); plt.axhline(0,linestyle='--',linewidth=1); plt.xlabel('Prior correctness decile'); plt.ylabel('Mean predicted CATE'); plt.title('CATE by prior correctness decile'); plt.tight_layout(); plt.savefig(args.outdir/'cate_by_prior_correctness_decile.png',dpi=300); plt.close()
    if 'opportunity_zone' in tmp.columns:
        oz=tmp.groupby(tmp['opportunity_zone'].fillna('Missing').astype(str))[pref].mean().reset_index(name='mean_cate')
        oz.to_csv(args.outdir/'cate_by_opportunity_zone.csv', index=False)
        plt.figure(figsize=(7,5)); plt.bar(oz['opportunity_zone'], oz['mean_cate']); plt.title('Mean predicted CATE by Opportunity Zone'); plt.ylabel('Mean predicted CATE'); plt.tight_layout(); plt.savefig(args.outdir/'cate_by_opportunity_zone.png',dpi=300); plt.close()
    # Feature importance for final DR score model, not causal proof but useful for policy interpretation.
    try:
        if args.skip_feature_importance:
            raise RuntimeError('feature importance skipped by --skip-feature-importance')
        sub=df.loc[dr_nuis['index']].copy(); y=dr_nuis['tau_dr_score']
        pre=encode_features(sub,features); reg=RandomForestRegressor(n_estimators=100 if args.fast else 200, min_samples_leaf=30, random_state=args.seed, n_jobs=2)
        pipe=Pipeline([('pre',pre),('reg',reg)]); pipe.fit(sub[features],y)
        names=[]
        try: names=list(pipe.named_steps['pre'].get_feature_names_out())
        except Exception: names=features
        imp=getattr(pipe.named_steps['reg'],'feature_importances_',np.array([]))
        if len(imp):
            fi=pd.DataFrame({'feature':names[:len(imp)],'importance':imp}).sort_values('importance',ascending=False).head(25)
            fi.to_csv(args.outdir/'cate_feature_importance.csv', index=False)
            plt.figure(figsize=(8,6)); plt.barh(fi['feature'][::-1], fi['importance'][::-1]); plt.title('CATE feature importance: DR score forest'); plt.tight_layout(); plt.savefig(args.outdir/'cate_feature_importance.png',dpi=300); plt.close()
    except Exception as e:
        save_json({'feature_importance_error':str(e)}, args.outdir/'feature_importance_error.json')
    save_json({'n':int(len(df)),'features':features,'preferred_cate_column':pref,'crossfit_group_col':args.group_col,'n_splits':n_splits,'method_name_note':'dr_score_forest is a random-forest surrogate on DR pseudo-outcomes, not an honest causal forest.'}, args.outdir/'causal_ml_metadata.json')
    print(f'wrote CATE outputs to {args.outdir}')
if __name__=='__main__': main()
