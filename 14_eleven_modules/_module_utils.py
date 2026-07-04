from __future__ import annotations
import json, math, os, sys, hashlib, subprocess, datetime
from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd
import statsmodels.api as sm
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from policy_learning.common import load_processed, main_analysis_sample, OUTCOME, TREATMENT, all_covariates

OUT = ROOT / 'outputs' / 'eleven_modules'
OUT.mkdir(parents=True, exist_ok=True)

def write_json(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding='utf-8')

def read_csv_any(paths: Iterable[Path], required=False) -> pd.DataFrame | None:
    for p in paths:
        p = Path(p)
        if p.exists():
            return pd.read_csv(p)
    if required:
        raise FileNotFoundError('None found: ' + ', '.join(map(str, paths)))
    return None

def prepare_data(data_path='data/osf_unpacked/processed_experiment_data.csv'):
    df = load_processed(ROOT / data_path)
    s = main_analysis_sample(df, primary_sample='expanded_recorded_direction', audit_path=ROOT / 'outputs' / 'taxonomy' / 'condition_coding_validation_by_experiment_pair.csv').copy()
    # create pair key that exactly matches audit rows
    s['pair_key'] = s['experiment_id'].astype(str) + ' / ' + s['independent_measure_pair'].astype(str)
    return s

def audit_table():
    return pd.read_csv(ROOT / 'outputs' / 'taxonomy' / 'condition_coding_validation_by_experiment_pair.csv')

def pair_fe_effect(df: pd.DataFrame, treatment_col=TREATMENT, outcome=OUTCOME, covariates=None):
    d = df.copy()
    d = d[pd.to_numeric(d[outcome], errors='coerce').notna() & pd.to_numeric(d[treatment_col], errors='coerce').notna()]
    y = pd.to_numeric(d[outcome], errors='coerce').astype(float)
    X = pd.DataFrame({'treatment': pd.to_numeric(d[treatment_col], errors='coerce').astype(float)}, index=d.index)
    if covariates:
        for c in covariates:
            if c in d.columns and c != treatment_col:
                z = d[c]
                if pd.api.types.is_numeric_dtype(z):
                    zz = pd.to_numeric(z, errors='coerce')
                    med = zz.median() if zz.notna().any() else 0.0
                    X[c] = zz.fillna(med).astype(float)
                else:
                    dum = pd.get_dummies(z.fillna('Missing').astype(str), prefix=c, drop_first=True, dtype=float)
                    X = pd.concat([X, dum], axis=1)
    fe = pd.get_dummies(d['pair_key'].astype(str), prefix='pair', drop_first=True, dtype=float)
    X = pd.concat([X, fe], axis=1).astype(float)
    X = sm.add_constant(X, has_constant='add')
    fit = sm.OLS(y, X).fit()
    ci = fit.conf_int().loc['treatment']
    return {
        'effect': float(fit.params['treatment']),
        'se': float(fit.bse['treatment']),
        'ci_low': float(ci.iloc[0]),
        'ci_high': float(ci.iloc[1]),
        'p_value': float(fit.pvalues['treatment']),
        'n': int(len(d)),
        'k_pair': int(d['pair_key'].nunique()),
        'k_experiment': int(d['experiment_id'].nunique()),
    }

def flip_pairs(df: pd.DataFrame, pair_keys: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    keys = set(pair_keys)
    mask = out['pair_key'].isin(keys)
    out.loc[mask, TREATMENT] = 1 - pd.to_numeric(out.loc[mask, TREATMENT], errors='coerce').astype(float)
    return out

def classify(effect, ci_low=None, ci_high=None):
    if not np.isfinite(effect): return 'not_evaluable'
    if ci_low is not None and ci_high is not None and np.isfinite(ci_low) and np.isfinite(ci_high):
        if ci_low > 0: return 'reasonable_positive'
        if ci_high < 0: return 'negative_unexpected'
        if abs(effect) < 0.05: return 'attenuated_uncertain'
        return 'positive_but_uncertain'
    return 'positive' if effect > 0 else 'non_positive'

def hash_file(path: Path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def fast_pair_fe_components(df: pd.DataFrame, treatment_col=TREATMENT, outcome=OUTCOME):
    d=df[[outcome,treatment_col,'pair_key']].copy()
    d=d[pd.to_numeric(d[outcome], errors='coerce').notna() & pd.to_numeric(d[treatment_col], errors='coerce').notna()]
    d[outcome]=pd.to_numeric(d[outcome], errors='coerce').astype(float)
    d[treatment_col]=pd.to_numeric(d[treatment_col], errors='coerce').astype(float)
    ybar=d.groupby('pair_key')[outcome].transform('mean')
    tbar=d.groupby('pair_key')[treatment_col].transform('mean')
    d['_ry']=d[outcome]-ybar
    d['_rt']=d[treatment_col]-tbar
    comp=d.groupby('pair_key').apply(lambda g: pd.Series({'Sxy':float((g['_rt']*g['_ry']).sum()), 'Sxx':float((g['_rt']**2).sum()), 'n':len(g)}), include_groups=False).reset_index()
    return comp

def fast_pair_fe_beta_from_components(comp: pd.DataFrame, flipped_keys=None):
    if flipped_keys is None: flipped_keys=[]
    keys=set(flipped_keys)
    sign=np.where(comp['pair_key'].isin(keys), -1.0, 1.0)
    denom=float(comp['Sxx'].sum())
    return float((sign*comp['Sxy']).sum()/denom) if denom>0 else np.nan
