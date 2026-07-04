from _module_utils import *

def main():
    audit = audit_table().copy()
    # Normalize field names from existing audit output.
    bool_cols = ['direction_independently_supported', 'requires_manual_protocol_confirmation', 'coding_record_complete']
    for c in bool_cols:
        if c in audit.columns:
            audit[c] = audit[c].astype(str).str.lower().isin(['true','1','yes'])
    # Four-level grade. A/B cannot be cleanly separated without original protocols; this code is deliberately conservative.
    audit['evidence_grade'] = np.where(audit.get('direction_independently_supported', False), 'B_public_condition_metadata', 'C_recorded_pair_label_requires_protocol_confirmation')
    if 'coding_record_complete' in audit.columns:
        audit.loc[~audit['coding_record_complete'], 'evidence_grade'] = 'D_incomplete_coding_record'
    if 'experiment_id' in audit.columns and 'independent_measure_pair' in audit.columns:
        audit['pair_key'] = audit['experiment_id'].astype(str) + ' / ' + audit['independent_measure_pair'].astype(str)
    # Compatibility aliases for row count.
    row_col = next((c for c in ['n_rows','rows','Rows','n'] if c in audit.columns), None)
    if row_col:
        summary = audit.groupby('evidence_grade', dropna=False).agg(
            experiment_pair_records=('evidence_grade','size'), rows=(row_col,'sum')
        ).reset_index()
    else:
        summary = audit.groupby('evidence_grade', dropna=False).agg(
            experiment_pair_records=('evidence_grade','size')
        ).reset_index()
        summary['rows'] = summary['experiment_pair_records']
    audit.to_csv(OUT/'module01_direction_evidence_audit.csv', index=False)
    summary.to_csv(OUT/'module01_direction_evidence_summary.csv', index=False)
    write_json({'module':1, 'status':'completed', 'records': int(len(audit)), 'summary': summary.to_dict(orient='records')}, OUT/'module01_direction_evidence_summary.json')
    print(summary.to_string(index=False))
if __name__ == '__main__': main()
