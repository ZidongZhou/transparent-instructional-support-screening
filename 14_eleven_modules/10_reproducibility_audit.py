from _module_utils import *

def main():
    important=[
        ROOT/'run_all.sh', ROOT/'run_clean_full.sh', ROOT/'requirements.txt', ROOT/'pyproject.toml',
        ROOT/'outputs/provenance_manifest.csv', ROOT/'outputs/hash_manifest.csv', ROOT/'outputs/quality_check_report.json', ROOT/'outputs/run_check_report.json',
        ROOT/'outputs/FULL_RUN_COMPLETED.txt', ROOT/'outputs/_FULL_RUN_COMPLETED.ok'
    ]
    rows=[]
    for p in important:
        rows.append({'path':str(p.relative_to(ROOT)), 'exists':p.exists(), 'bytes':p.stat().st_size if p.exists() else 0, 'sha256':hash_file(p) if p.exists() and p.is_file() else ''})
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'module10_reproducibility_audit.csv', index=False)
    missing=out.loc[~out.exists, 'path'].tolist()
    write_json({'module':10,'status':'completed','missing':missing,'judgment':'complete' if not missing else 'some_manifest_files_missing_or_not_generated'}, OUT/'module10_reproducibility_summary.json')
    print(out.to_string(index=False))
if __name__=='__main__': main()
