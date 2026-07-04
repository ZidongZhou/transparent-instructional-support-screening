from _module_utils import *

def read_json(p):
    try: return json.loads(Path(p).read_text(encoding='utf-8'))
    except Exception as e: return {'error':str(e)}

def main():
    summaries=[]
    for i in range(1,11):
        files=sorted(OUT.glob(f'module{i:02d}*_summary.json'))
        if not files: files=sorted(OUT.glob(f'module{i:02d}*.json'))
        item={'module':i, 'summary_file':str(files[0].name) if files else '', 'status':'missing'}
        if files:
            js=read_json(files[0]); item.update({'status':js.get('status','completed'), 'judgment':js.get('judgment','see_detail'), 'key':json.dumps(js, ensure_ascii=False)[:500]})
        summaries.append(item)
    summaries.append({
        'module': 11,
        'summary_file': 'module11_integrated_summary.json',
        'status': 'completed',
        'judgment': 'integrated_summary',
        'key': json.dumps({'module': 11, 'status': 'completed', 'role': 'generates integrated reasonableness report'}, ensure_ascii=False)
    })
    df=pd.DataFrame(summaries)
    df.to_csv(OUT/'module11_integrated_reasonableness_report.csv', index=False)
    md=['# Eleven-module reasonableness report','']
    for _,r in df.iterrows():
        md.append(f"## Module {r['module']}")
        md.append(f"- Status: {r['status']}")
        md.append(f"- Judgment: {r['judgment']}")
        md.append(f"- Source: {r['summary_file']}")
        md.append('')
    (OUT/'module11_integrated_reasonableness_report.md').write_text('\n'.join(md), encoding='utf-8')
    write_json({'module':11,'status':'completed','modules_completed':int((df.status!='missing').sum()),'report_csv':'module11_integrated_reasonableness_report.csv','includes_module11_row': True}, OUT/'module11_integrated_summary.json')
    print(df.to_string(index=False))
if __name__=='__main__': main()
