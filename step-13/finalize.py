"""Assemble measured experiment evidence and preserve complete local vector indices."""
from pathlib import Path
import hashlib
import json
import math
import shutil
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];STEP=ROOT/'step-13';WORK=ROOT/'data/step-13/run'
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def verify_source(entries):
    for name,h in entries.items():assert sha(ROOT/name)==h,name
def main():
    plan=read(STEP/'plan.json');assert sha(STEP/'plan.json')==(STEP/'plan.sha256').read_text().strip()
    protocol=read(STEP/'latency-protocol.json');assert sha(STEP/'latency-protocol.json')==(STEP/'latency-protocol.sha256').read_text().strip();assert protocol['parent_quality_plan_sha256']==sha(STEP/'plan.json')
    validation=read(WORK/'validation.json');test=read(WORK/'test.json');selection=read(WORK/'selection.json');audit=read(WORK/'independent-audit.json');controls=read(ROOT/'data/step-13/controls.json')
    assert selection['validation_report_sha256']==sha(WORK/'validation.json') and test['selection_sha256']==sha(WORK/'selection.json') and sha(WORK/'selection.json')==(WORK/'selection.sha256').read_text().strip()
    assert not controls['failures'] and audit['passed']>0
    for report in [validation,test,audit,read(WORK/'dense-latency.json'),read(WORK/'bm25-latency.json'),read(WORK/'inputs.json')]:verify_source(report['source_sha256'])
    latency=pd.concat([pd.read_parquet(WORK/'dense-latency.parquet'),pd.read_parquet(WORK/'bm25-latency.parquet')],ignore_index=True)
    summaries=[]
    for split,rows in latency.groupby('split'):
        groups={method:group for method,group in rows.groupby('method')};assert set(groups)=={'bm25_cpu','dense_cpu','dense_cuda'}
        assert all(len(g)==64 and g.query_id.is_unique for g in groups.values())
        assert len({tuple(sorted(g.query_id.tolist())) for g in groups.values()})==1
        for method,group in groups.items():
            row={'split':split,'method':method,'queries':len(group)}
            for stage in ['encode_ms','search_ms','total_ms']:
                values=sorted(group[stage].tolist());assert all(np.isfinite(x) and x>=0 for x in values);row[stage+'_p95']=values[math.ceil(.95*len(values))-1]
            summaries.append(row)
    encoding={str(length):read(WORK/f'products-l{length}.json') for length in [64,128]}
    for length,value in encoding.items():assert sha(WORK/f'products-l{length}.npy')==value['sha256']
    report={'scope':plan['scope'],'plan_sha256':sha(STEP/'plan.json'),'latency_protocol_sha256':sha(STEP/'latency-protocol.json'),'selection':selection,'selection_sha256':sha(WORK/'selection.json'),'catalog_products':1215854,'query_counts':read(WORK/'inputs.json')['queries'],'encoder':plan['encoder'],'runtime':validation['runtime'],'validation_metrics':validation['metrics'],'test_metrics':test['metrics'],'latency':summaries,'product_encoding':encoding,'product_token_stats':read(WORK/'token-audit.json'),'query_token_stats':audit['query_token_stats'],'encoder_sanity':read(WORK/'encoder-sanity.json'),'independent_checks':audit,'fixture_controls':controls,'bm25_reference_parity':read(WORK/'bm25-latency.json'),'setup_scope':'Product encoding times include vector writes/copy and exclude hash verification. Separate export/model load/token audit/index load/batched search timings are retained. Per-request latency excludes these setup stages.','interpretation':'Known-relevant recall over the same full catalog and query roster; unjudged items remain unknown. Frozen generic bi-encoder; no ESCI fine-tuning. CPU and CUDA latency profiles are separate measurements, not pooled.'}
    comparison=[]
    for relevance in ['exact','exact_or_substitute']:
        values={r['method']:r['macro_recall'] for r in test['metrics'] if r['relevance']==relevance and r['k']==50}
        comparison.append({'relevance':relevance,'bm25':values['bm25'],'dense':values[f"dense_l{selection['max_length']}"],'dense_minus_bm25':values[f"dense_l{selection['max_length']}"]-values['bm25']})
    report['test_comparison_at50']=comparison
    report['conclusion']='BM25 retains higher macro known E and E/S Recall@50 than this frozen MiniLM baseline.' if all(r['dense_minus_bm25']<0 for r in comparison) else 'Inspect the paired recall and setup/latency results for this frozen baseline.'
    write(WORK/'report.json',report)
    sources={f.relative_to(ROOT).as_posix():sha(f) for f in sorted(STEP.glob('*')) if f.is_file() and f.name!='evidence.json'}
    files={f.relative_to(WORK).as_posix():sha(f) for f in sorted(WORK.rglob('*')) if f.is_file()}
    extras={n:ROOT/'data/step-13'/n for n in ['pilot.json','search-pilot.json','cuda-pilot.json','controls.json','cuda-dependency-install.json','model-staging.json','validation.log','test.log','latency.log','bm25-latency.log','audit.log'] if (ROOT/'data/step-13'/n).is_file()}
    files.update({'provenance/'+n:sha(p) for n,p in extras.items()})
    large=[name for name in files if name.startswith('products-l') and name.endswith('.npy')]
    manifest={'files':files,'large_vector_files':large,'source_sha256':sources,'parent_step12':plan['parent_step12'],'plan_sha256':sha(STEP/'plan.json'),'selection_sha256':sha(WORK/'selection.json'),'scope':plan['scope']}
    identity=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest();target=ROOT/'artifacts/esci-two-tower'/identity;target.mkdir(parents=True,exist_ok=True)
    for name,h in files.items():
        source=extras[name.split('/',1)[1]] if name.startswith('provenance/') else WORK/name
        output=target/name;output.parent.mkdir(parents=True,exist_ok=True)
        if output.exists():assert sha(output)==h
        else:shutil.copyfile(source,output)
    write(target/'manifest.json',dict(manifest,run_id=identity));pointer={'run_id':identity,'directory':target.relative_to(ROOT).as_posix(),'manifest_sha256':sha(target/'manifest.json')};write(STEP/'evidence.json',pointer)
    print(json.dumps(pointer,indent=2));print('Complete vector indices retained:',large,flush=True)
if __name__=='__main__':main()
