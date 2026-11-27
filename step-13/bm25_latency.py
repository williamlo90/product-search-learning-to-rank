"""Fresh BM25 latency/parity on the frozen index's original Unicode/SQLite runtime."""
from contextlib import closing
from pathlib import Path
import hashlib
import json
import math
import platform
import sys
import time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];STEP=ROOT/'step-13';WORK=ROOT/'data/step-13/run'
sys.path.insert(0,str(ROOT))
import catalog_retrieval as catalog
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    plan=json.loads((STEP/'plan.json').read_bytes());selection=json.loads((WORK/'selection.json').read_bytes())
    assert json.loads((WORK/'test.json').read_bytes())['selection_sha256']==sha(WORK/'selection.json')
    index=ROOT/'artifacts/esci-catalog-index'/plan['catalog']['index_id'];reference=ROOT/'artifacts/esci-catalog-retrieval'/plan['inputs']['catalog_retrieval_run'];manifest,_=catalog.review(reference,index)
    roster=pd.read_parquet(WORK/'queries.parquet');k=selection['k'];rows=[]
    saved=pd.read_parquet(reference/'retrieved.parquet',columns=['split','query_id','rank','docid','retrieval_score'])
    with closing(catalog.readonly(index/'catalog.sqlite')) as connection:
        for split in ['validation','test']:
            queries=roster[roster.split==split].copy();queries['hash']=queries.query_id.map(lambda q:hashlib.sha256(f'p1-step13-latency:{split}:{q}'.encode()).hexdigest());sample=queries.sort_values('hash').head(64)
            for row in sample.head(2).itertuples(index=False):catalog.retrieve(connection,row.query,manifest['policy'],k=k)
            for row in sample.itertuples(index=False):
                t=time.perf_counter();hits=catalog.retrieve(connection,row.query,manifest['policy'],k=k);elapsed=(time.perf_counter()-t)*1000
                expected=saved[(saved.split==split)&(saved.query_id==row.query_id)].sort_values('rank').head(k)
                assert [h[0] for h in hits]==expected.docid.tolist()
                assert np.allclose([h[2] for h in hits],expected.retrieval_score.to_numpy(),rtol=0,atol=1e-12)
                rows.append({'split':split,'query_id':int(row.query_id),'method':'bm25_cpu','encode_ms':0.,'search_ms':elapsed,'total_ms':elapsed,'returned':len(hits),'first_product_id':hits[0][1] if hits else None})
    pd.DataFrame(rows).to_parquet(WORK/'bm25-latency.parquet',index=False)
    report={'source_sha256':{'step-13/bm25_latency.py':sha(STEP/'bm25_latency.py')},'selection_sha256':sha(WORK/'selection.json'),'queries_per_split':64,'warmup_per_split':2,'concurrency':1,'python':platform.python_version(),'sqlite':manifest['sqlite'],'unicode':manifest['unicode'],'saved_reference_parity_queries':len(rows),'scope':'Fresh CPU frozen-catalog retrieval only; immutable index already open; excludes loading/hash verification. Same score-blind roster as dense latency. CPU/GPU profiles remain device-labelled.'}
    (WORK/'bm25-latency.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
