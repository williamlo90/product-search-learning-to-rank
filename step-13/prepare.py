"""Verify accepted inputs and export the complete label-blind catalog/query roster."""
from pathlib import Path
from contextlib import closing
import hashlib
import json
import shutil
import sys
import time
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];STEP=ROOT/'step-13';WORK=ROOT/'data/step-13/run'
sys.path.insert(0,str(ROOT))
import catalog_retrieval as catalog
import esci_bm25 as bm25
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
def main():
    WORK.mkdir(parents=True,exist_ok=True);plan=read(STEP/'plan.json');assert sha(STEP/'plan.json')==(STEP/'plan.sha256').read_text().strip()
    parent=plan['parent_step12'];d=ROOT/parent['directory'];assert sha(d/'manifest.json')==parent['manifest_sha256']
    for name,h in read(d/'manifest.json')['source_sha256'].items():assert sha(ROOT/name)==h,name
    for name,h in bm25.STEP2_HASHES.items():assert sha(ROOT/'artifacts/esci-us-task1'/bm25.BUNDLE_ID/name)==h
    index=ROOT/'artifacts/esci-catalog-index'/plan['catalog']['index_id'];run=ROOT/'artifacts/esci-catalog-retrieval'/plan['inputs']['catalog_retrieval_run']
    manifest,report=catalog.review(run,index);assert manifest['database_sha256']==plan['catalog']['database_sha256']
    t=time.perf_counter()
    with closing(catalog.readonly(index/'catalog.sqlite')) as connection:
        corpus=pd.read_sql_query('SELECT docid,product_locale,product_id,product_title FROM products ORDER BY docid',connection)
    assert len(corpus)==plan['catalog']['size'] and corpus.product_id.is_unique and corpus.product_id.is_monotonic_increasing
    assert corpus.docid.tolist()==list(range(1,len(corpus)+1))
    corpus.to_parquet(WORK/'catalog.parquet',index=False)
    roster=pd.read_parquet(run/'query_coverage.parquet',columns=['split','query_id','query']).sort_values(['split','query_id']).reset_index(drop=True)
    assert roster.groupby('split').size().to_dict()=={'test':8956,'validation':2089} and roster.query_id.is_unique
    roster.to_parquet(WORK/'queries.parquet',index=False)
    model=Path.home()/'.cache/huggingface/hub'/('models--'+plan['encoder']['model'].replace('/','--'))/'snapshots'/plan['encoder']['revision']
    for name,h in plan['encoder']['files_sha256'].items():
        assert sha(model/name)==h,name
        target=WORK/'model'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(model/name,target)
    files={n:sha(WORK/n) for n in ['catalog.parquet','queries.parquet']}
    write(WORK/'inputs.json',{'plan_sha256':sha(STEP/'plan.json'),'files_sha256':files,'catalog_products':len(corpus),'queries':roster.groupby('split').size().to_dict(),'export_seconds':time.perf_counter()-t,'index_id':manifest['index_id'],'database_sha256':manifest['database_sha256'],'bm25_reference_report_sha256':sha(run/'report.json'),'source_sha256':{'step-13/prepare.py':sha(STEP/'prepare.py')}})
    print(json.dumps(read(WORK/'inputs.json'),indent=2),flush=True)
if __name__=='__main__':main()
