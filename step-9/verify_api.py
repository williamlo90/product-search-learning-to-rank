"""Exercise the running local API and compare it with independent retrieval/inference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8761')
    args = parser.parse_args()
    import os
    os.chdir(ROOT)
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import search_api as api
    import catalog_retrieval as catalog
    checks = []
    def check(name, condition):
        assert condition, name
        checks.append(name)
    def get(path):
        try:
            with urlopen(args.url + path, timeout=120) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            return error.code, json.load(error)
    def search(query, mode='compare'):
        status, result = get('/api/search?' + urlencode({'q':query, 'mode':mode}))
        assert status == 200, result
        return result
    health = get('/api/health')[1]
    check('ready_single_resident_model', health['ready'] and health['model_load_count'] == 1)
    sample = search('wireless headphones')
    ids = lambda rows: [row['product_id'] for row in rows]
    check('same_unique_50_candidate_ids', len(set(ids(sample['results']['bm25']))) == 50 and set(ids(sample['results']['bm25'])) == set(ids(sample['results']['reranker'])))
    check('contiguous_reranker_ranks', [r['reranker_rank'] for r in sample['results']['reranker']] == list(range(1,51)))
    check('unknown_query_stays_unjudged', sample['judgment_reference'] is None and all(r['judgment'] is None for r in sample['results']['bm25']))
    check('nonnegative_additive_service_timings', all(v >= 0 for v in sample['timing_ms'].values()) and abs(sum(v for k,v in sample['timing_ms'].items() if k != 'server_total') - sample['timing_ms']['server_total']) < 1e-7)
    check('frozen_identities', sample['identities'] == health['identities'] and health['identities']['index_id'] == api.INDEX_ID and health['identities']['model_metrics_sha256'] == api.experiment.RUN_HASH)
    index = catalog.verify_index(api.INDEX_DIR)
    from contextlib import closing
    with closing(catalog.readonly(api.INDEX_DIR/'catalog.sqlite')) as connection:
        hits = catalog.retrieve(connection, sample['query'], index['policy'], k=50)
    check('independent_catalog_parity', [h[1] for h in hits] == ids(sample['results']['bm25']) and np.array_equal([h[2] for h in hits], [r['bm25_score'] for r in sample['results']['bm25']]))
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(api.MODEL_DIR/'checkpoint', local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(api.MODEL_DIR/'checkpoint', local_files_only=True, use_safetensors=True).cpu().eval()
    rows = sample['results']['bm25']
    encoded = tokenizer([sample['query']]*50, [r['title'] for r in rows], padding='max_length', truncation=True, max_length=64, return_tensors='pt')
    with torch.inference_mode():
        scores = (model(**encoded).logits.float().softmax(-1) @ torch.tensor([1.,.1,.01,0.])).numpy()
    delta = float(np.max(np.abs(scores - np.array([r['reranker_score'] for r in rows]))))
    check('independent_checkpoint_scores', delta <= 1e-6)
    order = sorted(range(50), key=lambda i:(-float(scores[i]),i))
    check('independent_checkpoint_ranking', [rows[i]['product_id'] for i in order] == ids(sample['results']['reranker']))
    baseline, neural = search(sample['query'],'bm25'), search(sample['query'],'reranker')
    check('bm25_mode_skips_model', set(baseline['results']) == {'bm25'} and baseline['runtime']['request_model_batch'] == 0 and all(r['reranker_score'] is None for r in baseline['results']['bm25']))
    check('reranker_mode_parity', set(neural['results']) == {'reranker'} and ids(neural['results']['reranker']) == ids(sample['results']['reranker']))
    bad = [('', 'EMPTY_QUERY'), ('  ', 'EMPTY_QUERY'), ('x'*257,'QUERY_TOO_LONG'), ('line\nfeed','INVALID_QUERY'), (' '.join(['term']*33),'TOO_MANY_TERMS')]
    errors=[]
    for query, code in bad:
        status, result = get('/api/search?' + urlencode({'q':query}))
        check('input_'+code+'_'+str(len(query)), status == 422 and result['error']['code'] == code)
        errors.append({'case':code,'status':status,'error':result['error']})
    for path, code in [('/api/search?q=shoe&mode=invalid','INVALID_REQUEST'),('/api/search?q=shoe&q=hat','DUPLICATE_PARAMETER'),('/api/search?q=shoe&mode=bm25&mode=compare','DUPLICATE_PARAMETER')]:
        status,result=get(path);check('request_'+path,status==422 and result['error']['code']==code)
    unicode = search('café 日本語')
    check('unicode_input', unicode['query'] == 'café 日本語')
    coverage = pd.read_parquet(api.RUN_DIR/'query_coverage.parquet')
    qrels = pd.read_parquet(api.RUN_DIR/'qrels.parquet')
    recall = pd.read_parquet(api.RUN_DIR/'query_recall.parquet')
    examples=[]; responses={}
    empty = coverage[coverage.returned == 0].sort_values(['split','query_id']).iloc[0]
    empty_result=search(empty.query)
    check('empty_retrieval_both_modes', empty_result['candidate_count']==0 and empty_result['results']=={'bm25':[],'reranker':[]})
    examples.append({'kind':'empty_retrieval','label':'No catalog matches','query':empty.query,'query_id':int(empty.query_id),'split':empty.split,'note':'This frozen query returns no products from the catalog index; neither ranking has candidates.'})
    responses['empty_retrieval']=empty_result
    misses=recall[(recall.relevance=='exact') & (recall.k==50) & (recall.known_relevant>0) & (recall.hits==0)]
    miss=misses.sort_values(['split','query_id']).iloc[0]
    row=coverage[(coverage.split==miss.split)&(coverage.query_id==miss.query_id)].iloc[0]
    missed=search(row.query)
    check('known_positive_retrieval_miss', not any(r['judgment']=='E' for r in missed['results']['bm25']))
    examples.append({'kind':'retrieval_miss','label':'Known exact products missed','query':row.query,'query_id':int(row.query_id),'split':row.split,'known_exact_products':int(miss.known_relevant),'note':f"None of {int(miss.known_relevant)} known exact products enters the head of 50. Reranking cannot recover products outside that head; unjudged results remain unknown."})
    responses['retrieval_miss']=missed
    scanned=0
    for row in coverage[coverage.split=='validation'].sort_values('query_id').itertuples(index=False):
        result=search(row.query);scanned+=1
        before={r['product_id']:r for r in result['results']['bm25']}
        regressions=[r for r in result['results']['reranker'] if r['judgment']=='E' and before[r['product_id']]['bm25_rank']<=10 and r['reranker_rank']>10]
        if regressions:
            product=regressions[0]
            examples.append({'kind':'reranking_regression','label':'Exact product moves down','query':row.query,'query_id':int(row.query_id),'split':row.split,'product_id':product['product_id'],'bm25_rank':product['bm25_rank'],'reranker_rank':product['reranker_rank'],'note':f"Known exact product {product['product_id']} moves from BM25 rank {product['bm25_rank']} to reranked rank {product['reranker_rank']}, outside the top 10. This is a judged-product regression; other products may be unjudged."})
            responses['reranking_regression']=result
            break
        assert scanned < 150, 'No supported regression in bounded validation scan'
    check('supported_reranking_regression', len(examples)==3)
    for result in responses.values():
        ref=result['judgment_reference'];known=dict(zip(*(qrels[(qrels.split==ref['split'])&(qrels.query_id==ref['query_id'])][['product_id','esci_label']].values.T)))
        check('exact_pair_judgments_'+str(ref['query_id']), all(r['judgment']==known.get(r['product_id']) for r in result['results']['bm25']))
    with ThreadPoolExecutor(max_workers=2) as pool:
        concurrent=list(pool.map(search,['running shoes','coffee maker']))
    check('concurrent_recovery', all(r['candidate_count']<=50 for r in concurrent) and search('wireless headphones')['candidate_count']==50)
    check('resident_model_reused', get('/api/health')[1]['model_load_count']==1)
    with urlopen(args.url+'/search?'+urlencode({'q':'wireless headphones'}),timeout=120) as response:
        fallback=response.read().decode('utf-8')
    check('native_no_script_search', '<ol>' in fallback and 'wireless headphones' in fallback and 'name="q"' in fallback)
    invalid=' '.join(['term']*33)
    try:
        urlopen(args.url+'/search?'+urlencode({'q':invalid}),timeout=120)
        raise AssertionError('Fallback accepted invalid input')
    except HTTPError as error:
        body=error.read().decode('utf-8')
        check('native_fallback_preserves_invalid_query',error.code==422 and invalid in body and 'role="alert"' in body)
    (ROOT/'step-9/examples.json').write_text(json.dumps({'examples':examples},indent=2)+'\n',encoding='utf-8')
    evidence={'checks':checks,'passed':len(checks),'health':health,'sample':sample,'examples':responses,'input_errors':errors,'independent_score_max_abs_error':delta,'regression_validation_queries_scanned':scanned,'concurrent_timings':[r['timing_ms'] for r in concurrent],'scope':'Local CPU functional checks; per-request timings, not a load-test p95.'}
    out=ROOT/'data/step-9/api-verification.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'passed':len(checks),'score_max_abs_error':delta,'examples':examples,'evidence_sha256':hashlib.sha256(out.read_bytes()).hexdigest()},indent=2))


if __name__=='__main__':
    main()
