"""Pure response gate shared by controlled CI and real staging. No model mocks here."""
import math


def require(value, message):
    if not value:
        raise ValueError(message)


def verify_response(actual, reference, mode, tolerance):
    require(actual['query']==reference['query'],'query')
    require(actual['mode']==mode,'mode')
    require(actual['identities']==reference['identities'],'identities')
    count=reference['candidate_count']
    require(actual['candidate_count']==count<=50,'candidate cap')
    modes=['bm25','reranker'] if mode=='compare' else [mode]
    require(set(actual['results'])==set(modes),'mode result keys')
    for name in modes:
        rows,expected=actual['results'][name],reference['results'][name]
        require(len(rows)==count and len({r['product_id'] for r in rows})==count,'candidate uniqueness')
        require({r['product_id'] for r in rows}=={r['product_id'] for r in expected},'candidate identity parity')
        if name=='bm25':
            require([r['product_id'] for r in rows]==[r['product_id'] for r in expected],'BM25 ranking parity')
        else:
            require(rows==sorted(rows,key=lambda row:(-row['reranker_score'],row['bm25_rank'])),'actual score ordering and stable ties')
            require([r['reranker_rank'] for r in rows]==list(range(1,count+1)),'actual position ranks')
        by_id={r['product_id']:r for r in expected}
        for row in rows:
            ref=by_id[row['product_id']]
            for key in ['product_id','product_locale','title','bm25_rank','judgment']:
                require(row[key]==ref[key],key)
            require(math.isfinite(row['bm25_score']) and math.isclose(row['bm25_score'],ref['bm25_score'],rel_tol=0,abs_tol=tolerance['bm25_atol']),'BM25 score')
            if mode=='bm25':
                require(row['reranker_score'] is None and row['reranker_rank'] is None and row['rank_change'] is None,'BM25 skips reranker')
            else:
                require(row['rank_change']==row['bm25_rank']-row['reranker_rank'],'rank movement arithmetic')
                require(math.isfinite(row['reranker_score']) and math.isclose(row['reranker_score'],ref['reranker_score'],rel_tol=tolerance['reranker_rtol'],abs_tol=tolerance['reranker_atol']),'reranker score')
    timings=actual['timing_ms']
    require(set(timings)=={'queue','retrieval','lookup','rerank','format','server_total'},'timing fields')
    require(all(isinstance(v,(int,float)) and math.isfinite(v) and v>=0 for v in timings.values()),'finite timings')
    require(abs(sum(v for k,v in timings.items() if k!='server_total')-timings['server_total'])<1e-6,'additive service time')
    require(actual['runtime']['device']=='CPU' and actual['runtime']['precision']=='FP32','CPU runtime')
    require(actual['runtime']['request_model_batch']==(0 if mode=='bm25' else count),'request batch')
    require(actual['judgment_reference']==reference['judgment_reference'],'judgment query scope')
    require(bool(actual['request_id']) and bool(actual['timing_scope']),'request metadata')
    if mode=='compare':
        require({r['product_id'] for r in actual['results']['bm25']}=={r['product_id'] for r in actual['results']['reranker']},'shared candidate IDs')
        require({r['product_id']:r for r in actual['results']['bm25']}=={r['product_id']:r for r in actual['results']['reranker']},'shared product fields')
    if mode!='bm25':
        ranked=sorted(actual['results'][modes[-1]],key=lambda row:row['reranker_rank'])
        require([r['reranker_rank'] for r in ranked]==list(range(1,count+1)),'contiguous reranker ranks')
        require(ranked==sorted(ranked,key=lambda row:(-row['reranker_score'],row['bm25_rank'])),'rank/score consistency')
        # Product-level score bounds retain the prospective tolerance. A reversed clear-score pair
        # cannot pass these bounds; only numerical-neighbor movements are permitted across platforms.
        expected={r['product_id']:r for r in reference['results']['reranker']}
        for i,left in enumerate(ranked):
            for right in ranked[i+1:]:
                a,b=expected[left['product_id']],expected[right['product_id']]
                if a['reranker_rank']>b['reranker_rank']:
                    budget=2*tolerance['reranker_atol']+tolerance['reranker_rtol']*(abs(a['reranker_score'])+abs(b['reranker_score']))
                    require(b['reranker_score']-a['reranker_score']<=budget,'clear-score reference inversion')
    return True
