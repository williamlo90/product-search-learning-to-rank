"""Validation-first frozen two-tower experiment; test cannot select settings."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import pandas as pd
import torch
from dense import Encoder,encode_all,search_all,top_cpu,top_cuda,sha,write
from evaluation import evaluate

ROOT=Path(__file__).resolve().parents[1];STEP=ROOT/'step-13';WORK=ROOT/'data/step-13/run'
def read(p):return json.loads(p.read_bytes())
def context():
    plan=read(STEP/'plan.json');assert sha(STEP/'plan.json')==(STEP/'plan.sha256').read_text().strip()
    inputs=read(WORK/'inputs.json');assert inputs['plan_sha256']==sha(STEP/'plan.json')
    for name,h in inputs['files_sha256'].items():assert sha(WORK/name)==h
    for name,h in plan['encoder']['files_sha256'].items():assert sha(WORK/'model'/name)==h
    torch.set_num_threads(4)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    assert torch.__version__=='2.7.1+cu126' and torch.cuda.is_available()
    assert not torch.backends.cuda.matmul.allow_tf32,'Plan requires full FP32 matmul'
    corpus=pd.read_parquet(WORK/'catalog.parquet');queries=pd.read_parquet(WORK/'queries.parquet')
    source={f.relative_to(ROOT).as_posix():sha(f) for f in [STEP/'experiment.py',STEP/'dense.py',STEP/'evaluation.py']}
    return plan,corpus,queries,source
def verify_source(source):
    for name,h in source.items():assert sha(ROOT/name)==h,'Executed source changed'
def lengths(encoder,texts):
    target=WORK/'product-token-lengths.npy';maskfile=WORK/'identical-token-sequences.npy'
    if target.exists():return np.load(target),np.load(maskfile)
    lens=np.empty(len(texts),dtype=np.int32);same=np.empty(len(texts),dtype=bool);t=time.perf_counter()
    for offset in range(0,len(texts),2048):
        batch=texts[offset:offset+2048];raw=encoder.tokenizer(batch,padding=False,truncation=False)
        a=encoder.tokenizer(batch,padding=False,truncation=True,max_length=64);b=encoder.tokenizer(batch,padding=False,truncation=True,max_length=128)
        lens[offset:offset+len(batch)]=[len(x) for x in raw['input_ids']]
        same[offset:offset+len(batch)]=[all(a[key][i]==b[key][i] for key in ['input_ids','attention_mask','token_type_ids']) for i in range(len(batch))]
        if offset%65536==0:print(f'Token audit: {offset:,}/{len(texts):,}; {time.perf_counter()-t:.1f}s',flush=True)
    assert np.array_equal(same,lens<=64);np.save(target,lens);np.save(maskfile,same)
    write(WORK/'token-audit.json',{'rows':len(texts),'identical_sequences':int(same.sum()),'over64':int((lens>64).sum()),'over128':int((lens>128).sum()),'max_tokens':int(lens.max()),'seconds':time.perf_counter()-t,'lengths_sha256':sha(target),'identical_mask_sha256':sha(maskfile)})
    return lens,same
def quality(split,method,queries,rankings,corpus,plan):
    run=ROOT/'artifacts/esci-catalog-retrieval'/plan['inputs']['catalog_retrieval_run']
    qrels=pd.read_parquet(run/'qrels.parquet',filters=[('split','==',split)])
    per,coverage,summary=evaluate(queries,rankings,qrels,corpus.product_id.tolist(),split,method)
    per.to_parquet(WORK/f'{split}-{method}-recall.parquet',index=False);coverage.to_parquet(WORK/f'{split}-{method}-coverage.parquet',index=False)
    return summary
def bm25_rankings(split,plan):
    path=ROOT/'artifacts/esci-catalog-retrieval'/plan['inputs']['catalog_retrieval_run']/'retrieved.parquet'
    rows=pd.read_parquet(path,filters=[('split','==',split)],columns=['split','query_id','rank','product_id','retrieval_score']).sort_values(['query_id','rank'])
    return {int(qid):r.product_id.tolist() for qid,r in rows.groupby('query_id',sort=False)}
def dense_rankings(split,length,queries,corpus,encoder):
    texts=queries['query'].tolist();qpath=WORK/f'{split}-queries-l{length}.npy'
    identity={'plan_sha256':sha(STEP/'plan.json'),'text_file_sha256':sha(WORK/'queries.parquet'),'split':split,'model_tokenizer_files':read(STEP/'plan.json')['encoder']['files_sha256']}
    receipt=encode_all(encoder,texts,length,qpath,f'QUERY/{split}',64,cache_identity=identity)
    query_vectors=np.load(qpath,mmap_mode='c');product_vectors=np.load(WORK/f'products-l{length}.npy',mmap_mode='c')
    t=time.perf_counter();gpu=torch.from_numpy(product_vectors).to('cuda');torch.cuda.synchronize();load=time.perf_counter()-t
    t=time.perf_counter();indices,scores=search_all(query_vectors,gpu,50,16);torch.cuda.synchronize();search=time.perf_counter()-t
    np.save(WORK/f'{split}-l{length}-indices.npy',indices);np.save(WORK/f'{split}-l{length}-scores.npy',scores)
    ids=corpus.product_id.to_numpy();ranking={int(qid):ids[head].tolist() for qid,head in zip(queries.query_id,indices)}
    # Independent exhaustive one-row scores and complete sorted head on a score-blind validation row.
    if split=='validation':
        q=query_vectors[0];cpu_scores=product_vectors@q;reference=top_cpu(cpu_scores,50)
        delta=float(np.max(np.abs(cpu_scores[indices[0]]-scores[0])))
        assert delta<2e-6
        assert np.all(scores[0][:-1]>=scores[0][1:])
        write(WORK/f'sanity-l{length}.json',{'independent_cpu_dot_max_abs_error':delta,'cpu_gpu_top50_same_set':bool(set(reference)==set(indices[0])),'exhaustive_rows':len(product_vectors),'score_scope':'Independent CPU full-corpus dot product; FP32 near ties can differ from CUDA.'})
    del gpu;torch.cuda.empty_cache()
    return ranking,{'query_encoding':receipt,'index_load_seconds':load,'batched_search_seconds':search}
def sanity(encoder,texts,lens,mask):
    short=np.flatnonzero(mask)[:8];sample=[texts[i] for i in short]
    a=encoder.encode(sample,64).cpu().numpy();b=encoder.encode(sample,128).cpu().numpy();delta=float(np.max(np.abs(a-b)))
    saved=np.load(WORK/'products-l64.npy',mmap_mode='r')[short];cached_delta=float(np.max(np.abs(a-saved)))
    assert max(delta,cached_delta)<2e-6 and np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-5)
    # Separate tower calls with the same text agree; a direct normalized dot is cosine.
    query=encoder.encode([sample[0]],64).cpu().numpy()[0];product=encoder.encode([sample[0]],64).cpu().numpy()[0]
    cosine=float(np.dot(query,product)/(np.linalg.norm(query)*np.linalg.norm(product)))
    assert abs(cosine-1)<2e-6
    write(WORK/'encoder-sanity.json',{'short_products':len(short),'length64_vs128_max_abs_error':delta,'independent_reencode_vs_saved_max_abs_error':cached_delta,'independent_same_text_query_product_cosine':cosine,'dimension':384,'architecture':encoder.model.__class__.__name__,'no_trainable_parameters':not any(p.requires_grad for p in encoder.model.parameters()),'separate_query_product_forward_calls':True})
def validate():
    plan,corpus,roster,source=context();queries=roster[roster.split=='validation'].reset_index(drop=True);encoder=Encoder(WORK/'model')
    texts=corpus.product_title.tolist();lens,identical=lengths(encoder,texts);metrics=[];timing={}
    metrics+=quality('validation','bm25',queries,bm25_rankings('validation',plan),corpus,plan)
    for length in plan['validation']['max_lengths']:
        identity={'plan_sha256':sha(STEP/'plan.json'),'text_file_sha256':sha(WORK/'catalog.parquet'),'model_tokenizer_files':plan['encoder']['files_sha256']}
        encode_all(encoder,texts,length,WORK/f'products-l{length}.npy','PRODUCT',64,reuse=WORK/'products-l64.npy' if length==128 else None,lengths=lens,reuse_mask=identical,cache_identity=identity)
        rankings,timing[str(length)]=dense_rankings('validation',length,queries,corpus,encoder)
        metrics+=quality('validation',f'dense_l{length}',queries,rankings,corpus,plan)
        print('Validation length',length,'E/S Recall@50:',next(r['macro_recall'] for r in metrics if r['method']==f'dense_l{length}' and r['k']==50 and r['relevance']=='exact_or_substitute'),flush=True)
    sanity(encoder,texts,lens,identical);verify_source(source)
    candidates=[r for r in metrics if r['method'].startswith('dense') and r['k']==50 and r['relevance']=='exact_or_substitute'];best=max(r['macro_recall'] for r in candidates)
    length=min(int(r['method'].split('l')[-1]) for r in candidates if best-r['macro_recall']<=1e-12)
    head=[r for r in metrics if r['method']==f'dense_l{length}' and r['relevance']=='exact_or_substitute'];ref=next(r['macro_recall'] for r in head if r['k']==50);k=min(r['k'] for r in head if r['macro_recall']>=.95*ref)
    write(WORK/'validation.json',{'plan_sha256':sha(STEP/'plan.json'),'source_sha256':source,'metrics':metrics,'timing':timing,'runtime':{'python':platform.python_version(),'torch':torch.__version__,'device':torch.cuda.get_device_name(),'precision':'FP32','tf32':torch.backends.cuda.matmul.allow_tf32,'model_load_seconds':encoder.load_seconds,'own_cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated()}})
    selection={'max_length':length,'k':k,'validation_report_sha256':sha(WORK/'validation.json'),'plan_sha256':sha(STEP/'plan.json'),'rule':plan['validation'],'selected_before_test':True}
    write(WORK/'selection.json',selection);(WORK/'selection.sha256').write_text(sha(WORK/'selection.json')+'\n');print('FROZEN SELECTION',json.dumps(selection),flush=True)
def test():
    plan,corpus,roster,source=context();selection=read(WORK/'selection.json');assert sha(WORK/'selection.json')==(WORK/'selection.sha256').read_text().strip()
    assert selection['validation_report_sha256']==sha(WORK/'validation.json') and selection['plan_sha256']==sha(STEP/'plan.json')
    queries=roster[roster.split=='test'].reset_index(drop=True);encoder=Encoder(WORK/'model');length=selection['max_length']
    rankings,timing=dense_rankings('test',length,queries,corpus,encoder)
    metrics=quality('test','bm25',queries,bm25_rankings('test',plan),corpus,plan)+quality('test',f'dense_l{length}',queries,rankings,corpus,plan)
    verify_source(source);write(WORK/'test.json',{'selection_sha256':sha(WORK/'selection.json'),'source_sha256':source,'metrics':metrics,'timing':timing});print('Frozen test complete:',len(queries),'queries',flush=True)
def latency():
    plan,corpus,roster,source=context();selection=read(WORK/'selection.json');assert read(WORK/'test.json')['selection_sha256']==sha(WORK/'selection.json')
    length,k=selection['max_length'],selection['k'];gpu_encoder=Encoder(WORK/'model');cpu_encoder=Encoder(WORK/'model','cpu');matrix=np.load(WORK/f'products-l{length}.npy',mmap_mode='c');gpu=torch.from_numpy(matrix).cuda();torch.cuda.synchronize();rows=[]
    for split in ['validation','test']:
        queries=roster[roster.split==split].copy();queries['hash']=queries.query_id.map(lambda q:hashlib.sha256(f'p1-step13-latency:{split}:{q}'.encode()).hexdigest());sample=queries.sort_values('hash').head(64)
        for device,encoder in [('cpu',cpu_encoder),('cuda',gpu_encoder)]:
            for row in sample.head(2).itertuples(index=False):
                q=encoder.encode([row.query],length)
                if device=='cuda':top_cuda((q@gpu.T)[0],k);torch.cuda.synchronize()
                else:top_cpu(matrix@q.numpy()[0],k)
            for row in sample.itertuples(index=False):
                encoder.sync();started=time.perf_counter();q=encoder.encode([row.query],length);encoder.sync();encoded=time.perf_counter()
                if device=='cuda':head=top_cuda((q@gpu.T)[0],k).cpu().numpy();torch.cuda.synchronize()
                else:head=top_cpu(matrix@q.numpy()[0],k)
                ended=time.perf_counter();rows.append({'split':split,'query_id':int(row.query_id),'method':'dense_'+device,'encode_ms':(encoded-started)*1000,'search_ms':(ended-encoded)*1000,'total_ms':(ended-started)*1000,'returned':len(head),'first_product_id':corpus.iloc[int(head[0])].product_id})
            print('Latency complete:',split,device,len(sample),'single queries',flush=True)
    verify_source(source);pd.DataFrame(rows).to_parquet(WORK/'dense-latency.parquet',index=False);write(WORK/'dense-latency.json',{'source_sha256':source,'selection_sha256':sha(WORK/'selection.json'),'queries_per_split_profile':64,'warmup_per_profile':2,'concurrency':1,'scope':plan['latency'],'own_cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated()})
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=['validate','test','latency']);args=parser.parse_args();{'validate':validate,'test':test,'latency':latency}[args.phase]()
if __name__=='__main__':main()
