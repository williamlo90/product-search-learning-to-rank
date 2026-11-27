"""Independent pooling/reencoding and FP64 returned-score checks; no label tuning."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel,AutoTokenizer

ROOT=Path(__file__).resolve().parents[1];STEP=ROOT/'step-13';WORK=ROOT/'data/step-13/run'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    selection=json.loads((WORK/'selection.json').read_bytes());assert json.loads((WORK/'test.json').read_bytes())['selection_sha256']==sha(WORK/'selection.json')
    model=AutoModel.from_pretrained(WORK/'model',local_files_only=True,use_safetensors=True).cuda().eval();tokenizer=AutoTokenizer.from_pretrained(WORK/'model',local_files_only=True)
    corpus=pd.read_parquet(WORK/'catalog.parquet');queries=pd.read_parquet(WORK/'queries.parquet');lens=np.load(WORK/'product-token-lengths.npy');checks=[];errors=[]
    def independent(text,length):
        encoded=tokenizer([text],truncation=True,max_length=length,padding=True,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            hidden=model(**encoded).last_hidden_state
            weights=encoded['attention_mask'].float();weights=weights/weights.sum(1,keepdim=True)
            pooled=torch.bmm(weights.unsqueeze(1),hidden).squeeze(1)
            pooled=pooled/torch.linalg.vector_norm(pooled,dim=1,keepdim=True)
        return pooled.cpu().numpy()[0]
    for length in [64,128]:
        vectors=np.load(WORK/f'products-l{length}.npy',mmap_mode='r');sample=np.r_[np.flatnonzero(lens<=64)[:8],np.flatnonzero(lens>64)[:8]]
        for index in sample:
            vector=independent(corpus.iloc[int(index)].product_title,length);delta=float(np.max(np.abs(vector-vectors[index])));assert delta<2e-6;errors.append(delta)
        checks.append(f'independent_pool_and_product_row_mapping_l{length}_{len(sample)}rows')
    token_stats={}
    for split in ['validation','test']:
        q=queries[queries.split==split].reset_index(drop=True);raw=tokenizer(q['query'].tolist(),padding=False,truncation=False)['input_ids'];lengths=np.array([len(x) for x in raw]);token_stats[split]={'queries':len(q),'max_tokens':int(lengths.max()),'over64':int((lengths>64).sum()),'over128':int((lengths>128).sum())}
        lengths_to_check=[64,128] if split=='validation' else [selection['max_length']]
        for length in lengths_to_check:
            qvectors=np.load(WORK/f'{split}-queries-l{length}.npy',mmap_mode='r');products=np.load(WORK/f'products-l{length}.npy',mmap_mode='r');indices=np.load(WORK/f'{split}-l{length}-indices.npy');scores=np.load(WORK/f'{split}-l{length}-scores.npy')
            for i in range(4):
                independent_q=independent(q.iloc[i]['query'],length);delta=float(np.max(np.abs(independent_q-qvectors[i])));assert delta<2e-6;errors.append(delta)
                exact=np.asarray(products[indices[i]],dtype=np.float64)@np.asarray(qvectors[i],dtype=np.float64)
                delta=float(np.max(np.abs(exact-scores[i])));assert delta<2e-6;errors.append(delta)
            checks.append(f'independent_query_pool_and_fp64_returned_cosines_{split}_l{length}')
    result={'checks':checks,'passed':len(checks),'max_abs_difference':max(errors),'tolerance':2e-6,'query_token_stats':token_stats,'scope':'Independent attention-normalized weighted pooling, short/long product row mapping, separate query inputs and FP64 returned-vector cosine checks; no test setting selection.','source_sha256':{'step-13/audit_vectors.py':sha(STEP/'audit_vectors.py')}}
    (WORK/'independent-audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
