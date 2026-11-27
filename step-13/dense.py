"""Frozen, independently encoded towers and exhaustive FP32 cosine retrieval."""
import json
import hashlib
from pathlib import Path
import time
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')

class Encoder:
    def __init__(self,modeldir,device='cuda'):
        self.device=device;t=time.perf_counter()
        self.tokenizer=AutoTokenizer.from_pretrained(modeldir,local_files_only=True)
        self.model=AutoModel.from_pretrained(modeldir,local_files_only=True,use_safetensors=True).to(device).eval()
        assert self.model.__class__.__name__=='BertModel' and self.model.dtype==torch.float32
        for p in self.model.parameters():p.requires_grad_(False)
        self.sync();self.load_seconds=time.perf_counter()-t
    def sync(self):
        if self.device=='cuda':torch.cuda.synchronize()
    def lengths(self,texts):return np.array([len(x) for x in self.tokenizer(texts,padding=False,truncation=False)['input_ids']],dtype=np.int32)
    def encode(self,texts,length):
        with torch.inference_mode():
            x=self.tokenizer(texts,padding=True,truncation=True,max_length=length,return_tensors='pt').to(self.device)
            h=self.model(**x).last_hidden_state;mask=x['attention_mask'].unsqueeze(-1)
            vectors=(h*mask).sum(1)/mask.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(vectors,p=2,dim=1)

def encode_all(encoder,texts,length,path,kind,batch=64,reuse=None,lengths=None,reuse_mask=None,cache_identity=None):
    receipt=path.with_suffix('.json')
    assert cache_identity is not None,'An explicit frozen input/model identity is required'
    contract={'identity':cache_identity,'max_length':length,'kind':kind,'rows':len(texts),'dimension':384,'dtype':'float32','batch':batch,'pooling':'attention-mask mean and L2 normalize','encoder_source_sha256':sha(Path(__file__)),'reused_vectors_sha256':sha(reuse) if reuse else None}
    if receipt.exists():
        saved=json.loads(receipt.read_bytes());assert saved.get('cache_contract')==contract,'Stale embedding cache contract';assert sha(path)==saved['sha256'];return saved
    started=time.perf_counter();n=len(texts)
    vectors=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(n,384))
    if reuse is not None:
        assert reuse_mask is not None and np.array_equal(reuse_mask,lengths<=64)
        vectors[:]=np.load(reuse,mmap_mode='r');order=np.flatnonzero(~reuse_mask)
    else:order=np.arange(n)
    if lengths is not None:order=order[np.argsort(lengths[order],kind='stable')]
    for offset in range(0,len(order),batch):
        rows=order[offset:offset+batch];output=encoder.encode([texts[i] for i in rows],length).cpu().numpy()
        assert np.isfinite(output).all() and np.allclose(np.linalg.norm(output,axis=1),1,atol=1e-5)
        vectors[rows]=output
        if offset==0 or (offset//batch+1)%256==0 or offset+batch>=len(order):
            done=min(offset+batch,len(order));elapsed=time.perf_counter()-started;eta=(len(order)-done)*elapsed/max(done,1)
            print(f'{kind} length{length}: {done:,}/{len(order):,} encoded; elapsed{elapsed:.1f}s ETA{eta:.1f}s',flush=True)
    vectors.flush();del vectors
    result={'kind':kind,'max_length':length,'rows':n,'dimension':384,'encoded_rows':len(order),'reused_identical_token_rows':n-len(order),'seconds':time.perf_counter()-started,'bytes':path.stat().st_size,'sha256':sha(path),'device':encoder.device,'batch_size':batch,'cache_contract':contract}
    write(receipt,result);return result

def top_cpu(scores,k):
    k=min(k,len(scores));cut=np.partition(scores,len(scores)-k)[len(scores)-k];indices=np.flatnonzero(scores>=cut)
    return indices[np.lexsort((indices,-scores[indices]))[:k]]

def top_cuda(scores,k):
    # topk supplies only a cutoff: expand its entire tie group before stable product-ID ordering.
    cutoff=torch.topk(scores,k,dim=-1).values[-1]
    indices=torch.nonzero(scores>=cutoff).flatten()
    return indices[torch.argsort(scores[indices],descending=True,stable=True)[:k]]

def search_all(query_vectors,corpus_gpu,k,batch=16):
    rows=np.empty((len(query_vectors),k),dtype=np.int32);scores_out=np.empty((len(query_vectors),k),dtype=np.float32)
    for offset in range(0,len(query_vectors),batch):
        q=torch.as_tensor(np.asarray(query_vectors[offset:offset+batch]),device='cuda');scores=q@corpus_gpu.T
        for i in range(len(q)):
            indices=top_cuda(scores[i],k);rows[offset+i]=indices.cpu().numpy();scores_out[offset+i]=scores[i,indices].cpu().numpy()
        if offset==0 or (offset//batch+1)%64==0 or offset+batch>=len(query_vectors):print(f'Exact scan: {min(offset+batch,len(query_vectors)):,}/{len(query_vectors):,} queries',flush=True)
    return rows,scores_out
