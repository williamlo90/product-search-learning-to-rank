"""Score-blind local CUDA inference and full-shape exact-search cost pilot."""
import json
from pathlib import Path
import time
import torch
from transformers import AutoModel,AutoTokenizer

ROOT=Path(__file__).resolve().parents[1]
cache=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf'
torch.set_num_threads(4);torch.set_num_interop_threads(1)
assert torch.cuda.is_available() and torch.__version__=='2.7.1+cu126'
assert 'cuda-deps' not in torch.__file__,'Do not replace the shared CUDA Torch installation'
texts=json.loads((ROOT/'data/step-13/pilot-texts.json').read_text('utf-8'))
free,total=torch.cuda.mem_get_info();tokenizer=AutoTokenizer.from_pretrained(cache,local_files_only=True)
t=time.perf_counter();model=AutoModel.from_pretrained(cache,local_files_only=True,use_safetensors=True).cuda().eval();torch.cuda.synchronize();load=time.perf_counter()-t
def encode(texts,length):
    with torch.inference_mode():
        encoded=tokenizer(texts,padding=True,truncation=True,max_length=length,return_tensors='pt').to('cuda')
        hidden=model(**encoded).last_hidden_state;mask=encoded['attention_mask'].unsqueeze(-1)
        vectors=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
        return torch.nn.functional.normalize(vectors,p=2,dim=1)
trials=[]
for length in [64,128]:
    encode(texts[:64],length);torch.cuda.synchronize();t=time.perf_counter()
    for i in range(0,len(texts),64):encode(texts[i:i+64],length)
    torch.cuda.synchronize();seconds=time.perf_counter()-t;rate=len(texts)/seconds
    trial={'max_length':length,'documents':len(texts),'batch_size':64,'seconds':seconds,'documents_per_second':rate,'full_catalog_encoding_estimate_minutes':1215854/rate/60};trials.append(trial);print(json.dumps(trial),flush=True)
query=encode(texts[:16],64)
# Synthetic matrix solely measures the full exhaustive-search shape; it is not a product index.
corpus=torch.empty((1215854,384),device='cuda',dtype=torch.float32).uniform_(-1,1)
def search():
    scores=query@corpus.T
    cut=torch.topk(scores,50,dim=1).values[:,-1]
    for i in range(len(query)):
        indices=torch.nonzero(scores[i]>=cut[i]).flatten()
        ordered=torch.argsort(scores[i,indices],descending=True,stable=True)
        indices=indices[ordered[:50]].cpu()
search();torch.cuda.synchronize();t=time.perf_counter();search();torch.cuda.synchronize();search_ms=(time.perf_counter()-t)*1000
report={'scope':'Frozen inference on512 hash-selected train titles. Full encoding estimate is linear extrapolation. Exact-search shape uses synthetic full-size FP32 vectors, not a quality experiment.','device':torch.cuda.get_device_name(),'torch':torch.__version__,'torch_path':torch.__file__,'free_gpu_bytes_before':free,'total_gpu_bytes':total,'own_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'load_seconds':load,'trials':trials,'search':{'corpus_shape':[1215854,384],'query_batch':16,'batch_ms':search_ms,'full11045query_batch_search_seconds_linear_estimate':search_ms/1000*11045/16}}
(ROOT/'data/step-13/cuda-pilot.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,indent=2),flush=True)
