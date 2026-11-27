"""Saved frozen-bi-encoder review; no network, CUDA, model imports or training."""
from pathlib import Path
import hashlib
import json

def load(root,verify_large=False):
    root=Path(root);read=lambda p:json.loads(p.read_bytes())
    def sha(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    path=root/'step-13/evidence.json'
    if not path.exists():raise FileNotFoundError('Prepare the cached model/catalog and follow step-13/README.md through validation, frozen test, latency, audit and finalization.')
    pointer=read(path);directory=root/pointer['directory'];manifest=read(directory/'manifest.json');assert sha(directory/'manifest.json')==pointer['manifest_sha256']
    canonical={k:v for k,v in manifest.items() if k!='run_id'};identity=hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(',',':')).encode()).hexdigest();assert identity==pointer['run_id']==manifest['run_id']
    for name,h in manifest['files'].items():
        if not verify_large and name in manifest['large_vector_files']:
            assert (directory/name).is_file();continue
        assert sha(directory/name)==h,name
    for name,h in manifest['source_sha256'].items():assert sha(root/name)==h,name
    report=read(directory/'report.json');assert report['selection_sha256']==manifest['selection_sha256']
    assert report['catalog_products']==1215854 and report['query_counts']=={'test':8956,'validation':2089}
    assert not report['fixture_controls']['failures']
    return pointer,manifest,report
