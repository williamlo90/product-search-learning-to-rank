"""Saved monitoring review without Docker, endpoints or model imports."""
import hashlib
import json
from pathlib import Path


def load(root):
    root=Path(root);read=lambda p:json.loads(p.read_bytes())
    def sha(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    p=root/'step-12/evidence.json'
    if not p.exists():raise FileNotFoundError('Follow step-12/README.md to create, stop and seal the local probe/recovery evidence.')
    pointer=read(p);directory=root/pointer['directory'];manifest=read(directory/'manifest.json')
    assert sha(directory/'manifest.json')==pointer['manifest_sha256']
    canonical={k:v for k,v in manifest.items() if k!='run_id'}
    assert hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(',',':')).encode()).hexdigest()==pointer['run_id']==manifest['run_id']
    for name,h in manifest['files'].items():assert sha(directory/name)==h,name
    for name,h in manifest['source_sha256'].items():assert sha(root/name)==h,name
    plan=read(root/'step-12/monitoring-plan.json');compatible=read(root/'step-12/compatible-package.json')
    assert sha(root/'step-12/monitoring-plan.json')==manifest['plan_sha256']
    probe=read(directory/'probe.json');controls=read(directory/'controls.json');recovery=read(directory/'recovery.json');stopped=read(directory/'stopped.json')
    assert not controls['failures'] and recovery['passed'] and not stopped['endpoint_reachable'] and all(not x['running'] for x in stopped['containers'].values())
    return pointer,plan,compatible,probe,controls,recovery,stopped
