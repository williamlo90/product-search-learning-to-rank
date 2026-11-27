"""Saved local deployment review; no Docker, network or model imports."""
import hashlib
import json
from pathlib import Path


def load(root):
    root=Path(root);read=lambda p:json.loads(p.read_bytes())
    def sha(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    pointer_path=root/'step-11/evidence.json'
    if not pointer_path.is_file():raise FileNotFoundError('Prepare the accepted Step 10 image and follow step-11/README.md through seal.')
    pointer=read(pointer_path);directory=root/pointer['directory'];manifest=read(directory/'manifest.json')
    if sha(directory/'manifest.json')!=pointer['manifest_sha256']:raise ValueError('Evidence checksum differs')
    canonical={k:v for k,v in manifest.items() if k!='run_id'}
    identity=hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if identity!=manifest['run_id'] or identity!=pointer['run_id']:raise ValueError('Run identity differs')
    for name,expected in manifest['files'].items():
        if sha(directory/name)!=expected:raise ValueError('Saved evidence changed: '+name)
    for name,expected in manifest['source_sha256'].items():
        if sha(root/name)!=expected:raise ValueError('Step 11 source changed: '+name)
    plan=read(root/'step-11/deployment-plan.json')
    if sha(root/'step-11/deployment-plan.json')!=manifest['plan_sha256']:raise ValueError('Plan differs')
    verified=read(directory/'verification.json');browser=read(directory/'browser/report.json');restart=read(directory/'restart.json');stopped=read(directory/'stopped.json')
    if verified['passed']!=len(verified['checks']) or browser['passed']!=len(browser['checks']) or not restart['passed'] or any(x['running'] or x['endpoint_reachable'] for x in stopped.values()):raise ValueError('Incomplete deployment evidence')
    return pointer,plan,verified,browser,restart,stopped
