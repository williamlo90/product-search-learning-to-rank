"""Verify saved evidence only; imports no Docker, model or catalog runtime."""
import hashlib
import json
from pathlib import Path


def load(root=None):
    root=Path(root) if root else Path(__file__).resolve().parents[1]
    pointer_path=root/'step-10/evidence.json'
    if not pointer_path.exists():raise FileNotFoundError('Run the provisioned container staging chain in step-10/README.md, then seal evidence.')
    read=lambda p:json.loads(p.read_bytes())
    def sha(path):
        with path.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()
    pointer=read(pointer_path);directory=root/pointer['directory'];manifest=read(directory/'manifest.json')
    if sha(directory/'manifest.json')!=pointer['manifest_sha256']:raise ValueError('Evidence manifest checksum differs')
    canonical={k:v for k,v in manifest.items() if k!='run_id'}
    identity=hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if identity!=pointer['run_id'] or identity!=manifest['run_id']:raise ValueError('Evidence identity differs')
    for name,value in manifest['files'].items():
        if sha(directory/name)!=value:raise ValueError('Evidence changed: '+name)
    for name,value in manifest['source_sha256'].items():
        if sha(root/name)!=value:raise ValueError('Source changed: '+name)
    accepted=read(root/'step-10/accepted.json')
    for name,value in accepted['source_sha256'].items():
        if sha(root/name)!=value:raise ValueError('Accepted application changed: '+name)
    stage=read(directory/'staging.json');controlled=read(directory/'controlled.json');prepared=read(directory/'prepared.json')
    if controlled['failures'] or stage['passed']!=len(stage['checks']):raise ValueError('Incomplete gates')
    if stage['context_id']!=prepared['context_id'] or stage['image_id']!=manifest['image_id']:raise ValueError('Build/run identity differs')
    return pointer,manifest,prepared,controlled,stage
