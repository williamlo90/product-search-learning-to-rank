"""Verify the pinned local snapshot; optionally fetch only its declared files."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--download',action='store_true');args=parser.parse_args()
    plan=json.loads((ROOT/'step-13/plan.json').read_bytes());model=plan['encoder'];cache=Path.home()/'.cache/huggingface/hub'
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=model['model'],revision=model['revision'],cache_dir=cache,allow_patterns=list(model['files_sha256']))
    snapshot=cache/('models--'+model['model'].replace('/','--'))/'snapshots'/model['revision']
    for name,expected in model['files_sha256'].items():
        path=snapshot/name
        if not path.is_file():raise FileNotFoundError('Pinned model file missing; use the documented optional --download staging step: '+name)
        with path.open('rb') as handle:actual=hashlib.file_digest(handle,'sha256').hexdigest()
        assert actual==expected,name
    output=ROOT/'data/step-13/model-staging.json';output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({'model':model['model'],'revision':model['revision'],'verified_files':len(model['files_sha256']),'download_requested':args.download,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n',encoding='utf-8')
    print(output.read_text('utf-8'))
if __name__=='__main__':main()
