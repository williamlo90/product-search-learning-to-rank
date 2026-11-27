"""Seal saved local API and browser checks without running training or inference."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':')).encode()

def main():
    api = ROOT/'data/step-9/api-verification.json'
    browser = ROOT/'data/step-9/browser/report.json'
    design = ROOT/'data/step-9/design-review/report.json'
    assert json.loads(api.read_bytes())['passed'] >= 30
    assert json.loads(browser.read_bytes())['passed'] >= 23
    assert not json.loads(design.read_bytes())['findings']
    files={'api-verification.json':api}
    for name in ['browser','design-review']:
        for path in sorted((ROOT/'data/step-9'/name).glob('*')):
            if path.is_file(): files[f'{name}/{path.name}']=path
    sources=[ROOT/'search_api.py', ROOT/'.taste-skill/direction.json']
    sources.extend(p for p in sorted((ROOT/'step-9').rglob('*')) if p.is_file() and p.suffix in {'.py','.ps1','.mjs','.json','.html','.css','.js','.md','.woff2','.txt'} and p.name!='evidence.json')
    manifest={'files':{name:digest(path) for name,path in files.items()},'source_sha256':{p.relative_to(ROOT).as_posix():digest(p) for p in sources},'scope':'Real local CPU API and browser functional evidence; browser network failure/latency are emulated; no live load-test p95.','font':'Bundled local Geist with SIL OFL. No font download.'}
    identity=hashlib.sha256(canonical(manifest)).hexdigest()
    directory=ROOT/'artifacts/esci-local-app'/identity
    directory.mkdir(parents=True,exist_ok=True)
    for name,path in files.items():
        target=directory/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists(): assert digest(target)==digest(path)
        else: shutil.copyfile(path,target)
    manifest['run_id']=identity
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    pointer={'run_id':identity,'directory':directory.relative_to(ROOT).as_posix(),'manifest_sha256':digest(directory/'manifest.json')}
    (ROOT/'step-9/evidence.json').write_text(json.dumps(pointer,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(pointer,indent=2))

if __name__=='__main__': main()
