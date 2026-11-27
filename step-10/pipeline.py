"""Explicit Step 10 acquisition, verified packaging, real staging and saved review."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
import zipfile

ROOT=Path(__file__).resolve().parents[1]
STEP=ROOT/'step-10'
WORK=ROOT/'data/step-10'

def read(path): return json.loads(path.read_bytes())
def sha(path):
    with path.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':')).encode()
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
def checked_path(root,name):
    path=(root/name).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError('Path escapes root')
    return path
def verify_files(root,entries):
    for name,expected in entries.items():
        path=checked_path(root,name)
        if not path.is_file() or sha(path)!=expected:raise ValueError('SHA-256 mismatch: '+name)
def command(args,log=None):
    if log:
        with log.open('w',encoding='utf-8') as handle:
            result=subprocess.run(args,stdout=handle,stderr=subprocess.STDOUT,text=True)
        if result.returncode:raise RuntimeError('Command failed; inspect '+str(log))
        return ''
    result=subprocess.run(args,capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stderr[-4000:] or result.stdout[-4000:])
    return result.stdout.strip()

def fetch(runtime):
    lock=read(STEP/'runtime-assets.json')
    for entry in lock['files']:
        path=checked_path(runtime,entry['file']);path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            print('Fetching',entry['file'],flush=True)
            with urlopen(entry['url'],timeout=120) as source,path.open('wb') as target:shutil.copyfileobj(source,target)
        if sha(path)!=entry['sha256']:raise ValueError('Runtime asset differs: '+entry['file'])
    print('Verified',len(lock['files']),'runtime inputs. Base image must be provisioned separately:',lock['base_image'])

def prepare(assets,runtime):
    accepted=read(STEP/'accepted.json');lock=read(STEP/'runtime-assets.json')
    verify_files(ROOT,accepted['source_sha256'])
    verify_files(assets,accepted['artifact_sha256'])
    if sha(STEP/'reference.json')!=accepted['reference_sha256']:raise ValueError('Frozen HTTP reference changed')
    runtime_hashes={e['file']:e['sha256'] for e in lock['files']}
    verify_files(runtime,runtime_hashes)
    app_hashes={**accepted['source_sha256'],**{'artifacts/'+p:h for p,h in accepted['artifact_sha256'].items()}}
    payload={'app_sha256':app_hashes,'accepted_sha256':sha(STEP/'accepted.json'),'reference_sha256':accepted['reference_sha256']}
    recipe={n:sha(STEP/n) for n in ['Dockerfile','entrypoint.py','requirements.lock','builder.lock','runtime-assets.json']}
    plan={'payload':payload,'recipe_sha256':recipe,'runtime_sha256':runtime_hashes,'base_image':lock['base_image']}
    identity=hashlib.sha256(canonical(plan)).hexdigest();context=WORK/'contexts'/identity
    context.mkdir(parents=True,exist_ok=True)
    for name in recipe:
        shutil.copyfile(STEP/name,context/name)
    for name in accepted['source_sha256']:
        target=context/'app'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    for name in accepted['artifact_sha256']:
        target=context/'app/artifacts'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(assets/name,target)
    for entry in lock['files']:
        if entry['role']!='sqlite-source':
            target=context/entry['file'];target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(runtime/entry['file'],target)
    with zipfile.ZipFile(runtime/'sqlite-amalgamation-3500400.zip') as archive:
        source=archive.read('sqlite-amalgamation-3500400/sqlite3.c')
    if hashlib.sha3_256(source).hexdigest()!=lock['sqlite_c_sha3_256']:raise ValueError('SQLite source mismatch')
    (context/'sqlite3.c').write_bytes(source)
    write(context/'payload.json',payload);write(context/'plan.json',plan)
    (context/'.dockerignore').write_text('*\n!Dockerfile\n!app/\n!app/**\n!wheels/\n!wheels/**\n!entrypoint.py\n!payload.json\n!requirements.lock\n!builder.lock\n!sqlite3.c\n',encoding='utf-8')
    verify_files(context/'app',app_hashes)
    receipt={'context_id':identity,'context':context.relative_to(ROOT).as_posix(),'payload_sha256':sha(context/'payload.json'),'artifact_files':len(accepted['artifact_sha256']),'artifact_bytes':sum((assets/p).stat().st_size for p in accepted['artifact_sha256']),'recipe_sha256':recipe,'runtime_assets_verified':len(lock['files'])}
    write(WORK/'prepared.json',receipt)
    print(json.dumps(receipt,indent=2),flush=True)
    return receipt

def request(base,path):
    try:
        with urlopen(base+path,timeout=90) as response:return response.status,json.load(response)
    except HTTPError as error:return error.code,json.load(error)

def stage(port):
    from contracts import verify_response
    gate_hashes={n:sha(STEP/n) for n in ['pipeline.py','contracts.py','accepted.json','reference.json']}
    prep=read(WORK/'prepared.json');context=ROOT/prep['context'];identity=prep['context_id']
    plan=read(context/'plan.json')
    if hashlib.sha256(canonical(plan)).hexdigest()!=identity:raise ValueError('Context plan mismatch')
    verify_files(context/'app',plan['payload']['app_sha256'])
    verify_files(context,plan['recipe_sha256'])
    verify_files(context,{n:h for n,h in plan['runtime_sha256'].items() if n.startswith('wheels/')})
    if hashlib.sha3_256((context/'sqlite3.c').read_bytes()).hexdigest()!=read(STEP/'runtime-assets.json')['sqlite_c_sha3_256']:
        raise ValueError('Staged SQLite source differs')
    if sha(context/'payload.json')!=prep['payload_sha256']:raise ValueError('Payload changed')
    tag='project1-step10:'+identity[:20];name='project1-step10-'+identity[:12];network=name+'-net'
    base_info=read_json_command(['docker','image','inspect',plan['base_image']])[0]
    if base_info['Os']!='linux' or base_info['Architecture']!='amd64':raise ValueError('Provision the pinned linux/amd64 base image')
    print('Building',tag,'with network disabled',flush=True)
    command(['docker','build','--pull=false','--network=none','--build-arg','CONTEXT_ID='+identity,'-t',tag,str(context)],WORK/'build.log')
    image=read_json_command(['docker','image','inspect',tag])[0]
    existing_network=subprocess.run(['docker','network','inspect',network],capture_output=True,text=True)
    if existing_network.returncode:
        command(['docker','network','create','--label','project1.context_id='+identity,network])
    else:
        settings=json.loads(existing_network.stdout)[0]
        if settings['Internal'] or settings.get('Labels',{}).get('project1.context_id')!=identity:
            raise ValueError('Existing network is not the matching owned staging bridge; follow runbook cleanup')
    existing=subprocess.run(['docker','inspect',name],capture_output=True,text=True)
    if not existing.returncode:
        previous=json.loads(existing.stdout)[0]
        if previous['Image']!=image['Id'] or not previous['State']['Running'] or previous['HostConfig']['PortBindings']!={'8080/tcp':[{'HostIp':'127.0.0.1','HostPort':str(port)}]}:
            raise ValueError('Existing staging container differs or is stopped; follow runbook cleanup')
        container_id=previous['Id']
    else:
        container_id=command(['docker','run','-d','--name',name,'--network',network,'--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--pids-limit=128','--memory=2g','--cpus=2','--tmpfs','/tmp:rw,noexec,nosuid,size=134217728','-p',f'127.0.0.1:{port}:8080',image['Id']])
    base=f'http://127.0.0.1:{port}';deadline=time.monotonic()+180
    try:
        while True:
            try:
                status,health=request(base,'/api/health')
                if status==200:break
            except (URLError,TimeoutError,ConnectionError):pass
            if not read_json_command(['docker','inspect',container_id])[0]['State']['Running']:
                raise RuntimeError('Staging process exited; inspect container.log')
            if time.monotonic()>deadline:raise TimeoutError('Staging readiness timeout')
            time.sleep(.5)
        accepted=read(STEP/'accepted.json');reference=read(STEP/'reference.json');checks=[];responses=[];max_drift=0.;rank_differences=[]
        def check(name,condition):
            if not condition:raise ValueError(name)
            checks.append(name)
        check('health_pinned_full_catalog',health['ready'] and health['catalog_products']==1215854 and health['identities']==accepted['identities'] and health['model_load_count']==1)
        for ref in reference['responses']:
            for mode in ['compare','bm25','reranker']:
                status,result=request(base,'/api/search?'+urlencode({'q':ref['query'],'mode':mode}))
                check('HTTP200_'+mode+'_'+ref['query'],status==200)
                verify_response(result,ref,mode,accepted['tolerance'])
                checks.append('frozen_reference_parity_'+mode+'_'+ref['query'])
                if mode!='bm25':
                    frozen={r['product_id']:r for r in ref['results']['reranker']}
                    max_drift=max([max_drift]+[abs(r['reranker_score']-frozen[r['product_id']]['reranker_score']) for r in result['results']['reranker']])
                    if mode=='compare':
                        rank_differences.extend({'query':ref['query'],'product_id':r['product_id'],'reference_rank':frozen[r['product_id']]['reranker_rank'],'container_rank':r['reranker_rank'],'reference_score':frozen[r['product_id']]['reranker_score'],'container_score':r['reranker_score']} for r in result['results']['reranker'] if r['reranker_rank']!=frozen[r['product_id']]['reranker_rank'])
                responses.append(result)
        negatives=[({'q':''},'EMPTY_QUERY'),({'q':'x'*257},'QUERY_TOO_LONG'),({'q':'line\nfeed'},'INVALID_QUERY'),({'q':' '.join(['term']*33)},'TOO_MANY_TERMS'),({'q':'shoes','mode':'bad'},'INVALID_REQUEST')]
        rejected=[]
        for params,code in negatives:
            status,result=request(base,'/api/search?'+urlencode(params));check('reject_'+code,status==422 and result['error']['code']==code);rejected.append({'status':status,'error':result['error']})
        status,result=request(base,'/api/search?q=shoe&q=hat');check('reject_duplicate',status==422 and result['error']['code']=='DUPLICATE_PARAMETER')
        status,recovered=request(base,'/api/search?q=wireless+headphones&mode=compare');verify_response(recovered,reference['responses'][0],'compare',accepted['tolerance']);check('invalid_request_recovery',status==200)
        check('resident_model_reused',request(base,'/api/health')[1]['model_load_count']==1)
        status,contract=request(base,'/openapi.json');check('openapi_modes',status==200 and set(contract['components']['schemas']['Mode']['enum'])=={'compare','bm25','reranker'})
        with urlopen(base,timeout=30) as response:html=response.read()
        check('actual_UI_served',b'Ranking comparison' in html and b'/static/app.js' in html)
        for path in ['app.js','style.css','geist.woff2']:
            with urlopen(base+'/static/'+path,timeout=30) as response:body=response.read()
            check('frozen_UI_'+path,hashlib.sha256(body).hexdigest()==accepted['source_sha256']['step-9/web/'+path])
        runtime=request(base,'/api/staging-identity')[1]
        check('actual_runtime_compatibility',runtime['sqlite']=='3.50.4' and runtime['unicode']=='15.1.0' and runtime['python']=='3.13.6' and runtime['fts5_probe'] and runtime['payload_sha256']==prep['payload_sha256'])
        check('actual_readonly_full_catalog',runtime['query_only']==1 and runtime['catalog_rows']==1215854 and '4d8adfb30e03f9cf27f800a2c1ba3c48fb4ca1b08b0f5ed59a4d5ecbf45e20a3' in runtime['sqlite_source_id'])
        normalized=lambda name:name.lower().replace('_','-')
        installed={normalized(k):v for k,v in runtime['packages'].items()}
        check('locked_runtime_packages',all(installed.get(normalized(e['name']))==e['version'] for e in read(STEP/'runtime-assets.json')['files'] if e['role']=='runtime'))
        container=read_json_command(['docker','inspect',container_id])[0]
        check('image_and_context_identity',container['Image']==image['Id'] and image['Config']['Labels']['project1.context_id']==identity)
        check('pinned_base_layers',image['RootFS']['Layers'][:len(base_info['RootFS']['Layers'])]==base_info['RootFS']['Layers'])
        check('loopback_readonly_staging',container['HostConfig']['ReadonlyRootfs'] and container['Config']['User']=='65532:65532' and container['HostConfig']['PortBindings']['8080/tcp'][0]['HostIp']=='127.0.0.1' and not read_json_command(['docker','network','inspect',network])[0]['Internal'])
        result={'context_id':identity,'image_id':image['Id'],'container_id':container_id,'container_name':name,'url':base,'base_image':plan['base_image'],'health':health,'runtime':runtime,'passed':len(checks),'checks':checks,'max_reranker_abs_drift':max_drift,'prospective_tolerance':accepted['tolerance'],'responses':responses,'negative_responses':rejected,'scope':'Actual local Linux amd64 container HTTP staging; ordinary dedicated bridge with outbound networking available, app model downloads disabled; no external deployment, registry push, remote CI execution or load-test p95.','container_state':{'read_only':True,'nonroot_user':container['Config']['User'],'network':network,'network_internal':False,'published_port':container['HostConfig']['PortBindings']}}
        result['base_image_id']=base_info['Id']
        result['gate_source_sha256']=gate_hashes
        verify_files(STEP,gate_hashes)
        result['numerical_neighbor_rank_differences']=rank_differences
        inversion_count=0
        for actual,ref in zip([r for r in responses if r['mode']=='compare'],reference['responses']):
            ranks={r['product_id']:r['reranker_rank'] for r in ref['results']['reranker']}
            order=[ranks[r['product_id']] for r in actual['results']['reranker']]
            inversion_count+=sum(a>b for i,a in enumerate(order) for b in order[i+1:])
        result['numerical_neighbor_inversion_count']=inversion_count
        result['ranking_policy']='Exact BM25 order/candidate IDs; per-product reranker scores within unchanged prospective tolerance; reranker order must follow actual scores with BM25-rank tie-break. Cross-platform inversions must fit the paired score-error budget and are recorded.'
        write(WORK/'staging.json',result);print(json.dumps({k:result[k] for k in ['context_id','image_id','url','passed','max_reranker_abs_drift']},indent=2),flush=True)
    finally:
        logs=subprocess.run(['docker','logs',container_id],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True)
        (WORK/'container.log').write_text(logs.stdout,encoding='utf-8')

def read_json_command(args):return json.loads(command(args))

def seal():
    stage_result=read(WORK/'staging.json');controlled=read(WORK/'controlled.json')
    if not stage_result['passed'] or controlled['failures']:raise ValueError('Unfinished gates')
    verify_files(STEP,stage_result['gate_source_sha256'])
    verify_files(STEP,controlled['source_sha256'])
    sources=[p for p in sorted(STEP.glob('*')) if p.is_file() and p.name!='evidence.json']
    sources += [ROOT/'.github/workflows/project1-step10.yml']
    files={name:sha(WORK/name) for name in ['prepared.json','controlled.json','staging.json','build.log','container.log']}
    manifest={'files':files,'source_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in sources},'step9':read(STEP/'accepted.json')['step9'],'context_id':stage_result['context_id'],'image_id':stage_result['image_id'],'scope':stage_result['scope']}
    identity=hashlib.sha256(canonical(manifest)).hexdigest();target=ROOT/'artifacts/esci-container-staging'/identity;target.mkdir(parents=True,exist_ok=True)
    for name in files:shutil.copyfile(WORK/name,target/name)
    write(target/'manifest.json',dict(manifest,run_id=identity))
    pointer={'run_id':identity,'directory':target.relative_to(ROOT).as_posix(),'manifest_sha256':sha(target/'manifest.json')};write(STEP/'evidence.json',pointer);print(json.dumps(pointer,indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['fetch-runtime','prepare','stage','seal'])
    parser.add_argument('--asset-root',type=Path,default=ROOT/'artifacts');parser.add_argument('--runtime-root',type=Path,default=WORK/'runtime');parser.add_argument('--port',type=int,default=18761)
    args=parser.parse_args();WORK.mkdir(parents=True,exist_ok=True)
    if args.command=='fetch-runtime':fetch(args.runtime_root.resolve())
    elif args.command=='prepare':prepare(args.asset_root.resolve(),args.runtime_root.resolve())
    elif args.command=='stage':stage(args.port)
    else:seal()

if __name__=='__main__':main()
