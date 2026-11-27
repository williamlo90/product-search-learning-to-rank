"""Small local release lifecycle using the exact accepted Step 10 image."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
from urllib.error import URLError, HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[1];STEP=ROOT/'step-11';WORK=ROOT/'data/step-11'
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,value):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':')).encode()
def run(args):
    result=subprocess.run(args,capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stderr or result.stdout)
    return result.stdout.strip()
def inspect(kind,name):return json.loads(run(['docker',kind,'inspect',name]))[0]
def plan():
    value=read(STEP/'deployment-plan.json')
    if sha(STEP/'deployment-plan.json')!=(STEP/'deployment-plan.sha256').read_text().strip():raise ValueError('Frozen plan changed; do not execute')
    parent=value['parent_step10'];directory=ROOT/parent['directory']
    if sha(directory/'manifest.json')!=parent['manifest_sha256']:raise ValueError('Accepted evidence changed')
    manifest=read(directory/'manifest.json')
    for name,expected in manifest['source_sha256'].items():
        if sha(ROOT/name)!=expected:raise ValueError('Accepted source changed: '+name)
    for name,expected in manifest['files'].items():
        if sha(directory/name)!=expected:raise ValueError('Accepted evidence changed: '+name)
    if sha(ROOT/'step-10/contracts.py')!=value['step10_contract_sha256']:raise ValueError('Contract changed')
    return value
def event(action,role,details):
    p=WORK/'lifecycle.json';events=read(p) if p.exists() else []
    events.append({'utc':datetime.now(timezone.utc).isoformat(),'action':action,'role':role,**details});write(p,events)
def owned(role,p):
    spec=p['roles'][role];info=inspect('container',spec['container'])
    if info['Image']!=p['image_id'] or info['Config']['Labels'].get('project1.context_id')!=p['context_id']:raise ValueError('Container image/context differs')
    if info['HostConfig']['PortBindings']!={'8080/tcp':[{'HostIp':'127.0.0.1','HostPort':str(spec['port'])}]}:raise ValueError('Container endpoint differs')
    if role=='stage' and info['Id']!=spec['container_id']:raise ValueError('Stage ownership differs')
    if role=='release' and info['Config']['Labels'].get('project1.step11.plan')!=sha(STEP/'deployment-plan.json'):raise ValueError('Release ownership differs')
    return info
def get(base,path):
    try:
        with urlopen(base+path,timeout=30) as response:return response.status,json.load(response)
    except HTTPError as error:return error.code,json.load(error)
def ready(role,p):
    deadline=time.monotonic()+120;base=p['roles'][role]['url']
    while True:
        try:
            status,value=get(base,'/api/health')
            if status==200 and value['ready']:return value
        except (URLError,ConnectionError,TimeoutError):pass
        if not owned(role,p)['State']['Running']:raise RuntimeError(role+' exited during startup')
        if time.monotonic()>deadline:raise TimeoutError(role+' readiness timeout')
        time.sleep(.5)
def semantic(response):
    return {k:response[k] for k in ['query','mode','candidate_count','identities','runtime','judgment_reference','judgment_scope','results']}

def start(role,p):
    image=inspect('image',p['image_id'])
    if image['Id']!=p['image_id'] or image['Config']['Labels']['project1.context_id']!=p['context_id']:raise ValueError('Provision the exact accepted local image')
    spec=p['roles'][role]
    exists=subprocess.run(['docker','container','inspect',spec['container']],capture_output=True,text=True).returncode==0
    if not exists:
        if role=='stage':raise ValueError('Accepted stage container missing; restore it using the Step 10 runbook')
        network_exists=subprocess.run(['docker','network','inspect',spec['network']],capture_output=True,text=True).returncode==0
        if not network_exists:run(['docker','network','create','--label','project1.step11.plan='+sha(STEP/'deployment-plan.json'),spec['network']])
        network=inspect('network',spec['network'])
        if network['Internal'] or network.get('Labels',{}).get('project1.step11.plan')!=sha(STEP/'deployment-plan.json'):raise ValueError('Release network ownership differs')
        run(['docker','create','--name',spec['container'],'--label','project1.step11.plan='+sha(STEP/'deployment-plan.json'),'--label','project1.step11.role=release','--network',spec['network'],'--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--memory=2g','--cpus=2','--pids-limit=128','--tmpfs',p['limits']['tmpfs'],'-p',f"127.0.0.1:{spec['port']}:8080",p['image_id']])
    info=owned(role,p)
    if not info['State']['Running']:run(['docker','start',spec['container']])
    health=ready(role,p);event('start',role,{'container_id':info['Id'],'model_load_count':health['model_load_count'],'url':spec['url']})
    print(role,'ready at',spec['url'],flush=True)

def verify(p):
    spec=importlib.util.spec_from_file_location('accepted_contract',ROOT/'step-10/contracts.py');contract=importlib.util.module_from_spec(spec);spec.loader.exec_module(contract)
    config=read(ROOT/'step-10/accepted.json');references=read(ROOT/'step-10/reference.json')['responses'];checks=[];responses={};health={};runtime={};containers={}
    def check(name,condition):
        if not condition:raise ValueError(name)
        checks.append(name)
    for role,endpoint in p['roles'].items():
        base=endpoint['url'];info=owned(role,p);health[role]=ready(role,p)
        host=info['HostConfig'];runtime[role]=get(base,'/api/staging-identity')[1]
        parent_runtime=read(ROOT/p['parent_step10']['directory']/'staging.json')['runtime']
        check(role+'_runtime_identity',health[role]['identities']==config['identities'] and health[role]['model_load_count']==1 and runtime[role]==parent_runtime and runtime[role]['payload_sha256']==p['payload_sha256'] and runtime[role]['catalog_rows']==1215854 and runtime[role]['query_only']==1)
        check(role+'_limits_and_readonly',host['ReadonlyRootfs'] and host['Memory']==p['limits']['memory_bytes'] and host['NanoCpus']==p['limits']['nano_cpus'] and host['PidsLimit']==p['limits']['pids_limit'] and info['Config']['User']=='65532:65532')
        containers[role]={'id':info['Id'],'image_id':info['Image'],'started_at':info['State']['StartedAt'],'memory_bytes':host['Memory'],'nano_cpus':host['NanoCpus'],'pids_limit':host['PidsLimit'],'read_only':host['ReadonlyRootfs'],'url':base,'network':endpoint['network'],'network_internal':inspect('network',endpoint['network'])['Internal']}
        responses[role]=[]
        for ref in references:
            for mode in ['compare','bm25','reranker']:
                status,response=get(base,'/api/search?'+urlencode({'q':ref['query'],'mode':mode}))
                check(role+'_HTTP200_'+mode+'_'+ref['query'],status==200)
                contract.verify_response(response,ref,mode,config['tolerance']);checks.append(role+'_accepted_contract_'+mode+'_'+ref['query']);responses[role].append(response)
        for params,code in [({'q':''},'EMPTY_QUERY'),({'q':'x'*257},'QUERY_TOO_LONG'),({'q':'a\nb'},'INVALID_QUERY'),({'q':' '.join(['x']*33)},'TOO_MANY_TERMS'),({'q':'shoes','mode':'bad'},'INVALID_REQUEST')]:
            status,error=get(base,'/api/search?'+urlencode(params));check(role+'_reject_'+code,status==422 and error['error']['code']==code)
        status,recovered=get(base,'/api/search?q=wireless+headphones');contract.verify_response(recovered,references[0],'compare',config['tolerance']);check(role+'_bad_input_recovery',status==200)
        check(role+'_model_reused',get(base,'/api/health')[1]['model_load_count']==1)
    for stage,release in zip(responses['stage'],responses['release']):check('exact_intercontainer_'+stage['mode']+'_'+stage['query'],semantic(stage)==semantic(release))
    result={'plan_sha256':sha(STEP/'deployment-plan.json'),'executed_source_sha256':{'step-11/deploy.py':sha(STEP/'deploy.py'),'step-10/contracts.py':sha(ROOT/'step-10/contracts.py')},'passed':len(checks),'checks':checks,'health':health,'runtime':runtime,'containers':containers,'responses':responses,'score_policy':'Accepted Step 10 numerical-neighbor policy against Windows references; exact semantic inter-container outputs required.','scope':p['scope']}
    write(WORK/'verification.json',result);print('Real HTTP checks passed:',len(checks),flush=True)

def restart_smoke(p):
    base=p['roles']['release']['url'];before=owned('release',p);expected=get(base,'/api/search?q=wireless+headphones')[1]
    run(['docker','stop',p['roles']['release']['container']]);stopped=owned('release',p)
    if stopped['State']['Running']:raise ValueError('Release failed to stop')
    event('restart-smoke-stop','release',{'container_id':stopped['Id'],'running':False})
    start('release',p);after=owned('release',p);actual=get(base,'/api/search?q=wireless+headphones')[1]
    assert before['Id']==after['Id'] and before['Image']==after['Image'] and before['State']['StartedAt']!=after['State']['StartedAt']
    assert semantic(expected)==semantic(actual) and get(base,'/api/health')[1]['model_load_count']==1
    result={'passed':True,'same_container_id':after['Id'],'same_image_id':after['Image'],'before_started_at':before['State']['StartedAt'],'after_started_at':after['State']['StartedAt'],'same_semantic_response':True,'model_load_count_after_restart':1,'persistence':'Bundled immutable model/index and response parity persist; no mutable data volume is used.'}
    write(WORK/'restart.json',result);event('restart-smoke-pass','release',result);print('Release stop/start persistence passed',flush=True)

def stop(p):
    final={}
    for role,endpoint in p['roles'].items():
        info=owned(role,p)
        if info['State']['Running']:run(['docker','stop',endpoint['container']])
        info=owned(role,p);reachable=True
        try:get(endpoint['url'],'/api/health')
        except (URLError,ConnectionError,TimeoutError):reachable=False
        if info['State']['Running'] or reachable:raise ValueError(role+' is still active')
        final[role]={'running':False,'endpoint_reachable':False,'container_id':info['Id'],'image_id':info['Image'],'retained':True,'url':endpoint['url']};event('final-stop',role,final[role])
    write(WORK/'stopped.json',final);print('Both owned containers stopped; image and containers retained',flush=True)

def seal(p):
    verification=read(WORK/'verification.json');browser=read(WORK/'browser/report.json')
    if not verification['passed'] or not browser['passed'] or not read(WORK/'restart.json')['passed'] or any(x['running'] for x in read(WORK/'stopped.json').values()):raise ValueError('Incomplete gates')
    for name,expected in {**verification['executed_source_sha256'],**browser['source_sha256']}.items():
        if sha(ROOT/name)!=expected:raise ValueError('Executed source changed: '+name)
    files={name:sha(WORK/name) for name in ['verification.json','restart.json','lifecycle.json','stopped.json']}
    for file in (WORK/'browser').glob('*'):
        if file.is_file():files['browser/'+file.name]=sha(file)
    sources={file.relative_to(ROOT).as_posix():sha(file) for file in STEP.glob('*') if file.is_file() and file.name!='evidence.json'}
    manifest={'files':files,'source_sha256':sources,'plan_sha256':sha(STEP/'deployment-plan.json'),'parent_step10':p['parent_step10'],'image_id':p['image_id'],'scope':p['scope']}
    identity=hashlib.sha256(canonical(manifest)).hexdigest();target=ROOT/'artifacts/esci-local-release'/identity
    import shutil
    for name in files:
        dest=target/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(WORK/name,dest)
    write(target/'manifest.json',dict(manifest,run_id=identity));pointer={'run_id':identity,'directory':target.relative_to(ROOT).as_posix(),'manifest_sha256':sha(target/'manifest.json')};write(STEP/'evidence.json',pointer);print(json.dumps(pointer,indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['start','verify','restart-smoke','stop','seal']);parser.add_argument('--role',choices=['stage','release','both'],default='both');args=parser.parse_args();p=plan()
    if args.command=='start':
        for role in (p['roles'] if args.role=='both' else [args.role]):start(role,p)
    elif args.command=='verify':verify(p)
    elif args.command=='restart-smoke':restart_smoke(p)
    elif args.command=='stop':stop(p)
    else:seal(p)

if __name__=='__main__':main()
