"""Bounded external probe and isolated accepted-package serving recovery."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from datetime import datetime,timezone
from urllib.request import urlopen
from urllib.error import HTTPError,URLError
from urllib.parse import urlencode
from metrics import summarize

ROOT=Path(__file__).resolve().parents[1];STEP=ROOT/'step-12';WORK=ROOT/'data/step-12'
spec=importlib.util.spec_from_file_location('accepted_deployment_helpers',ROOT/'step-11/deploy.py');prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
read,write,sha,run,inspect=prior.read,prior.write,prior.sha,prior.run,prior.inspect
def now():return datetime.now(timezone.utc).isoformat()
def plan():
    p=read(STEP/'monitoring-plan.json');c=read(STEP/'compatible-package.json')
    assert sha(STEP/'monitoring-plan.json')==(STEP/'monitoring-plan.sha256').read_text().strip()
    assert sha(STEP/'compatible-package.json')==p['compatible_package_sha256']
    parent=c['accepted_step11'];directory=ROOT/parent['directory'];assert sha(directory/'manifest.json')==parent['manifest_sha256']
    manifest=read(directory/'manifest.json')
    for name,h in manifest['source_sha256'].items():assert sha(ROOT/name)==h,name
    for name,h in manifest['files'].items():assert sha(directory/name)==h,name
    assert sha(ROOT/'step-10/contracts.py')==p['frozen_contract_sha256']
    return p,c
def event(action,role,**details):
    f=WORK/'lifecycle.json';rows=read(f) if f.exists() else [];rows.append({'utc':now(),'action':action,'role':role,**details});write(f,rows)
def owned(role,p,c):
    info=inspect('container',p['containers'][role]);host=info['HostConfig']
    assert info['Image']==c['image_id'] and info['Config']['Labels']['project1.context_id']==c['context_id']
    assert info['Config']['Labels'].get('project1.step12.plan')==sha(STEP/'monitoring-plan.json')
    assert host['PortBindings']=={'8080/tcp':[{'HostIp':'127.0.0.1','HostPort':str(p['port'])}]}
    assert host['Memory']==p['limits']['memory_bytes'] and host['NanoCpus']==p['limits']['nano_cpus'] and host['PidsLimit']==p['limits']['pids_limit'] and host['ReadonlyRootfs']
    assert info['Config']['User']=='65532:65532'
    return info
def create(role,p,c):
    image=inspect('image',c['image_id']);assert image['Id']==c['image_id'] and image['Config']['Labels']['project1.context_id']==c['context_id']
    network=subprocess.run(['docker','network','inspect',p['network']],capture_output=True,text=True)
    if network.returncode:run(['docker','network','create','--label','project1.step12.plan='+sha(STEP/'monitoring-plan.json'),p['network']])
    info=inspect('network',p['network']);assert info['Labels'].get('project1.step12.plan')==sha(STEP/'monitoring-plan.json') and not info['Internal']
    exists=subprocess.run(['docker','container','inspect',p['containers'][role]],capture_output=True,text=True).returncode==0
    if not exists:
        args=['docker','create','--name',p['containers'][role],'--label','project1.step12.plan='+sha(STEP/'monitoring-plan.json'),'--network',p['network'],'--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--memory=2g','--cpus=2','--pids-limit=128','--tmpfs','/tmp:rw,noexec,nosuid,size=134217728','-p',f"127.0.0.1:{p['port']}:8080"]
        if role=='fault':args+=['--entrypoint','/bin/false']
        run(args+[c['image_id']])
    return owned(role,p,c)
def request(p,path,phase):
    started=time.perf_counter();status=None;body=None;error=None
    try:
        with urlopen(p['url']+path,timeout=p['window']['request_timeout_seconds']) as response:status=response.status;body=json.load(response)
    except HTTPError as exc:status=exc.code;body=json.load(exc)
    except (URLError,ConnectionError,TimeoutError) as exc:error=type(exc).__name__
    return {'utc':now(),'phase':phase,'path':path,'status':status,'client_ms':(time.perf_counter()-started)*1000,'response':body,'transport_error':error}
def start(role,p,c):
    info=create(role,p,c)
    if not info['State']['Running']:run(['docker','start',p['containers'][role]])
    deadline=time.monotonic()+120
    while True:
        result=request(p,'/api/health','readiness')
        if result['status']==200:
            assert result['response']['identities']==c['identities'] and result['response']['model_load_count']==1
            event('ready',role,container_id=info['Id']);return result['response']
        assert owned(role,p,c)['State']['Running'],'Application exited'
        if time.monotonic()>deadline:raise TimeoutError('Readiness timeout')
        time.sleep(.5)
def stop_role(role,p,c):
    exists=subprocess.run(['docker','container','inspect',p['containers'][role]],capture_output=True,text=True).returncode==0
    if not exists:return {'exists':False,'running':False}
    info=owned(role,p,c)
    if info['State']['Running']:run(['docker','stop',p['containers'][role]])
    info=owned(role,p,c);assert not info['State']['Running'];event('stop',role,container_id=info['Id'])
    return {'exists':True,'running':False,'container_id':info['Id'],'image_id':info['Image'],'retained':True}
def stop(p,c):
    states={role:stop_role(role,p,c) for role in p['containers']};closed=request(p,'/api/health','cleanup')
    assert closed['status'] is None,'Step 12 endpoint still reachable'
    write(WORK/'stopped.json',{'containers':states,'endpoint_reachable':False,'utc':now()});print('All Step 12 containers stopped; prior services untouched',flush=True)
def validate_runtime(p,c):
    runtime=request(p,'/api/staging-identity','identity')['response']
    assert runtime['payload_sha256']==c['payload_sha256'] and runtime['query_only']==1 and runtime['catalog_rows']==1215854
    for k,v in c['runtime'].items():assert runtime[k]==v,k
    return runtime
def probe(p,c):
    source={str(f.relative_to(ROOT)).replace('\\','/'):sha(f) for f in [STEP/'monitor.py',STEP/'metrics.py']}
    health=start('probe',p,c);runtime=validate_runtime(p,c)
    spec=importlib.util.spec_from_file_location('frozen_response_gate',ROOT/'step-10/contracts.py');gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)
    refs={r['query']:r for r in read(ROOT/'step-10/reference.json')['responses']};tolerance=read(ROOT/'step-10/accepted.json')['tolerance'];warm=[];rows=[]
    for mode in p['window']['modes']:
        warm.append(request(p,'/api/search?'+urlencode({'q':p['window']['queries'][0],'mode':mode}),'warmup'))
    assert len(warm)==p['window']['warmup_requests'] and all(r['status']==200 for r in warm)
    started=now();clock=time.perf_counter();deadline=clock+p['window']['maximum_window_seconds']
    for cycle in range(p['window']['cycles']):
        for query in p['window']['queries']:
            for mode in p['window']['modes']:
                if time.perf_counter()>deadline:raise TimeoutError('Declared probe window exceeded')
                result=request(p,'/api/search?'+urlencode({'q':query,'mode':mode}),'operational')
                if result['status']==200:
                    gate.verify_response(result['response'],refs[query],mode,tolerance)
                    if mode=='bm25' or result['response']['candidate_count']==0:assert result['response']['runtime']['request_model_batch']==0
                rows.append(result);time.sleep(p['window']['idle_between_requests_seconds'])
    duration=time.perf_counter()-clock;ended=now();assert len(rows)==p['window']['attempts'] and duration<=p['window']['maximum_window_seconds']
    summary=summarize(rows,p)
    assert all(d['state']=='clear' for d in summary['alert_decisions'].values()),summary['alert_decisions']
    assert request(p,'/api/health','identity')['response']['model_load_count']==1
    controls=[]
    for params in [{'q':''},{'q':'x'*257},{'q':'shoes','mode':'bad'}]:
        r=request(p,'/api/search?'+urlencode(params),'control');assert r['status']==422;controls.append(r)
    for name,h in source.items():assert sha(ROOT/name)==h,'Executed source changed'
    write(WORK/'probe.json',{'plan_sha256':sha(STEP/'monitoring-plan.json'),'executed_source_sha256':source,'started_utc':started,'ended_utc':ended,'elapsed_seconds':duration,'health':health,'runtime':runtime,'warmup':warm,'records':rows,'http_controls':controls,'summary':summary,'scope':p['scope']})
    print(json.dumps({'attempts':len(rows),'elapsed_seconds':duration,'latency':summary['latency'],'rates':summary['rates']},indent=2),flush=True)
def recovery(p,c):
    probe=read(WORK/'probe.json');baseline=next(r['response'] for r in probe['records'] if r['response'] and r['response']['mode']=='reranker' and r['response']['query']==p['window']['queries'][0])
    stop_role('probe',p,c);assert request(p,'/api/health','control')['status'] is None
    create('fault',p,c);run(['docker','start',p['containers']['fault']])
    deadline=time.monotonic()+20
    while owned('fault',p,c)['State']['Running']:
        if time.monotonic()>deadline:raise TimeoutError('Injected failed configuration did not exit')
        time.sleep(.1)
    failed=owned('fault',p,c);assert failed['State']['ExitCode']==1 and request(p,'/api/health','control')['status'] is None
    event('injected-config-fault','fault',exit_code=1,scope='control only; excluded from operational traffic')
    health=start('recovery',p,c);runtime=validate_runtime(p,c);restored=[]
    from importlib.util import spec_from_file_location,module_from_spec
    spec=spec_from_file_location('recovery_gate',ROOT/'step-10/contracts.py');gate=module_from_spec(spec);spec.loader.exec_module(gate)
    refs=read(ROOT/'step-10/reference.json')['responses'];tol=read(ROOT/'step-10/accepted.json')['tolerance']
    for mode in ['compare','bm25','reranker']:
        result=request(p,'/api/search?'+urlencode({'q':p['window']['queries'][0],'mode':mode}),'recovery-control');assert result['status']==200
        gate.verify_response(result['response'],refs[0],mode,tol);restored.append(result)
    assert prior.semantic(baseline)==prior.semantic(restored[-1]['response'])
    write(WORK/'recovery.json',{'passed':True,'kind':'Serving configuration recovery to the single accepted immutable package; not rollback to a distinct learned model/index revision.','failed_container':failed['Id'],'injected_exit_code':1,'recovery_container':owned('recovery',p,c)['Id'],'health':health,'runtime':runtime,'responses':restored,'exact_pre_fault_semantic_response':True,'compatible_package_sha256':p['compatible_package_sha256']})
    print('Serving configuration recovery passed; single accepted model/index package retained',flush=True)
def seal(p,c):
    probe=read(WORK/'probe.json');control=read(WORK/'controls.json');restored=read(WORK/'recovery.json');stopped=read(WORK/'stopped.json')
    assert not control['failures'] and restored['passed'] and not stopped['endpoint_reachable'] and all(not v['running'] for v in stopped['containers'].values())
    for name,h in {**probe['executed_source_sha256'],**control['source_sha256']}.items():assert sha(ROOT/name)==h,name
    files={n:sha(WORK/n) for n in ['probe.json','controls.json','recovery.json','lifecycle.json','stopped.json']}
    sources={f.relative_to(ROOT).as_posix():sha(f) for f in STEP.glob('*') if f.is_file() and f.name!='evidence.json'}
    manifest={'files':files,'source_sha256':sources,'plan_sha256':sha(STEP/'monitoring-plan.json'),'compatible_package_sha256':sha(STEP/'compatible-package.json'),'accepted_step11':c['accepted_step11'],'scope':p['scope']}
    identity=hashlib.sha256(prior.canonical(manifest)).hexdigest();target=ROOT/'artifacts/esci-local-monitoring'/identity;target.mkdir(parents=True,exist_ok=True)
    for name in files:shutil.copyfile(WORK/name,target/name)
    write(target/'manifest.json',dict(manifest,run_id=identity));pointer={'run_id':identity,'directory':target.relative_to(ROOT).as_posix(),'manifest_sha256':sha(target/'manifest.json')};write(STEP/'evidence.json',pointer);print(json.dumps(pointer,indent=2))
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['probe','recover','stop','seal']);args=parser.parse_args();p,c=plan();WORK.mkdir(parents=True,exist_ok=True)
    if args.command=='probe':probe(p,c)
    elif args.command=='recover':recovery(p,c)
    elif args.command=='stop':stop(p,c)
    else:seal(p,c)
if __name__=='__main__':main()
