"""Prospective A/B/C/D preparation and first-gated FULL freeze; no live training control."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import resource
import time
from abcd_comparison_core_v1 import require,ARMS,WEIGHTS,SEEDS,CELL_COUNT

BASE=Path('/Users/artemvorozhtsov/projects/rf-knots')
OUT=Path('artifacts/paired-learning-A-B-C-D-v1')
PROTOCOL=OUT/'PROTOCOL.json'
AB=Path('artifacts/paired-learning-48h100k-v3')
BC=Path('artifacts/paired-learning-B-C-48h200k-v1')
REF=Path('artifacts/continuous-r2-current-training.json')
ORIGIN=Path('artifacts/paired-learning-C-D-48h200k-v1/origin.json')
ORIGIN_SHA='0103330c1b42c2350741c05b29e2f114b982286f1817493fe44e007fc35591b3'
FRAMEWORK='/opt/homebrew/Cellar/python@3.12/3.12.13/Frameworks/Python.framework/Versions/3.12/Resources/Python.app/Contents/MacOS/Python'
ACTORS={'A':(AB/'baseline.json','a2bf6f7b975a134352176e9d8c36059f9e9584bfd4bf47a0614747bf90541d1c',1628687),
 'B':(AB/'candidate.json','8f8a9bca4f200f075046fc0f011b7c4e2fde80ca0d45069ffc7444c21b782645',2169947),
 'C':(BC/'candidate-C.json','b821851d7111b6af26083131f7c093413eb4da1ba28716da872dd1517b7be7ac',2753566)}
BOOTSTRAP=r"""
import os,sys,time,signal,resource
root,deadline,expected=sys.argv[1],float(sys.argv[2]),sys.argv[3]
assert os.getcwd()==root and 0<deadline-time.monotonic()<=43200
assert signal.getsignal(signal.SIGALRM)==signal.SIG_DFL and signal.getitimer(signal.ITIMER_REAL)==(0.,0.)
signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGALRM})
signal.setitimer(signal.ITIMER_REAL,deadline-time.monotonic())
assert all(x==resource.RLIM_INFINITY or x>=19796 for x in resource.getrlimit(resource.RLIMIT_CPU))
resource.setrlimit(resource.RLIMIT_CPU,(19796,19796))
os.nice(10)
attempt=root+'/artifacts/paired-learning-A-B-C-D-v1/evaluation'
os.mkdir(attempt,0o700)
fd=os.open(attempt+'/BOOTSTRAP_STARTED',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
os.write(fd,('pid=%d deadline=%.9f cpu=19796\n'%(os.getpid(),deadline)).encode());os.fsync(fd);os.close(fd)
fd=os.open(attempt,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW);os.fsync(fd);os.close(fd)
import hashlib,json
protocol=root+'/artifacts/paired-learning-A-B-C-D-v1/PROTOCOL.json'
raw=open(protocol,'rb').read();assert hashlib.sha256(raw).hexdigest()==expected
p=json.loads(raw)
candidate_expected=sys.argv[4]
assert hashlib.sha256(open(root+'/artifacts/paired-learning-A-B-C-D-v1/candidate-D.json','rb').read()).hexdigest()==candidate_expected
for name,digest in p['inputs'].items():
 if name.endswith('.py'):
  path=name if name.startswith('/') else root+'/'+name
  assert hashlib.sha256(open(path,'rb').read()).hexdigest()==digest
os.environ['RF_ABCD_EVAL_DEADLINE']=str(deadline)
def refuse_children(event,args):
 if event in ('subprocess.Popen','os.fork','os.forkpty','os.posix_spawn','os.spawn','os.exec','os.system'):
  raise RuntimeError('evaluation descendants forbidden')
sys.addaudithook(refuse_children)
sys.path[:0]=[root+'/.venv/lib/python3.12/site-packages',root+'/scripts/compact_runtime_v31a',root+'/src',root+'/scripts',root+'/../pgx-mcts-bench/src']
import site
site.main()
assert os.environ.get('RF_KNOTS_COMPACT_V31')=='1'
import runpy
sys.argv=[root+'/scripts/evaluate_abcd_v1.py','--protocol-sha256',expected,'--candidate-sha256',candidate_expected]
runpy.run_path(sys.argv[0],run_name='__main__')
"""

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    def pairs(xs):
        d={}
        for k,v in xs:
            require(k not in d,'duplicate JSON key');d[k]=v
        return d
    def bad(x):raise ValueError('nonfinite JSON:'+x)
    return json.loads(Path(path).read_text(),object_pairs_hook=pairs,parse_constant=bad)
def publish(path,body):
    from v33_cutover_artifacts_v1 import MetadataDirectory
    path=Path(path)
    with MetadataDirectory(path.parent.resolve()) as d:return d.publish_once(path.name,body)
def pin_check(pins):
    for n,d in pins.items():require(sha(n)==d,'input SHA differs:'+n)
def code_path(name):
    p=Path(name).resolve();require(p.is_relative_to(BASE/'scripts') or p.is_relative_to(BASE/'src') or p.is_relative_to(BASE/'tests') or p.is_relative_to(BASE.parent/'pgx-mcts-bench/src'),'code input outside approved repositories')
    return p

def validate_protocol(p):
    require(p['schema']=='rf-knots-fresh-A-B-C-D-v1' and p['arms']==list(ARMS),'wrong comparison protocol')
    require(p['weights']==list(WEIGHTS) and p['seeds']==list(SEEDS) and p['cells']==512,'fixed evaluation schedule differs')
    require(p['cell_cpu_seconds']==30 and p['simulations']==4096 and p['gate_active_seconds']==172800 and p['gate_MAIN_episodes']==200000,'original gates or per-cell budget changed')
    require(p['total_CPU_seconds']==21600 and p['total_wall_seconds']==43200 and p['worker_CPU_seconds']==19796 and p['launcher_CPU_seconds']==1796,'resource contract differs')
    require(p['primary']=='D-C at L1000' and p['panel']==str(AB/'panel.json') and p['D_origin_sha256']==ORIGIN_SHA,'scientific comparison boundary differs')
    require(p['no_training_stop'] and p['no_adoption'] and p['no_automatic_retry'],'control policy differs')
    required={'scripts/abcd_comparison_core_v1.py','scripts/compare_abcd_v1.py','scripts/evaluate_abcd_v1.py','tests/test_abcd_comparison_v1.py',str(AB/'panel.json'),str(ORIGIN)}
    require(required<=p['inputs'].keys(),'complete external evaluator/test/panel/origin pins required')
    require(set(p['actors'])=={'A','B','C'},'prospective frozenABC actors required')
    for arm,(_,digest,step) in ACTORS.items():
        require(p['actors'][arm]['checkpoint_sha256']==digest and p['actors'][arm]['step']==step,'historical actor boundary differs')
    require(p['launchctl_CPU_seconds']==4 and p['CPU_granularity_reserve']==4 and p['launcher_CPU_seconds']+p['worker_CPU_seconds']+p['launchctl_CPU_seconds']+p['CPU_granularity_reserve']==p['total_CPU_seconds'],'aggregate CPU allocation differs')
    require(p['RSS_sampled_GiB']==8 and p['launch_free_GiB']==16 and p['runtime_free_GiB']==12,'memory/disk resource contract differs')
    for name in p['inputs']:

        if name.endswith('.py'):code_path(name)
    return p

def load_protocol(expected):
    require(expected and sha(PROTOCOL)==expected,'exact externally supplied prospective protocol SHA required')
    p=validate_protocol(read(PROTOCOL));pin_check(p['inputs']);return p

def actors_ABC():
    result={}
    for arm,(path,digest,step) in ACTORS.items():
        e=read(path);require(e['step']==step and e['checkpoint_sha256']==digest and sha(e['checkpoint'])==digest,'immutable '+arm+' changed')
        result[arm]=dict(checkpoint=e['checkpoint'],checkpoint_sha256=digest,step=step,contract_sha256=e['contract_sha256'])
    return result

def inspect_inputs():
    import torch
    from connected_learning_supervisor_v30 import finite
    result={}
    for arm,e in actors_ABC().items():
        saved=torch.load(e['checkpoint'],map_location='cpu',weights_only=False)
        require(saved['step']==e['step'] and saved['contract_sha256']==e['contract_sha256'],'historical fullstate differs')
        require(len(saved['optimizer']['state'])==71 and all(k in saved for k in ('rng','torch_rng','mps_rng')),'historical complete71state/RNG required')
        finite(saved);result[arm]=dict(step=e['step'],AdamW_states=71,complete_RNG=True,balance_origin=saved['metrics'].get('balance_origin_step'))
    return result

def prepare():
    require(not OUT.exists(),'prospective namespace already exists; no reprepare')
    require(sha(ORIGIN)==ORIGIN_SHA,'actual origin changed')
    actors=actors_ABC();metadata=inspect_inputs();panel=read(AB/'panel.json');require(len(panel['rows'])==32,'original32rootpanel required')
    pins={}
    def add(n,d=None):
        key=str(n);digest=sha(n)
        if d is not None:require(digest==d,'historical pin differs:'+key)
        require(key not in pins or pins[key]==digest,'conflicting input aliases');pins[key]=digest
    for study in (AB/'study.json',BC/'study.json'):
        add(study)
        for n,d in read(study)['inputs'].items():add(n,d)
    for n in [AB/'panel.json',ORIGIN,AB/'evaluation/analysis.json',BC/'evaluation/analysis.json',
              Path('scripts/abcd_comparison_core_v1.py'),Path('scripts/compare_abcd_v1.py'),Path('scripts/evaluate_abcd_v1.py'),
              Path('tests/test_abcd_comparison_v1.py'),Path('research/550-prospective-four-arm-D-comparison.md')]:add(n)
    for path in [*Path('scripts').rglob('*.py'),*Path('src').rglob('*.py')]:
        if not path.is_symlink() and '__pycache__' not in path.parts:add(path)
    for _,(meta,_,_) in ACTORS.items():
        add(meta);add(read(meta)['checkpoint'])
    p=dict(schema='rf-knots-fresh-A-B-C-D-v1',arms=list(ARMS),weights=list(WEIGHTS),seeds=list(SEEDS),cells=512,
        panel=str(AB/'panel.json'),panel_sha256=sha(AB/'panel.json'),actors=actors,
        D_origin=str(ORIGIN),D_origin_sha256=ORIGIN_SHA,gate_active_seconds=172800,gate_MAIN_episodes=200000,
        cell_cpu_seconds=30,cell_CPU_overshoot_refusal_seconds=32,simulations=4096,
        total_CPU_seconds=21600,launcher_CPU_seconds=1796,worker_CPU_seconds=19796,
        total_wall_seconds=43200,launcher_wall_seconds=3600,launchctl_CPU_seconds=4,CPU_granularity_reserve=4,RSS_sampled_GiB=8,launch_free_GiB=16,runtime_free_GiB=12,
        primary='D-C at L1000',search='verified_reduction_search_v28.search unchanged for ALLfourarms',
        order='cyclic armoffset=(root+2*objective_index+seed_index)%4; equal positions within each objective/seed',
        candidate='First stable FULL observed by existing3h monitor meeting BOTH originalDgates; freeze BEFORE scores, never replace',
        inference='Rootcluster32/10000bootstrap/seed20291023448/95%; primaryD-C/L1000, other pairs/weights descriptive unadjusted',
        no_training_stop=True,no_adoption=True,no_automatic_retry=True,
        limitation='Reused already inspected synthetic-family panel, sequential descriptive, not independent validation or universal superiority',
        actor_state_metadata=metadata,inputs=pins,created_unix=time.time())
    validate_protocol(p);pin_check(pins);OUT.mkdir(mode=0o700);publish(PROTOCOL,p)
    return dict(status='PROSPECTIVE_PROTOCOL_PREPARED_NOT_EVALUATED',protocol_sha256=sha(PROTOCOL),pins=len(pins),cells=512)

def require_gate(g):
    from paired_learning_cd_gate_v1 import thresholds
    require(g['ready'] is True and thresholds(g['new_checkpointed_active_seconds'],g['new_audited_MAIN_episodes']),'BOTH originalDgates required')

def disk_samples():
    for i in range(3):
        require(shutil.disk_usage(BASE).free>=16*1024**3,'stable16GiB headroom required')
        if i<2:time.sleep(5)

def freeze_D(g,protocol,protocol_sha,ref,manifest,manifest_bytes):
    from paired_learning_comparison_bc_v1 import full_state
    require_gate(g)
    origin=read(ORIGIN);e=manifest['checkpoints'][-1]
    require(e['step']==manifest['optimizer_steps']==g['optimizer_steps_since_switch']+origin['parent']['step'],'gate and observed FULL differ')
    source=Path(ref['out'])/e['file'];require(sha(source)==e['sha256'],'observed FULL changed')
    entry=dict(checkpoint=str(source),checkpoint_sha256=e['sha256'],step=e['step'],contract_sha256=manifest['contract_sha256'])
    full_state(source,entry)
    require(read(REF)==ref,'handoff before freeze; no consumed attempt should exist')
    (OUT/'launch').mkdir(mode=0o700)
    publish(OUT/'launch/STARTED.json',dict(status='FREEZING_GATED_D_BEFORE_SCORES',gate=g,ref=ref,protocol_sha256=protocol_sha,time=time.time(),launcher_CPU_seconds=time.process_time(),launcher_CPU_cap=resource.getrlimit(resource.RLIMIT_CPU)))
    with source.open('rb') as src,(OUT/'candidate-D.pt').open('xb') as dest:
        shutil.copyfileobj(src,dest,1024**2);dest.flush();os.fsync(dest.fileno())
    require(sha(OUT/'candidate-D.pt')==e['sha256'] and sha(source)==e['sha256'],'frozen D copy differs')
    candidate=dict(entry,checkpoint=str(OUT/'candidate-D.pt'),source_checkpoint=str(source),gates=g,source_ref=ref,
        source_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),protocol_sha256=protocol_sha,
        D_origin_sha256=ORIGIN_SHA,frozen_unix=time.time(),no_training_stop=True)
    publish(OUT/'source-native-manifest.json',json.loads(manifest_bytes))
    candidate['source_manifest_snapshot_sha256']=sha(OUT/'source-native-manifest.json')
    publish(OUT/'candidate-D.json',candidate)
    return candidate

def launch_ready(expected,deadline):
    from paired_learning_cd_gate_v1 import gate
    protocol=load_protocol(expected)
    if (OUT/'launch').exists() or (OUT/'evaluation').exists() or (OUT/'candidate-D.json').exists():
        return dict(status='ALREADY_ATTEMPTED_INSPECT_ONLY',evaluation_started=(OUT/'evaluation').exists())
    g=gate()
    if not g['ready']:return {**g,'status':'WAITING_BOTH_D_GATES'}
    from check_connected_runtime_v33_owner_repair_v1 import check
    health=check();require(health['status']=='VERIFIED_V33_ACTIVE','actual healthyV33 required before D freeze')
    ref=read(REF);raw=(Path(ref['out'])/'manifest.json').read_bytes();manifest=json.loads(raw)
    disk_samples()
    try:candidate=freeze_D(g,protocol,expected,ref,manifest,raw)
    except BaseException as error:
        if (OUT/'launch').exists():publish(OUT/'launch/FAILED.json',dict(error=repr(error),no_retry=True))
        raise
    try:
        import plistlib,subprocess
        publish(OUT/'launch/FROZEN.json',dict(candidate_sha256=sha(OUT/'candidate-D.json'),checkpoint_sha256=candidate['checkpoint_sha256'],step=candidate['step'],absolute_deadline=deadline))
        job=dict(Label='org.rfknots.abcd-comparison-v1',ProgramArguments=[FRAMEWORK,'-S','-c',BOOTSTRAP,str(BASE),str(deadline),expected,sha(OUT/'candidate-D.json')],
            WorkingDirectory=str(BASE),EnvironmentVariables=dict(PYTHONEXECUTABLE=FRAMEWORK,PYTHONDONTWRITEBYTECODE='1',
              RF_KNOTS_COMPACT_V31='1',RF_KNOTS_COMPACT_ROOT=str(BASE),RF_KNOTS_COMPACT_WRITE='0',
              OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
              PYTORCH_ENABLE_MPS_FALLBACK='0',PYTHONPATH=str(BASE/'src')+':'+str(BASE/'scripts')+':'+str(BASE.parent/'pgx-mcts-bench/src')),
            RunAtLoad=True,KeepAlive=False,LaunchOnlyOnce=True,ProcessType='Background',Umask=63,
            StandardOutPath=str(BASE/OUT/'evaluation.stdout.log'),StandardErrorPath=str(BASE/OUT/'evaluation.stderr.log'))
        path=OUT/'evaluation-job.plist'
        with path.open('xb') as f:plistlib.dump(job,f);f.flush();os.fsync(f.fileno())
        launch_code='import os,sys,resource,signal;resource.setrlimit(resource.RLIMIT_CPU,(4,4));signal.signal(signal.SIGALRM,signal.SIG_DFL);signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGALRM});signal.setitimer(signal.ITIMER_REAL,20);os.execv("/bin/launchctl",["/bin/launchctl",*sys.argv[1:]])'
        result=subprocess.run([FRAMEWORK,'-S','-c',launch_code,'bootstrap','gui/'+str(os.getuid()),str(BASE/path)],capture_output=True,text=True,timeout=30)
        publish(OUT/'launch/BOOTSTRAP_RETURN.json',dict(returncode=result.returncode,stderr=result.stderr[:2000],time=time.time()))
        require(result.returncode==0,'one-shot evaluation job launch failed; preserve no retry')
        return dict(status='FROZEN_D_EVALUATION_LAUNCHED_NOT_COMPLETED',D_step=candidate['step'],D_sha256=candidate['checkpoint_sha256'])
    except BaseException as error:
        publish(OUT/'launch/FAILED.json',dict(error=repr(error),no_retry=True));raise

def arm_launcher_limits():
    require(signal.getitimer(signal.ITIMER_REAL)==(0.,0.) and signal.getsignal(signal.SIGALRM)==signal.SIG_DFL,'inherited wallalarm')
    require(all(x==resource.RLIM_INFINITY or x>=1796 for x in resource.getrlimit(resource.RLIMIT_CPU)),'stricter inherited CPUcap')
    resource.setrlimit(resource.RLIMIT_CPU,(1796,1796));signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGALRM})
    signal.setitimer(signal.ITIMER_REAL,3600)

def main():
    parser=argparse.ArgumentParser();m=parser.add_mutually_exclusive_group();m.add_argument('--prepare',action='store_true');m.add_argument('--run-if-ready',action='store_true');m.add_argument('--inspect-inputs',action='store_true')
    parser.add_argument('--protocol-sha256');a=parser.parse_args();os.chdir(BASE)
    if a.inspect_inputs:
        arm_launcher_limits();print(json.dumps(inspect_inputs(),sort_keys=True));return
    if a.prepare:print(json.dumps(prepare(),sort_keys=True));return
    if a.run_if_ready:
        arm_launcher_limits();deadline=time.monotonic()+43200
        load_protocol(a.protocol_sha256)
        import fcntl
        fd=os.open(OUT/'runner.lock',os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            print(json.dumps(launch_ready(a.protocol_sha256,deadline),sort_keys=True))
        return
    p=load_protocol(a.protocol_sha256)
    print(json.dumps(dict(status='PROTOCOL_VALID',protocol_sha256=sha(PROTOCOL),attempted=(OUT/'launch').exists(),frozen_D=(OUT/'candidate-D.json').exists(),completed=(OUT/'evaluation/COMPLETED.json').exists()),sort_keys=True))
if __name__=='__main__':main()
