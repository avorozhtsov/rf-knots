"""New E/F comparison after explicit current-F human exception; no training resume."""
import argparse,hashlib,json,math,os,resource,shutil,signal,time
from pathlib import Path
from ef_comparison_core_v1 import require,schedule
from compare_abcd_v1 import BASE,AB,REF,ORIGIN,ORIGIN_SHA,FRAMEWORK,read,sha,publish,pin_check,disk_samples
OUT=Path('artifacts/paired-learning-E-F-comparison-v1')
PROTOCOL=OUT/'PROTOCOL-v2.json'
E_RECEIPT=Path('artifacts/paired-learning-D-E-comparison-v1/candidate-E.json')
E_RECEIPT_SHA='533b2a4c6ecfff37a75ec202437b86e13f4b771e8ed858970d671ff2c1369b5b'
AUTHORITY=Path('research/566-human-current-F-exception-and-F-E-comparison.md')
AUTHORITY_SHA='4cd2aca581ff95a55b73330c2ce856f2acb738ec8cad69a5c2963ac74cd08afd'
STOP=Path('artifacts/F-human-freeze-20261120-v1')
STOP_PLAN_SHA='e706b691baacec18e068c973a306352c11a3768e80116f7d296867b97e73746c'

def require_gate(g):
    require(g.get('authorization')=='human_current_F_20261120' and g.get('authority_sha256')==AUTHORITY_SHA,'explicit current-F human exception required')
    require(g['baseline_E_receipt_sha256']==E_RECEIPT_SHA and type(g['ready']) is bool,'original gate truth required')
    require(type(g['new_checkpointed_active_seconds']) in (int,float) and math.isfinite(g['new_checkpointed_active_seconds']) and g['new_checkpointed_active_seconds']>=0,'invalid actual durable clock')
    require(type(g['new_audited_MAIN_episodes']) is int and g['new_audited_MAIN_episodes']>=200000,'audited MAIN gate required; time-only human exception')

def actors_ABC():raise RuntimeError('extra historical arms forbidden')

def load_protocol(expected):
    require(expected and sha(PROTOCOL)==expected,'external protocol SHA required');p=read(PROTOCOL)
    require(p['schema']=='rf-knots-E-F-comparison-v1' and p['arms']==['E','F'] and p['cells']==256,'fixed E/F protocol differs')
    require(p['schedule']==[list(x) for x in schedule()],'schedule differs')
    require(p['cell_cpu_seconds']==30 and p['simulations']==4096 and p['worker_CPU_seconds']==9956 and p['total_CPU_seconds']==10800,'budgets differ')
    require(p['primary']=='F-E at L1000' and p['E_receipt_sha256']==E_RECEIPT_SHA and p['human_authority_sha256']==AUTHORITY_SHA,'frozen anchors/authority differ')
    require(p['training_paused_at_F_by_human'] and p['no_automatic_retry'] and p['no_adoption'],'control policy differs')
    pin_check(p['inputs']);return p

def prepare():
    require(OUT.exists() and not (OUT/'launch').exists() and not (OUT/'candidate-F.json').exists() and not (OUT/'evaluation').exists() and not PROTOCOL.exists(),'v2 requires pristine unlaunched namespace');require(sha(AUTHORITY)==AUTHORITY_SHA and sha(STOP/'PLAN.json')==STOP_PLAN_SHA,'human stop authority differs')
    paused=read(STOP/'PAUSED.json');require(paused['status']=='HUMAN_CURRENT_F_CLEAN_FULL_PAUSED' and all(x['exit_code']==0 for x in paused['exits'].values()),'clean actual owned exits required')
    old=read('artifacts/paired-learning-D-E-comparison-v1/PROTOCOL.json');pin_check(old['inputs'])
    require(sha(E_RECEIPT)==E_RECEIPT_SHA,'immutable E receipt differs');e=read(E_RECEIPT);require(sha(e['checkpoint'])==e['checkpoint_sha256'],'E checkpoint changed')
    pins=dict(old['inputs'])
    for f in ['scripts/ef_comparison_core_v1.py','scripts/compare_ef_v2.py','scripts/evaluate_ef_v2.py','scripts/ef_job_supervisor_v2.py','scripts/verify_ef_comparison_v2.py','tests/test_ef_comparison_v2.py',str(E_RECEIPT),str(AUTHORITY),str(STOP/'PLAN.json'),str(STOP/'PAUSED.json')]:pins[f]=sha(f)
    pins[str(OUT/'PROTOCOL.json')]=sha(OUT/'PROTOCOL.json')
    p=dict(schema='rf-knots-E-F-comparison-v1',arms=['E','F'],cells=256,schedule=[list(x) for x in schedule()],panel=str(AB/'panel.json'),panel_sha256=sha(AB/'panel.json'),actors={'E':e},E_receipt_sha256=E_RECEIPT_SHA,human_authority_sha256=AUTHORITY_SHA,primary='F-E at L1000',cell_cpu_seconds=30,simulations=4096,worker_CPU_seconds=9956,launcher_CPU_seconds=800,supervisor_CPU_seconds=40,reserve_CPU_seconds=4,total_CPU_seconds=10800,total_wall_seconds=43200,launch_free_GiB=16,runtime_free_GiB=12,RSS_sampled_GiB=8,inputs=pins,training_paused_at_F_by_human=True,no_training_stop=False,no_adoption=True,no_automatic_retry=True,created_unix=time.time(),limitation='Previously inspected protected panel; sequential descriptive tracking, no universal superiority or score-based adoption',candidate_rule='Explicit human designates current accepted FULL as early F; actual old-gate values remain honest; freeze once before scores')
    publish(PROTOCOL,p);return dict(status='PREPARED_NOT_LAUNCHED',protocol_sha256=sha(PROTOCOL))

def freeze_launch(expected):
    protocol=load_protocol(expected)
    require(not (OUT/'launch').exists() and not (OUT/'candidate-F.json').exists() and not (OUT/'evaluation').exists(),'already attempted; inspect only')
    paused=read(STOP/'PAUSED.json');require(all(x['exit_code']==0 for x in paused['exits'].values()),'actual clean exits differ')
    import psutil
    from v33_source_cutover_adapter_v1 import role
    for proc in psutil.process_iter(['pid','cmdline','uids']):
        if proc.pid!=os.getpid() and proc.info['uids'] and proc.info['uids'].real==os.getuid():require(role(proc.info['cmdline'] or []) is None,'training must remain paused at F')
    ref=read(REF);mp=Path(ref['out'])/'manifest.json';raw=mp.read_bytes();m=json.loads(raw)
    require(ref==paused['ref'] and sha(mp)==paused['native_manifest_sha256'],'paused native boundary differs')
    main=Path('artifacts/continuous-train-mcts-v2/manifest.json');mainraw=main.read_bytes();mainbody=json.loads(mainraw);require(sha(main)==paused['MAIN_manifest_sha256'],'paused MAIN boundary differs')
    from paired_learning_ef_gate_v1 import gate
    g=gate(E_RECEIPT_SHA);g.update(authorization='human_current_F_20261120',authority_sha256=AUTHORITY_SHA)
    require_gate(g);require(read(REF)==ref and mp.read_bytes()==raw and main.read_bytes()==mainraw,'paused boundary changed')
    entry=m['checkpoints'][-1];require(entry['step']==m['optimizer_steps']==paused['step'],'latest saved FULL differs')
    source=Path(ref['out'])/entry['file'];actor=dict(checkpoint=str(source),checkpoint_sha256=entry['sha256'],step=entry['step'],contract_sha256=m['contract_sha256'])
    from paired_learning_comparison_bc_v1 import full_state
    saved=full_state(source,actor);require(saved['stage_draws']==m['stage_draws'],'FULL cursors differ');del saved
    disk_samples();deadline=time.monotonic()+43200;(OUT/'launch').mkdir(mode=0o700)
    publish(OUT/'launch/STARTED.json',dict(status='FREEZING_HUMAN_CURRENT_F_BEFORE_SCORES',gate=g,ref=ref,protocol_sha256=expected,time=time.time()))
    with source.open('rb') as a,(OUT/'candidate-F.pt').open('xb') as b:shutil.copyfileobj(a,b,1024**2);b.flush();os.fsync(b.fileno())
    require(sha(OUT/'candidate-F.pt')==entry['sha256']==sha(source),'F copy differs');publish(OUT/'source-native-manifest.json',m)
    with (OUT/'source-MAIN-manifest.json').open('xb') as f:f.write(mainraw);f.flush();os.fsync(f.fileno())
    f=dict(actor,checkpoint=str(OUT/'candidate-F.pt'),source_checkpoint=str(source),source_ref=ref,gates=g,protocol_sha256=expected,D_origin_sha256=ORIGIN_SHA,source_manifest_snapshot_sha256=sha(OUT/'source-native-manifest.json'),MAIN_manifest_snapshot_sha256=sha(OUT/'source-MAIN-manifest.json'),MAIN_next_task_at_freeze=mainbody['next_task'],next_checkpoint='G',G_durable_origin_since_original_switch=353675.8622025943+g['new_checkpointed_active_seconds'],G_MAIN_boundary_rule='Conservative ceil frozen MAIN cursor/32 and actor strictly beyond frozen F, no prestarted/ambiguous/regressed/partial credit',frozen_unix=time.time(),human_early_checkpoint=True,training_paused_at_F_by_human=True,no_training_stop=False,G_resume_authorized=False)
    publish(OUT/'candidate-F.json',f);publish(OUT/'launch/FROZEN.json',dict(step=f['step'],checkpoint_sha256=f['checkpoint_sha256'],candidate_sha256=sha(OUT/'candidate-F.json'),deadline=deadline))
    import plistlib,subprocess
    job=dict(Label='org.rfknots.ef-comparison-v1',ProgramArguments=[FRAMEWORK,'-S',str(BASE/'scripts/ef_job_supervisor_v2.py'),str(BASE),str(deadline),expected,sha(OUT/'candidate-F.json')],WorkingDirectory=str(BASE),EnvironmentVariables=dict(PYTHONEXECUTABLE=FRAMEWORK,PYTHONDONTWRITEBYTECODE='1',RF_KNOTS_COMPACT_V31='1',RF_KNOTS_COMPACT_ROOT=str(BASE),RF_KNOTS_COMPACT_WRITE='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTORCH_ENABLE_MPS_FALLBACK='0'),RunAtLoad=True,KeepAlive=False,LaunchOnlyOnce=True,ProcessType='Background',Umask=63,StandardOutPath=str(BASE/OUT/'evaluation.stdout.log'),StandardErrorPath=str(BASE/OUT/'evaluation.stderr.log'))
    path=OUT/'evaluation-job.plist'
    with path.open('xb') as out:plistlib.dump(job,out);out.flush();os.fsync(out.fileno())
    code='import os,sys,resource,signal;resource.setrlimit(resource.RLIMIT_CPU,(4,4));signal.signal(signal.SIGALRM,signal.SIG_DFL);signal.setitimer(signal.ITIMER_REAL,20);os.execv("/bin/launchctl",["/bin/launchctl",*sys.argv[1:]])'
    result=subprocess.run([FRAMEWORK,'-S','-c',code,'bootstrap','gui/'+str(os.getuid()),str(BASE/path)],capture_output=True,text=True,timeout=30)
    publish(OUT/'launch/BOOTSTRAP_RETURN.json',dict(returncode=result.returncode,stderr=result.stderr,time=time.time()));require(result.returncode==0,'one-shot launch failed; no retry')
    return dict(status='HUMAN_F_FROZEN_E_F_LAUNCHED_NOT_COMPLETED',step=f['step'],protocol_sha256=expected,candidate_sha256=sha(OUT/'candidate-F.json'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--launch',action='store_true');p.add_argument('--protocol-sha256');a=p.parse_args();os.chdir(BASE)
    if a.prepare:print(json.dumps(prepare()));return
    require(a.launch,'explicit action required');resource.setrlimit(resource.RLIMIT_CPU,(800,800));signal.signal(signal.SIGALRM,signal.SIG_DFL);signal.setitimer(signal.ITIMER_REAL,3600);print(json.dumps(freeze_launch(a.protocol_sha256)),flush=True)
if __name__=='__main__':main()
