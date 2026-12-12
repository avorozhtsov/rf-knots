"""Authorized prospective D/E comparison; never controls training or retries cells."""
import argparse,hashlib,json,os,resource,shutil,signal,time
from pathlib import Path
from de_comparison_core_v1 import require,schedule
from compare_abcd_v1 import BASE,AB,REF,ORIGIN,ORIGIN_SHA,FRAMEWORK,read,sha,publish,pin_check,disk_samples
OUT=Path('artifacts/paired-learning-D-E-comparison-v1')
PROTOCOL=OUT/'PROTOCOL.json'
E_ORIGIN_SHA='1cb2c5e21e9a92d6d3cbf15076588af80e6f704a79b923a66616117cf2cbc42b'
D_RECEIPT=Path('artifacts/paired-learning-A-B-C-D-v1/candidate-D.json')
D_RECEIPT_SHA='b0af69c1d8e24899ff17fdcd995ed5d3580c8721bc20b3a6582d5841a98c073c'

def require_gate(g):
    from paired_learning_de_gate_v1 import thresholds
    require(g['ready'] is True and thresholds(g['new_checkpointed_active_seconds'],g['new_audited_MAIN_episodes']),'both E gates required')

def load_protocol(expected):
    require(expected and sha(PROTOCOL)==expected,'external protocol SHA required')
    p=read(PROTOCOL)
    require(p['schema']=='rf-knots-D-E-comparison-v1' and p['arms']==['D','E'] and p['cells']==256,'fixed D/E protocol differs')
    require(p['schedule']==[list(x) for x in schedule()],'fixed schedule differs')
    require(p['cell_cpu_seconds']==30 and p['simulations']==4096 and p['worker_CPU_seconds']==9956,'budgets differ')
    require(p['primary']=='E-D at L1000' and p['D_receipt_sha256']==D_RECEIPT_SHA and p['E_origin_sha256']==E_ORIGIN_SHA,'anchor differs')
    pin_check(p['inputs']);return p

def actors_ABC():
    raise RuntimeError('historical extra arms forbidden')

def prepare():
    require(not OUT.exists(),'namespace already exists')
    old=read('artifacts/paired-learning-A-B-C-D-v1/PROTOCOL.json');pin_check(old['inputs'])
    require(sha(D_RECEIPT)==D_RECEIPT_SHA,'D receipt changed')
    d=read(D_RECEIPT);require(sha(d['checkpoint'])==d['checkpoint_sha256'],'D changed')
    pins=dict(old['inputs'])
    for n in ['scripts/de_comparison_core_v1.py','scripts/compare_de_v1.py','scripts/evaluate_de_v1.py','scripts/de_job_supervisor_v1.py','tests/test_de_comparison_v1.py',str(D_RECEIPT),'research/560-successive-checkpoints-and-D-E-comparison.md']:
        pins[n]=sha(n)
    p=dict(schema='rf-knots-D-E-comparison-v1',arms=['D','E'],cells=256,schedule=[list(x) for x in schedule()],
        panel=str(AB/'panel.json'),panel_sha256=sha(AB/'panel.json'),actors={'D':d},D_receipt_sha256=D_RECEIPT_SHA,E_origin_sha256=E_ORIGIN_SHA,
        primary='E-D at L1000',cell_cpu_seconds=30,simulations=4096,worker_CPU_seconds=9956,launcher_CPU_seconds=800,
        supervisor_CPU_seconds=40,reserve_CPU_seconds=4,total_CPU_seconds=10800,total_wall_seconds=43200,
        launch_free_GiB=16,runtime_free_GiB=12,RSS_sampled_GiB=8,inputs=pins,
        no_training_stop=True,no_adoption=True,no_automatic_retry=True,created_unix=time.time(),
        limitation='Previously inspected protected panel, descriptive sequential tracking; no universal superiority or score-based adoption',
        candidate_rule='First currently provable stable FULL after authorization; historical milestone checkpoint eligibility not reconstructed; freeze before scores')
    OUT.mkdir(mode=0o700);publish(PROTOCOL,p)
    return dict(status='PREPARED_NOT_LAUNCHED',protocol_sha256=sha(PROTOCOL))

def freeze_launch(expected):
    protocol=load_protocol(expected)
    require(not (OUT/'launch').exists() and not (OUT/'candidate-E.json').exists() and not (OUT/'evaluation').exists(),'already attempted; inspect only')
    from check_connected_runtime_v33_owner_repair_v2 import check
    try:check()
    except ValueError as error:
        require(str(error)=='awaiting advancing native V33 minute','unexpected health failure')
        # A verified ordinary hourly FULL handoff is a permitted phase, not ACTIVE.
        from v33_source_cutover_adapter_v1 import discover
        actual=discover();owners=[x for x in actual['replacement'] if any(Path(a).name=='connected_learning_supervisor_v33_owner_repair_v2.py' for a in x.command)]
        require(len(owners)==1 and not actual['owner'] and not actual['learner'] and len(actual['MAIN'])==1 and actual['MAIN'][0].parent==owners[0].process.pid,'handoff ownership differs')
        for n in ('OWNER_FAILED.json','FAILED.json','CLEANUP_STATUS.json'):
            require(not (Path('artifacts/v33-owner-repair-20261110-v2')/n).exists(),'current owner failure')
        require(not Path('artifacts/connected-learning-live-v33-prefix-v1/failure.json').exists(),'root failure')
        hr=read(REF);hm=read(Path(hr['out'])/'manifest.json')
        require(hm['status']=='checkpointed' and hm['stop_reason']=='user_stop_request','not ordinary FULL handoff')
        require(read(Path(hr['out'])/'STOP_REQUEST')['reason']=='authorized hourly full-state audited snapshot intake','unauthorized handoff reason')
    from paired_learning_de_gate_v1 import gate
    ref=read(REF);mp=Path(ref['out'])/'manifest.json';raw=mp.read_bytes();m=json.loads(raw)
    g=gate(E_ORIGIN_SHA);require_gate(g)
    require(read(REF)==ref and mp.read_bytes()==raw,'concurrent handoff; read-only pending, no attempt')
    require(m['optimizer_steps']==3907511+g['optimizer_steps_since_D'],'gate/FULL step differs')
    entry=m['checkpoints'][-1];require(entry['step']==m['optimizer_steps'],'latest FULL differs')
    source=Path(ref['out'])/entry['file']
    actor=dict(checkpoint=str(source),checkpoint_sha256=entry['sha256'],step=entry['step'],contract_sha256=m['contract_sha256'])
    from paired_learning_comparison_bc_v1 import full_state
    saved=full_state(source,actor);require(saved['stage_draws']==m['stage_draws'],'FULL source cursors differ');del saved
    disk_samples()
    require(read(REF)==ref and mp.read_bytes()==raw,'handoff before freeze; no attempt')
    main=Path('artifacts/continuous-train-mcts-v2/manifest.json');mainraw=main.read_bytes();mainbody=json.loads(mainraw)
    deadline=time.monotonic()+43200
    (OUT/'launch').mkdir(mode=0o700)
    publish(OUT/'launch/STARTED.json',dict(status='FREEZING_E_BEFORE_SCORES',gate=g,ref=ref,protocol_sha256=expected,time=time.time()))
    with source.open('rb') as a,(OUT/'candidate-E.pt').open('xb') as b:
        shutil.copyfileobj(a,b,1024**2);b.flush();os.fsync(b.fileno())
    require(sha(OUT/'candidate-E.pt')==entry['sha256']==sha(source),'E copy differs')
    publish(OUT/'source-native-manifest.json',m)
    with (OUT/'source-MAIN-manifest.json').open('xb') as f:f.write(mainraw);f.flush();os.fsync(f.fileno())
    e=dict(actor,checkpoint=str(OUT/'candidate-E.pt'),source_checkpoint=str(source),source_ref=ref,gates=g,
        protocol_sha256=expected,D_origin_sha256=ORIGIN_SHA,source_manifest_snapshot_sha256=sha(OUT/'source-native-manifest.json'),
        MAIN_manifest_snapshot_sha256=sha(OUT/'source-MAIN-manifest.json'),MAIN_next_task_at_freeze=mainbody['next_task'],
        next_checkpoint='F',F_durable_origin_since_original_switch=175757.62906154478+g['new_checkpointed_active_seconds'],
        F_MAIN_boundary_rule='Exclude all batches started before sampled freeze cursor and actors at or below frozen E; conservatively round next_task up to full batch boundary; independently audit all credited FULL batches',
        frozen_unix=time.time(),no_training_stop=True,late_freeze_after_accounting_milestone=True)
    publish(OUT/'candidate-E.json',e)
    publish(OUT/'launch/FROZEN.json',dict(step=e['step'],checkpoint_sha256=e['checkpoint_sha256'],candidate_sha256=sha(OUT/'candidate-E.json'),deadline=deadline))
    import plistlib,subprocess
    job=dict(Label='org.rfknots.de-comparison-v1',ProgramArguments=[FRAMEWORK,'-S',str(BASE/'scripts/de_job_supervisor_v1.py'),str(BASE),str(deadline),expected,sha(OUT/'candidate-E.json')],
        WorkingDirectory=str(BASE),EnvironmentVariables=dict(PYTHONEXECUTABLE=FRAMEWORK,PYTHONDONTWRITEBYTECODE='1',RF_KNOTS_COMPACT_V31='1',RF_KNOTS_COMPACT_ROOT=str(BASE),RF_KNOTS_COMPACT_WRITE='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTORCH_ENABLE_MPS_FALLBACK='0'),
        RunAtLoad=True,KeepAlive=False,LaunchOnlyOnce=True,ProcessType='Background',Umask=63,
        StandardOutPath=str(BASE/OUT/'evaluation.stdout.log'),StandardErrorPath=str(BASE/OUT/'evaluation.stderr.log'))
    path=OUT/'evaluation-job.plist'
    with path.open('xb') as f:plistlib.dump(job,f);f.flush();os.fsync(f.fileno())
    from compare_abcd_v1 import FRAMEWORK as fw
    code='import os,sys,resource,signal;resource.setrlimit(resource.RLIMIT_CPU,(4,4));signal.signal(signal.SIGALRM,signal.SIG_DFL);signal.setitimer(signal.ITIMER_REAL,20);os.execv("/bin/launchctl",["/bin/launchctl",*sys.argv[1:]])'
    r=subprocess.run([fw,'-S','-c',code,'bootstrap','gui/'+str(os.getuid()),str(BASE/path)],capture_output=True,text=True,timeout=30)
    publish(OUT/'launch/BOOTSTRAP_RETURN.json',dict(returncode=r.returncode,stderr=r.stderr,time=time.time()))
    require(r.returncode==0,'one-shot launch failed, no retry')
    return dict(status='E_FROZEN_D_E_LAUNCHED_NOT_COMPLETED',step=e['step'],protocol_sha256=expected,candidate_sha256=sha(OUT/'candidate-E.json'))

def main():
    a=argparse.ArgumentParser();a.add_argument('--prepare',action='store_true');a.add_argument('--launch',action='store_true');a.add_argument('--protocol-sha256');args=a.parse_args();os.chdir(BASE)
    if args.prepare:print(json.dumps(prepare()));return
    require(args.launch,'explicit action required')
    resource.setrlimit(resource.RLIMIT_CPU,(800,800));signal.signal(signal.SIGALRM,signal.SIG_DFL);signal.setitimer(signal.ITIMER_REAL,3600)
    print(json.dumps(freeze_launch(args.protocol_sha256)),flush=True)
if __name__=='__main__':main()
