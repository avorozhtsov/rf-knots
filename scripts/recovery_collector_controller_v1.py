"""One-shot recovery process controller. No implicit plan, CLI or live defaults.

execute() requires an independently reviewed prospective plan. Only the new
disposable worker is controlled; no supervisor/learner/MAIN signal or mutation.
Kernel default-action alarms bound stalled C/import/file calls independently of
Python scheduling. No Python timeout handler pretends to interrupt a stuck call.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import select
import signal
import subprocess
import sys
import time


WORKER = 'scripts/recovery_collector_worker_v1.py'
ATTEMPT = 'artifacts/random-TRAIN-recovery-controller-v1'
FIXED = {
    WORKER: 'a9cf41f53907a90cd077d1a9f7b4cdf6eb54219aec51e778985f699f2db6a058',
    'tests/test_recovery_collector_worker_v1.py':
        'ab5d3f1123b67ae5a62f5eefc9456efde3eede659cc4ab99572ad422cb73079d',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def limits(plan):
    args = plan['arguments']
    total, wall = args['total_cpu'], args['total_wall']
    parent, worker = plan['controller_cpu'], plan['worker_cpu']
    require(all(type(v) is int for v in (total, wall, parent, worker)), 'integer budgets required')
    require(1 <= args['windows'] <= 4 and type(args['windows']) is int
            and 1400*args['windows'] <= total <= 14400 and total <= wall <= 28800,
            'bounded fixed schedule required')
    require(parent >= 10 and worker >= 1400*args['windows']
            and parent+worker+4 <= total, 'disjoint CPU quotas plus granularity reserve required')
    require(type(plan['max_worker_rss_bytes']) is int
            and 0 < plan['max_worker_rss_bytes'] <= 12*2**30, 'explicit RSS ceiling required')
    return parent, worker, wall


def arm_kernel_limits(cpu, deadline, *, resource_api=resource, signal_api=signal,
                      monotonic=time.monotonic):
    """Self-only, absolute lifetime CPU and absolute monotonic wall deadline.

    SIG_DFL is intentional: a Python handler cannot bound a blocked C function.
    Never raises an inherited stricter CPU cap, replaces an existing timer or
    runs inside an unrelated already-imported RF process.
    """
    require(type(cpu) is int and cpu > 0, 'positive integer lifetime CPU required')
    require(type(deadline) in (int, float) and math.isfinite(deadline), 'finite deadline required')
    left = deadline-monotonic()
    require(0 < left <= 28800, 'wall deadline already exhausted or unbounded')
    require(signal_api.getitimer(signal_api.ITIMER_REAL) == (0.0, 0.0), 'existing timer refused')
    require(signal_api.getsignal(signal_api.SIGALRM) == signal_api.SIG_DFL,
            'existing alarm handler refused')
    before = resource_api.getrlimit(resource_api.RLIMIT_CPU)
    require(all(v == resource_api.RLIM_INFINITY or v >= cpu for v in before),
            'stricter inherited CPU cap refused')
    # Unblock the default-action signal; no callback or GIL participation.
    signal_api.pthread_sigmask(signal_api.SIG_UNBLOCK, {signal_api.SIGALRM})
    signal_api.setitimer(signal_api.ITIMER_REAL, left)
    resource_api.setrlimit(resource_api.RLIMIT_CPU, (cpu, cpu))
    require(resource_api.getrlimit(resource_api.RLIMIT_CPU) == (cpu, cpu), 'CPU readback failed')
    require(0 < signal_api.getitimer(signal_api.ITIMER_REAL)[0] <= left, 'wall timer readback failed')
    return dict(cpu=cpu, deadline=deadline, default_action_alarm=True)


# -S avoids sitecustomize/Torch/archive imports before kernel caps. The exact
# bootstrap text is part of the reviewed controller SHA and retained argv.
# The frozen payload is run as the named script by this explicit bootstrap,
# without editing its historical bytes or claiming it acquired a main().
BOOTSTRAP = r'''
import os, sys, signal, resource, time
cpu=int(sys.argv[1]); deadline=float(sys.argv[2]); root=sys.argv[3]
assert cpu>0 and 0<deadline-time.monotonic()<=28800
assert signal.getitimer(signal.ITIMER_REAL)==(0.0,0.0)
assert signal.getsignal(signal.SIGALRM)==signal.SIG_DFL
signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGALRM})
signal.setitimer(signal.ITIMER_REAL,deadline-time.monotonic())
assert all(v==resource.RLIM_INFINITY or v>=cpu for v in resource.getrlimit(resource.RLIMIT_CPU))
resource.setrlimit(resource.RLIMIT_CPU,(cpu,cpu))
import hashlib,json,runpy
from pathlib import Path
request=Path(sys.argv[4]); expected=sys.argv[5]; ack=int(sys.argv[6]); ready=int(sys.argv[7])
raw=request.read_bytes(); assert len(raw)<=8*1024*1024 and hashlib.sha256(raw).hexdigest()==expected
plan=json.loads(raw); assert plan['parent_pid']==os.getppid() and plan['root']==root
assert plan['worker_cpu']==cpu and plan['deadline']==deadline
for name,digest in plan['reviewed_inputs'].items():
    assert hashlib.sha256((Path(root)/name).read_bytes()).hexdigest()==digest
# Known Python process creation paths are refused BEFORE workload imports.
# This is non-adversarial descendant refusal, not a kernel security sandbox.
def no_descendants(event,args):
    if event in ('os.fork','os.forkpty','os.posix_spawn','subprocess.Popen'):
        raise RuntimeError('recovery worker descendants forbidden')
sys.addaudithook(no_descendants)
import site
site.main()
sys.path.insert(0,str(Path(root)/'scripts'))
from v33_cutover_artifacts_v1 import MetadataDirectory
with MetadataDirectory(Path(plan['attempt'])) as d:
    receipt=d.publish_once('BOOTSTRAP.json',dict(pid=os.getpid(),parent_pid=os.getppid(),request_sha256=expected,
        cpu=list(resource.getrlimit(resource.RLIMIT_CPU)),deadline=deadline,
        alarm_remaining=signal.getitimer(signal.ITIMER_REAL)[0],descendants_forbidden=True))
os.write(ready,(receipt+'\n').encode()); os.close(ready)
assert os.read(ack,1)==b'1'; os.close(ack)
assert os.getppid()==plan['parent_pid'] and time.monotonic()<deadline
worker=Path(root)/'scripts/recovery_collector_worker_v1.py'
sys.argv=[str(worker)]
payload=runpy.run_path(str(worker))
payload['run_payload'](Path(root),plan['arguments'],control=plan['worker_control'],
    expected_parent_pid=plan['parent_pid'],worker_cpu_seconds=cpu,
    reviewed_inputs={k:plan['reviewed_inputs'][k] for k in plan['worker_inputs']})
'''

# Reviewed launch shim: -S first, kernel caps before archive/site/controller
# imports. There is no fake argv or automatic run/prepare fallback. The exact
# prospective protocol SHA and independently expected controller bytes are read
# before importing the controller. Deadline comes from before Popen/tool launch.
OUTER_BOOTSTRAP = r'''
import os,sys,resource,signal,time
cpu=int(sys.argv[1]); deadline=float(sys.argv[2]); root=sys.argv[3]
assert 0<cpu<=14400 and 0<deadline-time.monotonic()<=28800
assert signal.getitimer(signal.ITIMER_REAL)==(0.0,0.0)
assert signal.getsignal(signal.SIGALRM)==signal.SIG_DFL
signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGALRM})
signal.setitimer(signal.ITIMER_REAL,deadline-time.monotonic())
assert all(v==resource.RLIM_INFINITY or v>=cpu for v in resource.getrlimit(resource.RLIMIT_CPU))
resource.setrlimit(resource.RLIMIT_CPU,(cpu,cpu))
assert os.getcwd()==root
# Permanent attempt evidence BEFORE site/archive/controller imports. Even a
# fatal signal/import failure cannot erase the consumed namespace/attempt.
attempt=root+'/artifacts/random-TRAIN-recovery-controller-v1'
os.mkdir(attempt,0o700)
fd=os.open(attempt+'/BOOTSTRAP_STARTED',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
os.write(fd,('pid=%s deadline=%s cpu=%s\n'%(os.getpid(),deadline,cpu)).encode());os.fsync(fd);os.close(fd)
dfd=os.open(attempt,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW);os.fsync(dfd);os.close(dfd)
identity=os.stat(attempt,follow_symlinks=False)
import hashlib,json
from pathlib import Path
path=Path(sys.argv[4]); expected=sys.argv[5]
raw=path.read_bytes(); assert len(raw)<=8*1024*1024 and hashlib.sha256(raw).hexdigest()==expected
plan=json.loads(raw); assert plan['arguments']['total_cpu']==cpu
for name,digest in plan['reviewed_inputs'].items():
    assert hashlib.sha256((Path(root)/name).read_bytes()).hexdigest()==digest
os.environ.update(RF_KNOTS_COMPACT_V31='1',RF_KNOTS_COMPACT_ROOT=root,
    RF_KNOTS_COMPACT_WRITE='1',PYTHONDONTWRITEBYTECODE='1')
sys.path[:0]=[str(Path(root)/'scripts/compact_runtime_v31a'),str(Path(root)/'scripts')]
import site
site.main()
from recovery_collector_controller_v1 import execute
execute(Path(root),plan,entry_deadline=deadline,
    entry_attempt=(identity.st_dev,identity.st_ino,os.getpid()))
'''


def check_review(root, plan):
    """Exact externally reviewed closure, before importing workload helpers."""
    required = {WORKER, 'tests/test_recovery_collector_worker_v1.py',
                'scripts/recovery_collector_controller_v1.py',
                'tests/test_recovery_collector_controller_v1.py'}
    pins = plan['reviewed_inputs']
    require(type(pins) is dict and required <= set(pins), 'reviewed controller/worker/test pins required')
    for name, digest in pins.items():
        path = Path(name)
        require(not path.is_absolute() and '..' not in path.parts
                and path.parts[0] in ('scripts', 'tests', 'artifacts', 'src', 'research'), 'invalid review input')
        require(type(digest) is str and len(digest)==64
                and hashlib.sha256((root/path).read_bytes()).hexdigest()==digest,
                'reviewed bytes differ: '+name)
    require(all(pins[k] == v for k,v in FIXED.items()), 'frozen506 payload differs')
    # Extract a literal from already SHA-checked bytes, never import unreviewed
    # helpers to discover which bytes should have been reviewed.
    import ast
    tree=ast.parse((root/WORKER).read_text())
    deps=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
              and any(isinstance(t,ast.Name) and t.id=='DEPENDENCIES' for t in n.targets))
    require(all(pins.get(k)==v for k,v in deps.items()), 'complete frozen worker helper closure required')
    require(pins.get('scripts/v33_owned_process_v1.py')==
            'd1a1c788763fce863619ab32d9691774f5c886f77ba9854862772a41c3d4c73e'
            and 'tests/test_v33_owned_process_v1.py' in pins, 'reviewed exact ownership helper required')


def terminate_owned(owned, child):
    """Never signal by raw PID; only the retained exact dedicated child."""
    if child.poll() is None:
        owned.verify()
        owned.process.kill()  # retained psutil Process checks PID reuse
    return child.wait(timeout=5)


def execute(root, plan, *, entry_deadline=None, entry_attempt=None):
    """One attempt; caller must run in a fresh dedicated controller process.

    No default plan, CLI, retry or source installation. Full protocol and review
    are still caller obligations. COMPLETED means collected, NOT recovered live.
    """
    # Arm before filesystem review/helper imports. The dedicated entry bootstrap
    # must additionally cover interpreter startup before this function is called.
    parent_cpu, worker_cpu, wall = limits(plan)
    start = time.monotonic()
    deadline = start+wall if entry_deadline is None else entry_deadline
    if entry_deadline is None:
        arm_kernel_limits(plan['arguments']['total_cpu'], deadline)
    else:
        require(0 < deadline-start <= wall
                and resource.getrlimit(resource.RLIMIT_CPU)==(plan['arguments']['total_cpu'],)*2
                and signal.getsignal(signal.SIGALRM)==signal.SIG_DFL
                and 0 < signal.getitimer(signal.ITIMER_REAL)[0] <= deadline-start+.1,
                'entry bootstrap kernel limits differ')
    root = Path(root)
    require(root.is_absolute() and root.resolve(strict=True)==root==Path.cwd().resolve(), 'canonical cwd required')
    require(not any(n=='torch' or n.startswith(('torch.', 'rf_knots.')) or n=='rf_knots'
                    for n in sys.modules), 'fresh controller without RF/Torch required')
    check_review(root, plan)
    # Explicit common-v31a writer environment, not implicit archive fallback.
    require(os.environ.get('RF_KNOTS_COMPACT_V31')=='1'
            and os.environ.get('RF_KNOTS_COMPACT_WRITE')=='1'
            and os.environ.get('RF_KNOTS_COMPACT_ROOT')==str(root), 'explicit v31a writer transport required')
    from v33_cutover_artifacts_v1 import MetadataDirectory, OneShotJournal
    from v33_owned_process_v1 import OwnedProcess
    from recovery_collector_worker_v1 import DEPENDENCIES, WORKER_INPUTS
    require(all(plan['reviewed_inputs'].get(k)==v for k,v in DEPENDENCIES.items()),
            'complete frozen worker helper closure required')
    namespace = root/plan['arguments']['namespace']
    require(namespace.parent==root/'artifacts' and namespace.name.startswith('random-TRAIN-recovery-')
            and not namespace.exists(), 'new direct recovery namespace required')
    attempt = root/ATTEMPT
    # Canonical exclusive directory itself permanently consumes this version's
    # attempt, including crashes before STARTED or bootstrap/import failure.
    if entry_attempt is None:
        attempt.mkdir(mode=0o700)
    else:
        info=attempt.lstat()
        require(entry_deadline is not None and entry_attempt==(info.st_dev,info.st_ino,os.getpid())
                and {p.name for p in attempt.iterdir()}=={'BOOTSTRAP_STARTED'},
                'exact retained exclusive bootstrap attempt required')
    child = owned = None
    with MetadataDirectory(attempt) as directory:
        journal = OneShotJournal(directory, 'bounded-recovery-controller-v1')
        try:
            # Bound pre-launch operations too. The total cap is inherited by
            # children; self quota is lowered immediately after one launch.
            require(time.process_time()<parent_cpu, 'controller prelaunch CPU quota exhausted')
            for _ in range(3):
                require(__import__('shutil').disk_usage(root).free >= 16*2**30, 'launch disk below16GiB')
                time.sleep(1)
            worker_control = root/'artifacts/random-TRAIN-recovery-control-controller-v1'
            worker_control.mkdir(mode=0o700)
            request = dict(plan,root=str(root),parent_pid=os.getpid(),deadline=deadline,
                           attempt=str(attempt),worker_control=str(worker_control),worker_inputs=sorted(WORKER_INPUTS))
            digest = directory.publish_once('PLAN.json', request)
            read_fd, write_fd = os.pipe()
            ready_read, ready_write = os.pipe()
            command = [sys.executable,'-S','-c',BOOTSTRAP,str(worker_cpu),str(deadline),str(root),
                       str(attempt/'PLAN.json'),digest,str(read_fd),str(ready_write)]
            env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                       VECLIB_MAXIMUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
            try:
                with open(attempt/'worker.log','xb',buffering=0) as output:
                    child = subprocess.Popen(command,cwd=root,env=env,pass_fds=(read_fd,ready_write),
                                             stdout=output,stderr=subprocess.STDOUT)
                resource.setrlimit(resource.RLIMIT_CPU,(parent_cpu,parent_cpu))
                owned = OwnedProcess(child.pid,cwd=root,command=command)
                journal.event('WORKER_LAUNCHED',owned.identity())
                os.close(read_fd); read_fd = None
                os.close(ready_write); ready_write=None
                acknowledged = False
                while True:
                    code = child.poll()
                    require(time.monotonic()<deadline, 'total wall deadline reached')
                    if code is not None:
                        break
                    try:
                        owned.verify()
                        children=owned.process.children(recursive=True)
                        rss=owned.process.memory_info().rss
                    except BaseException as error:
                        # A narrow actual-reap check, not absence=>exit0 or a
                        # generic retry. Preserve identity errors for live PID.
                        import psutil
                        if not isinstance(error,(psutil.NoSuchProcess,ValueError)):
                            raise
                        code=child.poll()
                        if code is None:raise
                        break
                    require(not children, 'unexpected worker descendants')
                    require(rss <= plan['max_worker_rss_bytes'], 'worker RSS ceiling')
                    require(__import__('shutil').disk_usage(root).free >= 12*2**30, 'runtime disk below12GiB')
                    if not acknowledged and select.select([ready_read],[],[],0)[0]:
                        notification=os.read(ready_read,65)
                        require(len(notification)==65 and notification[-1:]==b'\n', 'complete bootstrap notification required')
                        body=directory.verify_json('BOOTSTRAP.json',notification[:64].decode(),lambda b:b)
                        require(body['pid']==child.pid and body['parent_pid']==os.getpid()
                                and body['request_sha256']==digest and body['cpu']==[worker_cpu,worker_cpu]
                                and body['deadline']==deadline and body['alarm_remaining']>0
                                and body['descendants_forbidden'] is True, 'bootstrap handshake differs')
                        check_review(root,plan)
                        journal.event('BOOTSTRAP_VERIFIED',dict(pid=child.pid,request_sha256=digest))
                        require(time.monotonic()<deadline, 'deadline crossed before worker ACK')
                        os.write(write_fd,b'1'); os.close(write_fd); write_fd=None
                        acknowledged=True
                    require(acknowledged or time.monotonic()<start+30, 'bootstrap handshake deadline')
                    time.sleep(.1)
                require(acknowledged and code==0, 'worker exit is not successful: '+str(code))
                completed = json.loads((worker_control/'WORKER_COMPLETED.json').read_text())
                require(completed['status']=='COMPLETED_FIXED_COLLECTION_NOT_SOURCE_HEALTH'
                        and completed['fixed_windows']==plan['arguments']['windows']
                        and completed['next_batch']==1605+4*plan['arguments']['windows']
                        and not (worker_control/'WORKER_FAILED.json').exists(), 'worker completion evidence differs')
                require(time.monotonic()<deadline, 'late completion refused')
                result = dict(status='COMPLETED_BOUNDED_COLLECTION_NOT_LIVE_RECOVERY',exit_code=code,
                              worker_completed=completed,source_recovery_authorized=False,
                              native_launch_authorized=False,no_automatic_retry=True)
                journal.event('WORKER_REAPED_AND_COMPLETED',result)
                directory.publish_once('COMPLETED.json',result)
                return result
            finally:
                if read_fd is not None: os.close(read_fd)
                if write_fd is not None: os.close(write_fd)
                if ready_read is not None: os.close(ready_read)
                if ready_write is not None: os.close(ready_write)
        except BaseException as original:
            cleanup = None
            if child is not None:
                try:
                    require(owned is not None, 'uncaptured child identity; preserve/review')
                    cleanup = terminate_owned(owned,child)
                except BaseException as error:
                    cleanup = type(error).__name__+': '+str(error)[:512]
            try:
                directory.publish_once('FAILED.json',dict(status='FAILED_PRESERVE_NO_RETRY',
                    error_type=type(original).__name__,error=str(original)[:1024],worker_exit=cleanup,
                    no_automatic_retry=True,source_recovery_authorized=False))
            except BaseException:
                pass
            raise


def main():
    """Explicit execution only; no implicit parent selection or recovery mode.

    deadline is captured by the launching tool BEFORE starting this process,
    thereby including interpreter/module imports in the absolute wall boundary.
    A separate externally SHA-bound plan must already exist; never prepare/run
    implicitly, resume an attempt or install a newly collected source here.
    """
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute',action='store_true',required=True)
    parser.add_argument('--plan',required=True)
    parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--total-cpu',type=int,required=True)
    parser.add_argument('--deadline',type=float,required=True)
    args=parser.parse_args()
    require(0 < args.total_cpu <= 14400, 'bounded total CPU required')
    arm_kernel_limits(args.total_cpu,args.deadline)
    root=Path(__file__).resolve().parent.parent
    require(Path.cwd().resolve()==root, 'explicit repository cwd required')
    path=Path(args.plan)
    require(path.is_absolute() and path.parent.parent==root/'artifacts'
            and path.parent.name.startswith('random-TRAIN-recovery-protocol-')
            and path.name=='PLAN.json' and path.resolve(strict=True)==path,
            'separate explicit prospective protocol path required')
    raw=path.read_bytes()
    require(len(raw)<=8*1024*1024 and hashlib.sha256(raw).hexdigest()==args.plan_sha256,
            'exact prospective plan SHA required')
    plan=json.loads(raw)
    require(plan['arguments']['total_cpu']==args.total_cpu,'entry CPU differs from plan')
    execute(root,plan,entry_deadline=args.deadline)


if __name__=='__main__':
    main()
