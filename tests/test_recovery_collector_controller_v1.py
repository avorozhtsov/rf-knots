"""No RF operations. Pure checks and opt-in disposable kernel-alarm proof."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
import recovery_collector_controller_v1 as C


def plan():
    return dict(arguments=dict(windows=1,total_cpu=1800,total_wall=3600),
                controller_cpu=96,worker_cpu=1700,max_worker_rss_bytes=4*2**30)


@pytest.mark.parametrize('field,value', [('controller_cpu',0),('worker_cpu',1800),
    ('max_worker_rss_bytes',0),('max_worker_rss_bytes',13*2**30)])
def test_bad_limits(field,value):
    p=plan();p[field]=value
    with pytest.raises(ValueError):C.limits(p)


@pytest.mark.parametrize('key,value',[('windows',True),('windows',0),('windows',5),
    ('total_cpu',1399),('total_wall',1799),('total_wall',28801)])
def test_bad_schedule(key,value):
    p=plan();p['arguments'][key]=value
    with pytest.raises(ValueError):C.limits(p)


def test_disjoint_budget_has_total_reserve():
    assert C.limits(plan())==(96,1700,3600)


class Resource:
    RLIMIT_CPU=0;RLIM_INFINITY=-1
    def __init__(self):self.cap=(-1,-1)
    def getrlimit(self,key):return self.cap
    def setrlimit(self,key,value):self.cap=value


class Signal:
    ITIMER_REAL=0;SIGALRM=14;SIG_DFL=0;SIG_UNBLOCK=1
    def __init__(self):self.timer=(0.,0.);self.handler=0;self.unblocked=False
    def getitimer(self,key):return self.timer
    def getsignal(self,key):return self.handler
    def pthread_sigmask(self,*args):self.unblocked=True
    def setitimer(self,key,left):self.timer=(left,0.)


def test_self_kernel_caps_readback_and_unblock():
    r,s=Resource(),Signal()
    result=C.arm_kernel_limits(10,100,resource_api=r,signal_api=s,monotonic=lambda:1)
    assert r.cap==(10,10) and s.unblocked and result['default_action_alarm']
    assert s.timer==(99,0.)


@pytest.mark.parametrize('bad',['inherited_cpu','timer','handler','deadline'])
def test_existing_or_expired_constraints_never_overridden(bad):
    r,s=Resource(),Signal();deadline=100
    if bad=='inherited_cpu':r.cap=(2,2)
    if bad=='timer':s.timer=(30,0)
    if bad=='handler':s.handler=object()
    if bad=='deadline':deadline=0
    with pytest.raises(ValueError):C.arm_kernel_limits(10,deadline,resource_api=r,signal_api=s,monotonic=lambda:1)


def test_review_requires_external_controller_and_test_pins(tmp_path):
    with pytest.raises(ValueError,match='reviewed controller'):
        C.check_review(tmp_path,dict(reviewed_inputs=dict(C.FIXED)))


def test_changed_reviewed_source_refuses_before_execution(tmp_path):
    names=list(C.FIXED)+['scripts/recovery_collector_controller_v1.py','tests/test_recovery_collector_controller_v1.py']
    pins={}
    for name in names:
        p=tmp_path/name;p.parent.mkdir(exist_ok=True);p.write_text('fixture')
        pins[name]=hashlib.sha256(b'fixture').hexdigest()
    (tmp_path/names[0]).write_text('changed')
    with pytest.raises(ValueError,match='reviewed bytes differ'):C.check_review(tmp_path,dict(reviewed_inputs=pins))


@pytest.mark.parametrize('name',['src/rf_knots/__init__.py','research/506-durable-recovery-collector-worker-staged.md'])
def test_review_accepts_required_in_repo_source_and_protocol_roots(name):
    import recovery_collector_worker_v1 as W
    root=Path(C.__file__).parent.parent
    names=set(C.FIXED)|set(W.DEPENDENCIES)|{'scripts/recovery_collector_controller_v1.py',
        'tests/test_recovery_collector_controller_v1.py','scripts/v33_owned_process_v1.py',
        'tests/test_v33_owned_process_v1.py',name}
    pins={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in names}
    C.check_review(root,dict(reviewed_inputs=pins))


def test_owned_termination_never_signals_unknown_or_reaped_handle():
    class Child:
        def poll(self):return 7
        def wait(self,timeout):return 7
    class Owned:
        def verify(self):raise AssertionError('reaped must not be signalled')
    assert C.terminate_owned(Owned(),Child())==7


def test_owned_identity_failure_does_not_signal():
    class Child:
        def poll(self):return None
    class Owned:
        def verify(self):raise ValueError('changed identity')
    with pytest.raises(ValueError,match='identity'):C.terminate_owned(Owned(),Child())


@pytest.mark.parametrize('mode',['complete','exit7','bad_handshake','partial',
    'exit_during_verify','exit_during_children','exit_during_rss'])
def test_controller_end_to_end_journal_with_fake_owned_worker(tmp_path,monkeypatch,mode):
    import recovery_collector_worker_v1 as W
    import v33_owned_process_v1 as O
    monkeypatch.chdir(tmp_path);(tmp_path/'artifacts').mkdir()
    p=plan();p['arguments']['namespace']='artifacts/random-TRAIN-recovery-fixture'
    p['reviewed_inputs']=dict(W.DEPENDENCIES)
    monkeypatch.setattr(C,'check_review',lambda *unused:None)
    monkeypatch.setattr(C,'arm_kernel_limits',lambda *unused:None)
    monkeypatch.setattr(C.resource,'setrlimit',lambda *unused:None)
    monkeypatch.setattr(C.time,'sleep',lambda *unused:None)
    for k,v in dict(RF_KNOTS_COMPACT_V31='1',RF_KNOTS_COMPACT_WRITE='1',RF_KNOTS_COMPACT_ROOT=str(tmp_path)).items():
        monkeypatch.setenv(k,v)
    class Child:
        pid=12345
        def __init__(self,command,**kwargs):
            self.polls=0;self.fd=os.dup(kwargs['pass_fds'][0])
            request=json.loads((tmp_path/C.ATTEMPT/'PLAN.json').read_text())
            self.request=request
            body=dict(pid=self.pid,parent_pid=os.getpid(),request_sha256=command[-3],
                cpu=[p['worker_cpu']]*2,deadline=request['deadline'],alarm_remaining=100,
                descendants_forbidden=True)
            if mode=='bad_handshake':body['cpu']=[999,999]
            raw=json.dumps(body).encode()
            (tmp_path/C.ATTEMPT/'BOOTSTRAP.json').write_bytes(raw)
            os.write(kwargs['pass_fds'][1],(hashlib.sha256(raw).hexdigest()+'\n').encode())
        def poll(self):
            self.polls+=1
            if self.polls==1:return 7 if mode=='exit7' else None
            if mode.startswith('exit_during_') and self.polls==2:return None
            if mode=='complete' or mode.startswith('exit_during_'):
                assert os.read(self.fd,1)==b'1'
                body=dict(status='COMPLETED_FIXED_COLLECTION_NOT_SOURCE_HEALTH',fixed_windows=1,next_batch=1609)
                (Path(self.request['worker_control'])/'WORKER_COMPLETED.json').write_text(json.dumps(body))
            return 0
        def wait(self,timeout):return 0
    children=[]
    def launch(*args,**kwargs):
        value=Child(*args,**kwargs);children.append(value);return value
    class Owned:
        def __init__(self,*args,**kwargs):
            self.process=self;self.verifies=0
        def identity(self):return dict(pid=12345,started=1,command_sha256='fixture')
        def verify(self):
            self.verifies+=1
            if self.verifies==2 and mode=='exit_during_verify':raise ValueError('worker already exited')
        def children(self,recursive):
            if self.verifies==2 and mode=='exit_during_children':
                import psutil
                raise psutil.NoSuchProcess(12345)
            return []
        def memory_info(self):
            if self.verifies==2 and mode=='exit_during_rss':
                import psutil
                raise psutil.NoSuchProcess(12345)
            return type('Memory',(),dict(rss=10))()
        def kill(self):raise AssertionError('already reaped fixture not signalled')
    monkeypatch.setattr(C.subprocess,'Popen',launch);monkeypatch.setattr(O,'OwnedProcess',Owned)
    try:
        if mode=='complete' or mode.startswith('exit_during_'):
            result=C.execute(tmp_path,p)
            assert result['status']=='COMPLETED_BOUNDED_COLLECTION_NOT_LIVE_RECOVERY'
            assert not result['source_recovery_authorized']
            assert (tmp_path/C.ATTEMPT/'COMPLETED.json').exists()
        else:
            with pytest.raises((ValueError,FileNotFoundError)):C.execute(tmp_path,p)
            assert (tmp_path/C.ATTEMPT/'FAILED.json').exists()
            assert not (tmp_path/C.ATTEMPT/'COMPLETED.json').exists()
        assert (tmp_path/C.ATTEMPT/'STARTED.json').exists()
        with pytest.raises(FileExistsError):C.execute(tmp_path,p)
    finally:
        for child in children:os.close(child.fd)


@pytest.mark.skipif(os.environ.get('RF_RECOVERY_DISPOSABLE_OS_TEST')!='1',reason='explicit disposable OS opt-in')
def test_kernel_default_alarm_terminates_blocked_native_call(tmp_path):
    # Owned test child only. Default SIGALRM, not a Python callback: libc.sleep
    # does not need to return to Python before this process is terminated.
    code='''
import sys,time,ctypes
sys.path.insert(0,sys.argv[1])
from recovery_collector_controller_v1 import arm_kernel_limits
arm_kernel_limits(5,time.monotonic()+.4)
ctypes.CDLL(None).sleep(10)
raise RuntimeError('alarm failed')
'''
    child=subprocess.Popen([sys.executable,'-S','-c',code,str(Path(C.__file__).parent)],cwd=tmp_path)
    assert child.wait(timeout=3)==-signal.SIGALRM


@pytest.mark.skipif(os.environ.get('RF_RECOVERY_DISPOSABLE_OS_TEST')!='1',reason='explicit disposable OS opt-in')
def test_kernel_lifetime_cpu_limit_terminates_only_test_worker(tmp_path):
    code='''
import sys,time
sys.path.insert(0,sys.argv[1])
from recovery_collector_controller_v1 import arm_kernel_limits
arm_kernel_limits(1,time.monotonic()+10)
while True:pass
'''
    child=subprocess.Popen([sys.executable,'-S','-c',code,str(Path(C.__file__).parent)],cwd=tmp_path)
    assert child.wait(timeout=5) in (-signal.SIGKILL,-signal.SIGXCPU)


@pytest.mark.skipif(os.environ.get('RF_RECOVERY_DISPOSABLE_OS_TEST')!='1',reason='explicit disposable OS opt-in')
@pytest.mark.parametrize('acknowledge',[True,False])
def test_actual_bootstrap_handshake_blocks_payload_and_bounds_missing_parent_ack(tmp_path,acknowledge):
    # Entire fake repository is disposable; NO original RF payload/model/import.
    scripts=tmp_path/'scripts';scripts.mkdir()
    attempt=tmp_path/'attempt';attempt.mkdir()
    (tmp_path/'tests').mkdir()
    worker=scripts/'recovery_collector_worker_v1.py'
    worker.write_text('''
def run_payload(root,arguments,**kwargs):
    import os
    try:os.fork()
    except RuntimeError:pass
    else:raise AssertionError('descendant guard failed')
    (root/'PAYLOAD_CALLED').write_text('fixture only')
''')
    # Bootstrap imports only the frozen metadata backend, copied as a fixture.
    (scripts/'v33_cutover_artifacts_v1.py').write_bytes((Path(C.__file__).parent/'v33_cutover_artifacts_v1.py').read_bytes())
    test=tmp_path/'tests/test_recovery_collector_worker_v1.py';test.write_text('fixture')
    inputs={str(p.relative_to(tmp_path)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [worker,test]}
    deadline=time.monotonic()+2
    body=dict(root=str(tmp_path),parent_pid=os.getpid(),worker_cpu=5,deadline=deadline,
        attempt=str(attempt),reviewed_inputs=inputs,worker_inputs=list(inputs),arguments={},worker_control='unused')
    raw=json.dumps(body).encode();request=attempt/'PLAN.json';request.write_bytes(raw)
    read_fd,write_fd=os.pipe();ready_read,ready_write=os.pipe()
    env={k:v for k,v in os.environ.items() if not k.startswith('RF_KNOTS_COMPACT')}
    child=subprocess.Popen([sys.executable,'-S','-c',C.BOOTSTRAP,'5',str(deadline),str(tmp_path),str(request),
        hashlib.sha256(raw).hexdigest(),str(read_fd),str(ready_write)],cwd=tmp_path,pass_fds=(read_fd,ready_write),env=env)
    os.close(read_fd);os.close(ready_write)
    try:
        while not C.select.select([ready_read],[],[],0)[0] and child.poll() is None and time.monotonic()<deadline:
            time.sleep(.01)
        notice=os.read(ready_read,65)
        assert len(notice)==65 and notice[-1:]==b'\n'
        assert notice[:64].decode()==hashlib.sha256((attempt/'BOOTSTRAP.json').read_bytes()).hexdigest()
        assert (attempt/'BOOTSTRAP.json').exists()
        receipt=json.loads((attempt/'BOOTSTRAP.json').read_text())
        assert receipt['pid']==child.pid and receipt['cpu']==[5,5]
        assert not (tmp_path/'PAYLOAD_CALLED').exists()
        if acknowledge:
            os.write(write_fd,b'1')
            assert child.wait(timeout=3)==0 and (tmp_path/'PAYLOAD_CALLED').exists()
        else:
            assert child.wait(timeout=3)==-signal.SIGALRM
            assert not (tmp_path/'PAYLOAD_CALLED').exists()
    finally:
        os.close(write_fd);os.close(ready_read)


@pytest.mark.skipif(os.environ.get('RF_RECOVERY_DISPOSABLE_OS_TEST')!='1',reason='explicit disposable OS opt-in')
@pytest.mark.parametrize('failed_import',[False,True])
def test_outer_bootstrap_caps_and_permanent_attempt_precede_controller_import(tmp_path,failed_import):
    (tmp_path/'artifacts').mkdir();(tmp_path/'scripts').mkdir()
    stub=tmp_path/'scripts/recovery_collector_controller_v1.py'
    stub.write_text("raise RuntimeError('fixture import failure')" if failed_import else '''
def execute(root,plan,*,entry_deadline,entry_attempt):
    import resource,signal,os
    assert resource.getrlimit(resource.RLIMIT_CPU)==(10,10)
    assert signal.getsignal(signal.SIGALRM)==signal.SIG_DFL
    assert signal.getitimer(signal.ITIMER_REAL)[0]>0
    attempt=root/'artifacts/random-TRAIN-recovery-controller-v1'
    assert (attempt/'BOOTSTRAP_STARTED').exists()
    info=attempt.stat();assert entry_attempt==(info.st_dev,info.st_ino,os.getpid())
    (attempt/'FIXTURE_EXECUTE').write_text('not RF')
''')
    body=dict(arguments=dict(total_cpu=10),reviewed_inputs={str(stub.relative_to(tmp_path)):hashlib.sha256(stub.read_bytes()).hexdigest()})
    raw=json.dumps(body).encode();p=tmp_path/'protocol.json';p.write_bytes(raw)
    child=subprocess.Popen([sys.executable,'-S','-c',C.OUTER_BOOTSTRAP,'10',str(time.monotonic()+5),
        str(tmp_path),str(p),hashlib.sha256(raw).hexdigest()],cwd=tmp_path,stderr=subprocess.DEVNULL)
    assert (child.wait(timeout=7)!=0)==failed_import
    attempt=tmp_path/C.ATTEMPT
    assert (attempt/'BOOTSTRAP_STARTED').exists()
    assert (attempt/'FIXTURE_EXECUTE').exists()!=failed_import
