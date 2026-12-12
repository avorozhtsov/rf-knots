"""Concrete worker journal/loop with fake collector/context; NO RF work."""
from contextlib import contextmanager
import json
import hashlib
import sys
from types import SimpleNamespace

import pytest
import recovery_collector_worker_v1 as W


@pytest.fixture
def setup(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path/'artifacts').mkdir()
    (tmp_path/'scripts').mkdir(); (tmp_path/'tests').mkdir()
    for path in ['scripts/recovery_collector_worker_v1.py','tests/test_recovery_collector_worker_v1.py']:
        (tmp_path/path).write_text('fixture code only')
    control=tmp_path/'artifacts/random-TRAIN-recovery-control-fixture';control.mkdir()
    arguments=dict(namespace='artifacts/random-TRAIN-recovery-fixture',registry='registry',registry_sha='g',windows=1,total_cpu=7200)
    report=dict(status='BOUND_INITIAL_RECOVERY_SOURCE_NOT_EXECUTION',namespace=arguments['namespace'],
        source_cursor=1605,search_version='verified_reduction_search_v28',stop_on_first_failed_window=True,
        windows=[dict(first_batch=1605,last_batch=1608)])
    import recovery_source_binding_v1 as B
    binding=dict(report=report, inputs={B.REF:'r','immutable':'h'})
    import v33_phase_evidence_v3 as E
    class Reads:
        def __init__(self,root): pass
        def pins(self,value): pass
        def absent(self,path): return not (tmp_path/path).exists()
        def read(self,*args): return dict(body=dict(bank='old-bank',audit='old-audit'))
        def finish(self): pass
    monkeypatch.setattr(E,'ReadSet',Reads)
    events=[]; fault=SimpleNamespace(window=None,exception=None,commit=False)
    class Context:
        def __init__(self,root,namespace,registry,registry_sha,count):
            self.next_batch=1605;self.poisoned=False;self.pins={};self.context=dict(known=set())
            self.last_boundary=dict(runtime_verified=False)
        def before_generation(self,batch): events.append(('context',batch))
        def commit_completed_window(self):
            events.append(('commit',self.next_batch))
            if fault.commit: raise ValueError('failed yield')
    @contextmanager
    def installed(context):
        def collect(namespace,parent,audit,count):
            events.append(('collect',context.next_batch))
            assert count==4
            if fault.window==context.next_batch: raise fault.exception
            for _ in range(4):
                context.before_generation(context.next_batch)
                events.append(('generate',context.next_batch)); context.next_batch+=1
        try: yield SimpleNamespace(collect=collect)
        finally: events.append(('restored',True))
    monkeypatch.setitem(sys.modules,'recovery_collection_context_v2',SimpleNamespace(BatchContext=Context,installed=installed))
    limit=dict(status='INSTALLED_PROCESS_CPU_LIMIT_NOT_RECOVERY',pid=W.os.getpid(),parent_pid=W.os.getppid(),
               soft_cpu_seconds=6000,hard_cpu_seconds=6000)
    import resource
    monkeypatch.setattr(resource,'getrlimit',lambda kind:(6000,6000))
    monkeypatch.setattr(W.sys,'argv',[str(tmp_path/'scripts/recovery_collector_worker_v1.py')])
    reviewed={name:hashlib.sha256((tmp_path/name).read_bytes()).hexdigest() for name in W.WORKER_INPUTS}
    def run(): return W.collect_bound(tmp_path,arguments,binding,control=control,limit=limit,reviewed_inputs=reviewed)
    return arguments,binding,control,events,fault,run


@pytest.mark.parametrize('windows',[1,2,3,4])
def test_exact_fixed_schedule_and_durable_context_before_every_generation(setup,windows):
    args,binding,control,events,_,run=setup
    args['windows']=windows
    binding['report']['windows']=[dict(first_batch=1605+4*i,last_batch=1608+4*i) for i in range(windows)]
    result=run()
    assert result['next_batch']==1605+4*windows and not result['runtime_verified']
    assert not result['source_recovery_authorized'] and not result['total_limits_enforced']
    assert len([v for v in events if v[0]=='generate'])==4*windows
    assert (control/'STARTED.json').is_file() and (control/'WORKER_COMPLETED.json').is_file()
    for batch in range(1605,1605+4*windows):
        evidence=json.loads((control/f'context-{batch:06d}.json').read_text())
        assert 'artifacts/continuous-r2-current-training.json' not in evidence['inputs']
        assert all(evidence['inputs'][name]==expected for name,expected in W.DEPENDENCIES.items())
        assert events.index(('context',batch))<events.index(('generate',batch))
    with pytest.raises(ValueError): run()


def test_first_collection_failure_stops_and_preserves_original(setup):
    args,binding,control,events,fault,run=setup
    args['windows']=2;binding['report']['windows'].append(dict(first_batch=1609,last_batch=1612))
    original=RuntimeError('original search exception');fault.window=1605;fault.exception=original
    with pytest.raises(RuntimeError) as caught:run()
    assert caught.value is original and ('collect',1609) not in events
    assert (control/'WORKER_FAILED.json').is_file() and not (control/'WORKER_COMPLETED.json').exists()
    assert events[-1]==('restored',True)


def test_yield_failure_never_advances_window(setup):
    _,_,control,events,fault,run=setup;fault.commit=True
    with pytest.raises(ValueError,match='failed yield'):run()
    assert not (control/'WORKER_COMPLETED.json').exists() and ('commit',1609) in events


def test_context_storage_failure_refuses_before_generation(setup,monkeypatch):
    _,_,control,events,_,run=setup
    from v33_cutover_artifacts_v1 import MetadataDirectory
    original=MetadataDirectory.publish_once
    def fail(self,name,body):
        if name.startswith('context-'):raise OSError('context fsync failure')
        return original(self,name,body)
    monkeypatch.setattr(MetadataDirectory,'publish_once',fail)
    with pytest.raises(OSError,match='context fsync'):run()
    assert not [v for v in events if v[0]=='generate']
    assert (control/'WORKER_FAILED.json').is_file()


@pytest.mark.parametrize('field,value',[('source_cursor',1601),('search_version','other'),
    ('stop_on_first_failed_window',False),('status','ready')])
def test_binding_mismatch_refuses_before_started(setup,field,value):
    _,binding,control,_,_,run=setup;binding['report'][field]=value
    with pytest.raises(ValueError):run()
    assert not (control/'STARTED.json').exists()


def test_actual_cpu_cap_mismatch_refuses_before_any_output(setup,monkeypatch):
    _,_,control,_,_,run=setup
    import resource
    monkeypatch.setattr(resource,'getrlimit',lambda kind:(-1,-1))
    with pytest.raises(ValueError,match='cap/parent'):run()
    assert not list(control.iterdir())


def test_wrong_worker_argv_refuses_before_any_output(setup,monkeypatch):
    _,_,control,_,_,run=setup
    monkeypatch.setattr(W.sys,'argv',['scripts/train_connected_learning_live_v30.py'])
    with pytest.raises(ValueError,match='dedicated worker'):run()
    assert not list(control.iterdir())


def test_missing_external_reviewed_hashes_refuses_before_started(setup,monkeypatch):
    _,_,control,_,_,run=setup
    monkeypatch.setattr(W,'WORKER_INPUTS',W.WORKER_INPUTS|{'unexpected'})
    with pytest.raises(ValueError,match='externally reviewed'):run()
    assert not list(control.iterdir())


def test_original_exception_survives_failure_receipt_storage_error(setup,monkeypatch):
    _,_,control,_,fault,run=setup
    from v33_cutover_artifacts_v1 import MetadataDirectory
    original=RuntimeError('preserve me');fault.window=1605;fault.exception=original
    publish=MetadataDirectory.publish_once
    def fail(self,name,body):
        if name=='WORKER_FAILED.json':raise OSError('receipt storage failed')
        return publish(self,name,body)
    monkeypatch.setattr(MetadataDirectory,'publish_once',fail)
    with pytest.raises(RuntimeError) as caught:run()
    assert caught.value is original and (control/'STARTED.json').is_file()
    assert not (control/'WORKER_COMPLETED.json').exists()
