from types import SimpleNamespace
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import pytest

import collect_connected_learning_v33_source_v1 as c


@pytest.mark.parametrize('out,parent,batches', [
    ('artifacts/random-TRAIN-recovery-v1-staged','x',4),
    ('artifacts/random-TRAIN-stream-v30','x',4),
    ('artifacts/random-TRAIN-stream-v33','artifacts/random-TRAIN-stream-v33/READY.json',3)])
def test_no_old_namespace_or_schedule(out,parent,batches,tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(Exception):
        c.run(SimpleNamespace(out=out,parent_ready=parent,batches=batches,
                              binding='absent',binding_sha256='0'*64))
    assert list(tmp_path.iterdir()) == []


def test_missing_review_cannot_create_attempt(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(Exception):
        c.run(SimpleNamespace(out='artifacts/random-TRAIN-stream-v33',
            parent_ready='artifacts/random-TRAIN-stream-v33/READY.json',batches=4,
            binding='missing',binding_sha256='0'*64))
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def wired(tmp_path,monkeypatch):
    """Actual temporary journal/files; fake geometry/model/collector only."""
    import v33_source_binding_v1 as b
    import recovery_collection_context_v1 as contexts
    monkeypatch.chdir(tmp_path)
    def put(name,body):
        p=Path(name);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(body,sort_keys=True))
        return hashlib.sha256(p.read_bytes()).hexdigest()
    pins={name:put(name,dict(fixture=True)) for name in b.IMPLEMENTATION_FILES}
    helper='scripts/recovery_collection_context_v1.py'
    pins[helper]=put(helper,dict(frozen_installer_fixture=True))
    protocol_sha=put(b.RECOVERY_PROTOCOL,dict(reviewed_inputs={helper:pins[helper]}))
    monkeypatch.setattr(b,'RECOVERY_PROTOCOL_SHA',protocol_sha)
    pins[b.RECOVERY_PROTOCOL]=protocol_sha
    contract=dict(status='reviewed_v33_replacement_source_binding',namespace=b.STREAM,
                  first_batch=1621,recovery_ready_sha256=b.RECOVERY_READY_SHA,inputs=pins,
                  route='direct_degraded_v30_to_v33',old_source_failure_preserved=True,
                  resources=dict(b.RESOURCES),source_contract=dict(b.SOURCE_CONTRACT))
    digest=put('artifacts/fixture-contract.json',contract)
    manifest=dict(status='ready_for_next_batch',next_batch=1621,completed=[],
                  current_bank='fixture-bank',current_audit='fixture-audit')
    put(b.STREAM+'/manifest.json',manifest)
    put(b.STREAM+'/READY.json',dict(bank='fixture-bank',audit='fixture-audit'))
    bootstrap=tmp_path/b.STREAM/'bootstrap-001621'
    bootstrap.mkdir();(bootstrap/'BOOTSTRAP_STARTED').write_text('fixture only')
    monkeypatch.setenv('RF_V33_SOURCE_BOOTSTRAP',str(bootstrap))
    monkeypatch.setenv('RF_V33_SOURCE_DEADLINE',str(time.monotonic()+3600))
    monkeypatch.setattr(c.resource,'getrlimit',lambda _: (1725,1725))
    monkeypatch.setattr(c.signal,'getsignal',lambda _: c.signal.SIG_DFL)
    monkeypatch.setattr(c.signal,'getitimer',lambda _: (3500,0))
    monkeypatch.setattr(c.signal,'pthread_sigmask',lambda *args:set())
    monkeypatch.setattr(sys,'argv',['collect_connected_learning_v33_source_v1.py'])
    generated=[];active=[]
    def fresh(batch):
        return dict(context=dict(groups=set(),protected=set(),known=set()),inputs={},boundary={})
    monkeypatch.setattr(b,'refresh_generation',fresh)
    def generator(out,batch,prior):
        generated.append(batch)
        result=dict(status='completed',rows=[])
        put(str(out)+'/supply.json',result)
        return result
    def collect(namespace,parent,audit,count):
        assert count==4
        for batch in range(1621,1625):
            active[0].generate(generator,namespace/f'batch-{batch:06d}',batch,[])
        manifest.update(status='ready_for_next_batch',next_batch=1625,
            completed=[dict(first_batch=1621,last_batch=1624,bank_sha256='a'*64)])
        put(b.STREAM+'/manifest.json',manifest)
        put(b.STREAM+'/window-001621-001624/yield-audit.json',dict(passed=True))
    pipeline=SimpleNamespace(read=lambda p:json.loads(Path(p).read_text()),collect=collect)
    @contextmanager
    def installed(context):
        active.append(context)
        yield pipeline
    monkeypatch.setattr(contexts,'installed',installed)
    monkeypatch.setitem(sys.modules,'learning_pipeline_v30',pipeline)
    monkeypatch.setitem(sys.modules,'collect_connected_learning_v28b',SimpleNamespace())
    monkeypatch.setitem(sys.modules,'collect_connected_learning_v30',SimpleNamespace(rosters=lambda:[]))
    monkeypatch.setitem(sys.modules,'eligible_positive_bank_v28a',SimpleNamespace())
    args=SimpleNamespace(out=b.STREAM,parent_ready=b.STREAM+'/READY.json',batches=4,
                         binding='artifacts/fixture-contract.json',binding_sha256=digest)
    return args,generated,b


def test_positive_full_worker_wiring(wired):
    args,generated,b=wired
    c.run(args)
    assert generated==[1621,1622,1623,1624]
    control=Path(b.STREAM)/'control-001621'
    assert (control/'COMPLETED.json').is_file()
    assert not (control/'FAILED.json').exists()
    assert len(list(control.glob('context-*.json')))==4


def test_refresh_failure_is_permanent_no_second_generation(wired,monkeypatch):
    args,generated,b=wired
    def fail(batch):raise ValueError('fixture REF boundary changed')
    monkeypatch.setattr(b,'refresh_generation',fail)
    with pytest.raises(ValueError,match='REF boundary'):c.run(args)
    control=Path(b.STREAM)/'control-001621'
    assert generated==[] and (control/'FAILED.json').is_file()
    assert not (control/'COMPLETED.json').exists()
    with pytest.raises(FileExistsError):c.run(args)
