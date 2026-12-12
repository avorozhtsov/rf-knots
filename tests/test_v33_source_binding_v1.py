from pathlib import Path
import hashlib
import json

import pytest

import v33_source_binding_v1 as v


def test_initial_future_cursor():
    v.complete_cursor(1621,1621,[])


def test_completed_windows_relative_to_origin_not_mod_four_zero():
    entries = [dict(first_batch=1621,last_batch=1624,bank_sha256='a'*64),
               dict(first_batch=1625,last_batch=1628,bank_sha256='b'*64)]
    v.complete_cursor(1621,1629,entries)


@pytest.mark.parametrize('next_batch', [True,1620,1622,1624,1626])
def test_partial_cursor_refuses(next_batch):
    with pytest.raises(Exception): v.complete_cursor(1621,next_batch,[])


def test_missing_history():
    with pytest.raises(Exception): v.complete_cursor(1621,1625,[])


@pytest.mark.parametrize('first,last', [(1622,1625),(1621,1623),(1605,1608)])
def test_gap_or_reused_recovery_window(first,last):
    with pytest.raises(Exception):
        v.complete_cursor(1621,1625,[dict(first_batch=first,last_batch=last,bank_sha256='a'*64)])


def test_all_rosters_even_failed_or_partial(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    for i in range(1621,1624):
        p=Path(v.STREAM)/f'batch-{i:06d}/supply.json'
        p.parent.mkdir(parents=True)
        p.write_text('{}')
    assert len(v.roster_paths(v.STREAM,1621,1624)) == 3
    p.unlink()
    with pytest.raises(Exception): v.roster_paths(v.STREAM,1621,1624)


def test_refuses_future_roster(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    p=Path(v.STREAM)/'batch-001622/supply.json'
    p.parent.mkdir(parents=True);p.write_text('{}')
    with pytest.raises(Exception): v.roster_paths(v.STREAM,1621,1621)


@pytest.fixture
def external(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    def put(name,body):
        p=Path(name);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(body))
        return hashlib.sha256(p.read_bytes()).hexdigest()
    pins={name:put(name,dict(fixture=True)) for name in v.IMPLEMENTATION_FILES}
    helpers=('scripts/recovery_collection_context_v1.py','tests/test_recovery_collection_context_v1.py',
             'scripts/frozen_source_context_v1.py')
    legacy={name:put(name,dict(frozen_helper=True)) for name in helpers}
    pins.update(legacy)
    digest=put(v.RECOVERY_PROTOCOL,dict(reviewed_inputs=legacy))
    monkeypatch.setattr(v,'RECOVERY_PROTOCOL_SHA',digest)
    pins[v.RECOVERY_PROTOCOL]=digest
    body=dict(status='reviewed_v33_replacement_source_binding',
        route='direct_degraded_v30_to_v33',namespace=v.STREAM,first_batch=1621,
        recovery_ready_sha256=v.RECOVERY_READY_SHA,old_source_failure_preserved=True,inputs=pins,
        resources=dict(v.RESOURCES),source_contract=dict(v.SOURCE_CONTRACT))
    ready=dict(bank='fixture-bank',audit='fixture-audit',manifest_sha256='a'*64,
               audit_sha256='b'*64,optimizer_connected=False)
    monkeypatch.setattr(v,'bind_recovery',lambda:dict(ready=ready))
    return body,ready,helpers


def test_full_external_helper_closure(external):
    body,_,_=external
    v.require_external_closure(body['inputs'])


@pytest.mark.parametrize('change',['missing','altered_digest','altered_bytes'])
def test_installer_must_be_externally_pinned_before_import(external,change):
    body,_,helpers=external
    helper=helpers[0]
    if change=='missing':del body['inputs'][helper]
    elif change=='altered_digest':body['inputs'][helper]='0'*64
    else:Path(helper).write_text('changed installer')
    with pytest.raises(Exception):v.require_external_closure(body['inputs'])


def encoded_sha(body):
    raw=(json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    return hashlib.sha256(raw).hexdigest()


def test_one_shot_separate_namespace_never_mutates_old_failure(external):
    body,ready,_=external
    old=Path('artifacts/random-TRAIN-stream-v30/manifest.json')
    old.parent.mkdir();old.write_text('immutable FAILED fixture')
    name=v.initialize_stream(body,encoded_sha(body))
    assert json.loads(Path(name).read_text())==ready
    manifest=json.loads(Path(v.STREAM+'/manifest.json').read_text())
    assert manifest['next_batch']==1621 and manifest['completed']==[]
    assert old.read_text()=='immutable FAILED fixture'
    with pytest.raises(Exception):v.initialize_stream(body,encoded_sha(body))


def test_initialization_partial_is_permanent(external,monkeypatch):
    from v33_cutover_artifacts_v1 import MetadataDirectory
    body,_,_=external
    original=MetadataDirectory.publish_once
    def fail(self,name,value):
        if name=='READY.json':raise OSError('injected publication failure')
        return original(self,name,value)
    monkeypatch.setattr(MetadataDirectory,'publish_once',fail)
    with pytest.raises(OSError):v.initialize_stream(body,encoded_sha(body))
    assert Path(v.STREAM+'/STARTED.json').exists() and Path(v.STREAM+'/FAILED.json').exists()
    with pytest.raises(Exception):v.initialize_stream(body,encoded_sha(body))
