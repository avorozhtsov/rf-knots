"""Mock/temp fixtures only; no RF processes, sources, signals or model calls."""
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import v33_source_cutover_adapter_v1 as A


@pytest.mark.parametrize('command,expected', [
    (['python','scripts/connected_learning_supervisor_v30.py'],'owner'),
    (['python','scripts/train_connected_learning_live_v30.py','--resume'],'learner'),
    (['python','scripts/run_continuous_train_mcts_v2.py'],'MAIN'),
    (['python','-S','-c','bootstrap','1725','/repo/scripts/collect_connected_learning_v33_source_v1.py'],'collector'),
    (['python','scripts/recovery_collector_worker_v1.py'],'collector'),
    (['python','scripts/run_recovery_collector_controller_v1.py'],'collector'),
    (['python','scripts/intake_fresh_main_v29a.py'],'intake'),
    (['python','scripts/connected_learning_supervisor_v33_source_v1.py'],'replacement'),
    (['python','scripts/unrelated.py'],None),
])
def test_role_including_bootstrap_script_argument(command,expected):
    assert A.role(command) == expected


def test_constructor_refuses_changed_original_preflight_before_parent_init(monkeypatch):
    parent = Mock()
    monkeypatch.setattr(A.original.Adapter,'__init__',parent)
    with pytest.raises(ValueError,match='original143'):
        A.Adapter('wrong','a'*64,'newreview','b'*64)
    parent.assert_not_called()


def review():
    from v33_source_binding_v1 import RESOURCES, SOURCE_CONTRACT
    inputs={name:'a'*64 for name in A.FILES | A.IMPLEMENTATION_FILES}
    binding=dict(status='reviewed_v33_replacement_source_binding',route=A.ROUTE,
        namespace=A.STREAM,first_batch=A.FIRST,recovery_ready_sha256=A.RECOVERY_READY_SHA,
        old_source_failure_preserved=True,inputs=inputs,
        resources=dict(RESOURCES),source_contract=dict(SOURCE_CONTRACT))
    return dict(status='passed_v33_source_bound_cutover_review_NOT_NATIVE',route=A.ROUTE,
        preflight_sha256=A.PREFLIGHT_SHA,tests_exit_code=0,native_launch_authorized=False,
        formula_changed=False,test_log='test.log',test_log_sha256='b'*64,
        independent_review='review.md',independent_review_sha256='c'*64,
        source_binding=binding,source_binding_sha256=A.canonical_sha(binding),inputs=dict(inputs))


@pytest.fixture
def reviewed(monkeypatch):
    import v33_source_binding_v1 as binding
    body=review();seen=[]
    class Reads:
        def __init__(self,*args):pass
        def read(self,name,expected=None,**kw):
            seen.append((name,expected,kw))
            return dict(body=body if name=='source-review.json' else None)
        def pins(self,pins):pass
        def finish(self):seen.append('finished')
    monkeypatch.setattr(A,'ReadSet',Reads)
    monkeypatch.setattr(binding,'require_external_closure',Mock())
    obj=object.__new__(A.Adapter)
    obj.source_review_path='source-review.json';obj.source_review_sha='d'*64
    return obj,body,seen


def test_external_review_log_document_and_closure_bound(reviewed):
    obj,body,seen=reviewed
    obj.verify_source_review()
    assert ('test.log','b'*64,dict(binary=True)) in seen
    assert ('review.md','c'*64,dict(binary=True)) in seen
    assert seen[-1]=='finished' and obj.source_binding==body['source_binding']
    obj.source_binding['inputs'].clear()
    assert body['source_binding']['inputs']


@pytest.mark.parametrize('change',[
    lambda b:b.update(route='clear_old_latch'),
    lambda b:b.update(tests_exit_code=1),
    lambda b:b.update(tests_exit_code=False),
    lambda b:b.update(native_launch_authorized=True),
    lambda b:b.update(formula_changed=True),
    lambda b:b.update(source_binding_sha256='0'*64),
    lambda b:b['source_binding'].update(old_source_failure_preserved=False),
    lambda b:b['inputs'].pop('scripts/v33_source_cutover_origin_v1.py'),
])
def test_source_review_refusal(reviewed,change):
    obj,body,_=reviewed
    change(body)
    with pytest.raises(ValueError):obj.verify_source_review()


@pytest.fixture
def snapshot(monkeypatch):
    import check_v30_historical_source_cutover_v1 as numerical
    import recovery_collection_context_v2 as locator
    import v33_source_binding_v1 as binding
    import connected_learning_supervisor_v30 as old
    ref=dict(spec='spec.json',spec_sha256='a'*64,out='old-out')
    settings=dict(version='connected-v30',random_positive_bank='old-bank',
        random_positive_bank_sha256='o'*64,positive_bank='old-main',random_positive_audit='old-audit')
    state=dict(spec='spec.json',status='DEGRADED_DATAFLOW',supply_stopped=True,
               main_intake_stopped=False,learner_pid=2,latest_main_ready='main-READY')
    class Reads:
        def __init__(self,*a):pass
        def read(self,name,expected=None,**kw):
            return dict(body=ref if name==str(A.original.REF) else settings if name=='spec.json'
                        else dict(bank='new-main') if name=='main-READY' else {},sha256='r'*64)
        def absent(self,*a):return True
        def finish(self):pass
    def owned(pid,command):
        obj=Mock();obj.parent=1;obj.started=0;obj.command=command
        obj.process.pid=pid
        obj.identity.return_value=dict(pid=pid,started=0,command_sha256=str(pid)*64)
        return obj
    listing=dict(owner=[owned(1,['owner'])],learner=[owned(2,['trainer','spec.json','--resume'])],
                 MAIN=[owned(3,['main'])],collector=[],intake=[],replacement=[])
    proof=dict(status='VERIFIED_COMPLETED_COLLECTION_NOT_INSTALLED',source_cursor=1621,windows=[{}]*4)
    replacement=dict(audit='new-audit')
    def read(path):
        if str(path)==str(A.original.RANDOM/'READY.json'):
            return dict(bank='old-bank',manifest_sha256='o'*64)
        return dict(normalized_views=148 if str(path)=='new-audit' else 100)
    monkeypatch.setattr(A,'ReadSet',Reads)
    monkeypatch.setattr(A,'discover',lambda:listing)
    monkeypatch.setattr(locator,'sample',lambda root:dict(fields=copy.deepcopy(state)))
    monkeypatch.setattr(binding,'bind_recovery',lambda:dict(ready=replacement,proof=proof))
    monkeypatch.setattr(old,'checked_ready',lambda path:dict(bank='new-main'))
    monkeypatch.setattr(old,'fresh_main_ids',lambda bank:set(range(40)) if bank=='new-main' else set())
    monkeypatch.setattr(numerical,'check',lambda:dict(status='VERIFIED_V30_UPDATES_WITH_HISTORICAL_SOURCE_FAILURE',LIVE=101,durable=100))
    monkeypatch.setattr(A.original,'read',read)
    monkeypatch.setattr(A.original,'pin_checks',lambda:None)
    monkeypatch.setattr(A.time,'time',lambda:900)
    clock=[10.]
    monkeypatch.setattr(A.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(A.shutil,'disk_usage',lambda root:SimpleNamespace(free=20*2**30))
    obj=object.__new__(A.Adapter)
    obj.verify_source_review=Mock();obj.sample_times=[];obj.free_samples=[]
    return obj,state,listing,clock,proof


def test_honest_historical_failure_and_replacement_separate(snapshot):
    obj,_,_,_,_=snapshot
    value=obj.snapshot()['health']
    assert value['old_supply_stopped'] is True and value['old_source_status']=='DEGRADED_DATAFLOW'
    assert value['pending_random_views']==48 and value['pending_MAIN_paths']==40
    assert 'runtime_verified' not in value and value['replacement_source_contract_verified']


def test_disk_samples_are_spaced_even_after_started_barrier(snapshot):
    obj,_,_,clock,_=snapshot
    for t in (10.,15.,20.,20.1):
        clock[0]=t;obj.snapshot()
    assert obj.sample_times==[10.,15.,20.] and obj.free_samples==[20,20,20]


@pytest.mark.parametrize('change',[
    lambda s,l,p:s.update(status='VERIFIED_ACTIVE'),
    lambda s,l,p:s.update(supply_stopped=False),
    lambda s,l,p:s.update(main_intake_stopped=True),
    lambda s,l,p:s.update(learner_pid=999),
    lambda s,l,p:l['owner'].append(l['owner'][0]),
    lambda s,l,p:l['learner'][0].command.remove('--resume'),
    lambda s,l,p:p.update(windows=[{}]*3),
])
def test_snapshot_refuses_unknown_or_incomplete_route(snapshot,change):
    obj,state,listing,_,proof=snapshot
    change(state,listing,proof)
    with pytest.raises(ValueError):obj.snapshot()


def test_freeze_uses_source_wrapper_return_and_pins_prepared(tmp_path,monkeypatch):
    import connected_learning_supervisor_v33_source_v1 as wrapper
    import v33_source_binding_v1 as binding
    import v33_release_contract_v1 as release
    monkeypatch.chdir(tmp_path);(tmp_path/'artifacts').mkdir()
    native=Mock()
    native.cpu_check.return_value=Path('cpu/report.json')
    native.prepare.return_value=Path('new-spec.json')
    monkeypatch.setattr(wrapper,'install',Mock(return_value=native))
    monkeypatch.setattr(binding,'initialize_stream',Mock())
    monkeypatch.setattr(A.original,'launch_headroom',lambda:None)
    monkeypatch.setattr(A.original,'sha',lambda path:'a'*64)
    monkeypatch.setattr(release,'accepted_risk',lambda:({},{}))
    published=[]
    obj=object.__new__(A.Adapter)
    obj.verify_components=Mock();obj.verify_source_review=Mock()
    obj.source_binding=dict(inputs={});obj.source_binding_sha='b'*64
    obj.source_review=dict(inputs={},test_log='test.log',test_log_sha256='l'*64,
        independent_review='review.md',independent_review_sha256='d'*64)
    obj.source_review_path='source-review';obj.source_review_sha='s'*64
    obj.preflight=dict(inputs={},registry_settings={});obj.preflight_path='original-preflight';obj.preflight_sha='p'*64
    obj.parent_checkpoint='LATEST-final.pt';obj.frozen_main_ready='frozen-main';obj.frozen_main_ready_sha='m'*64
    verification=Mock();monkeypatch.setattr(A,'ReadSet',lambda _:verification)
    def publish(path,body):
        published.append((str(path),copy.deepcopy(body)))
        return 'b'*64 if str(path)==A.BINDING else 'c'*64
    monkeypatch.setattr(A.original,'publish',publish)
    answer=obj.freeze_technical_release(dict(checkpoint_sha256='parent'),dict(path='origin',sha256='originsha'),{})
    assert binding.initialize_stream.call_args.args==(obj.source_binding,'b'*64)
    native.cpu_check.assert_called_once_with(Path('frozen-main'),Path(A.STREAM)/'READY.json',Path(A.ROOT)/'round-000-CPU')
    prepared=dict(published)[A.ROOT+'/prepared.json']
    assert prepared['source_binding_sha256']=='b'*64 and answer['spec']=='new-spec.json'
    released=dict(published)[str(A.original.TRANSACTION/'release.json')]
    assert released['inputs'][A.BINDING]=='b'*64 and released['inputs']['source-review']=='s'*64
    assert released['inputs']['LATEST-final.pt']=='parent'
    assert released['inputs']['original-preflight']=='p'*64
    assert released['inputs']['test.log']=='l'*64
    assert wrapper.install.call_count==1
    native.install.assert_called_once()
    assert released['rollout_teacher']=='LATEST-final.pt' and released['historical_retention_canary_passed'] is False


@pytest.fixture
def native_fixture(tmp_path,monkeypatch):
    import v33_release_contract_v1 as release
    import balanced_rollout_preferences_v33 as balanced
    monkeypatch.setattr(A,'ROOT',str(tmp_path))
    monkeypatch.setattr(A.original,'REPO',tmp_path)
    monkeypatch.setattr(A.original,'launch_headroom',lambda:None)
    monkeypatch.setattr(A.original,'sha',lambda path:'a'*64)
    owned=Mock();owned.process.pid=42
    owner_identity=dict(pid=42,started=1,command_sha256='o'*64)
    owned.identity.return_value=owner_identity
    monkeypatch.setattr(A.original,'OwnedProcess',Mock(return_value=owned))
    monkeypatch.setattr(A.psutil,'Process',lambda pid:Mock(cmdline=lambda:['python','new-source-supervisor']))
    process=Mock(pid=42);process.poll.return_value=None
    obj=object.__new__(A.Adapter)
    obj.source_native=Mock();obj.source_native.loop.spawn.return_value=process
    obj.ref=dict(spec='OLD.json')
    obj.source_binding_sha='a'*64
    (tmp_path/'state.json').write_text('{}')
    out=tmp_path/'out';out.mkdir();(out/'commissioning-audit.json').write_text('{}')
    settings=dict(out=str(out),parent_step=100,bank_sha256='b'*64,
        rollout_teacher_sha256='parent',rollout_ownership_registry_sha256='g'*64,D_origin_sha256='d'*64)
    expected=dict(out=str(out),spec='spec.json',spec_sha256='a'*64,registered_step=102,
                  bank_manifest_sha256='b'*64)
    state=dict(status='LAUNCHED_AWAITING_PROGRESS',round=0,spec='spec.json',pid=42,
               learner_pid=43,supply_stopped=False,main_intake_stopped=False)
    obj.fixture_ref=expected;obj.fixture_state=state;obj.expected_fixture_ref=expected;obj.audit_reads=[]
    obj.manifest_samples=[];obj.readset_reads=[];obj.manifest_phase='training';obj.manifest_stop_reason='smoke_complete'
    child=Mock();child.parent=42;child.process.pid=43
    child.command=['python','scripts/train_connected_learning_live_v33a.py','--spec','spec.json','--resume']
    main=Mock();main.parent=42
    obj.fixture_listing=dict(owner=[],learner=[],MAIN=[main],collector=[],intake=[],replacement=[owned,child])
    monkeypatch.setattr(A,'discover',lambda:obj.fixture_listing)
    proof=dict(status='passed_native_V33_commissioning',parent_sha256='parent',spec_sha256='a'*64,
        updates=2,AdamW_states=71,accepted_native_updates_preserved=True,D_origin_sha256='d'*64,
        checkpoint=dict(file='step-102.pt',step=102,sha256='a'*64),
        metrics=dict(connected_consumption=dict(retained=1,random=1,new_retained=1,new_random=1),
                     rollout_teacher_sha256='parent',rollout_ownership_registry_sha256='g'*64))
    def read(path):
        name=str(path)
        if name=='spec.json':return settings
        if name==str(A.original.REF):return obj.fixture_ref
        if name==str(tmp_path/'state.json'):return obj.fixture_state
        if name==str(tmp_path/'prepared.json'):
            return dict(spec='spec.json',source_binding_sha256='a'*64)
        if name==str(out/'manifest.json'):
            obj.manifest_samples.append(obj.manifest_phase)
            return dict(status=obj.manifest_phase,optimizer_steps=102,stop_reason=obj.manifest_stop_reason,
                checkpoints=[proof['checkpoint']],contract=dict(inputs={'spec.json':'a'*64}))
        assert obj.fixture_ref==expected, 'audit must not be read before atomic REF'
        obj.audit_reads.append(name)
        return proof
    monkeypatch.setattr(A.original,'read',read)
    monkeypatch.setattr(release,'validate',Mock())
    monkeypatch.setattr(balanced,'numerical_gate',Mock())
    class Reads:
        def __init__(self,*a):pass
        def read(self,*a):
            obj.readset_reads.append(a)
            return dict(body=dict(status='training',checkpoints=[proof['checkpoint']],
                                 contract=dict(inputs={'spec.json':'a'*64})))
        def pins(self,pins):assert pins=={'spec.json':'a'*64}
        def finish(self):pass
    monkeypatch.setattr(A,'ReadSet',Reads)
    clock=[10.];obj.fixture_clock=clock
    monkeypatch.setattr(A.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(A.time,'sleep',lambda seconds:clock.__setitem__(0,clock[0]+seconds))
    return obj,proof,tmp_path


def test_only_source_bound_supervisor_owns_native_start(native_fixture):
    obj,_,root=native_fixture
    result=obj.native_commission_once(dict(spec='spec.json',parent_sha256='parent'))
    obj.source_native.loop.spawn.assert_called_once_with([
        'scripts/connected_learning_supervisor_v33_source_v1.py','--start'],root/'supervisor.log')
    assert result==dict(passed=True,from_parent_sha256='parent',accepted_native_updates_preserved=True)


@pytest.mark.parametrize('field,value',[
    ('status','passed_old_native'),('parent_sha256','old-parent'),('spec_sha256','wrong'),
    ('updates',1),('AdamW_states',70),('accepted_native_updates_preserved',False),
])
def test_native_rejects_incomplete_orchangedproof(native_fixture,field,value):
    obj,proof,_=native_fixture;proof[field]=value
    with pytest.raises(ValueError,match='proof differs'):
        obj.native_commission_once(dict(spec='spec.json',parent_sha256='parent'))


def test_audit_exists_but_oldREF_then_commissioning_publication_is_bounded(native_fixture,monkeypatch):
    obj,_,_=native_fixture
    complete=dict(obj.fixture_state)
    obj.fixture_state=dict(status='COMMISSIONING',round=0,spec='spec.json',pid=42)
    obj.fixture_ref=obj.ref
    waits=[]
    def sleep(seconds):
        waits.append(seconds);obj.fixture_clock[0]+=seconds
        if len(waits)==1:
            assert not obj.audit_reads  # Existing audit path could still be partial.
            obj.fixture_ref=obj.expected_fixture_ref
        else:
            assert not obj.manifest_samples and not obj.readset_reads
            obj.fixture_state=complete
    monkeypatch.setattr(A.time,'sleep',sleep)
    result=obj.native_commission_once(dict(spec='spec.json',parent_sha256='parent'))
    assert result['passed'] and waits==[2,2] and len(obj.audit_reads)==2


def test_checkpointed_resume_startup_waits_before_strict_training_readset(native_fixture,monkeypatch):
    obj,_,_=native_fixture
    obj.manifest_phase='checkpointed'
    waits=[]
    def sleep(seconds):
        waits.append(seconds);obj.fixture_clock[0]+=seconds
        assert obj.manifest_samples==['checkpointed'] and not obj.readset_reads
        obj.manifest_phase='training'
    monkeypatch.setattr(A.time,'sleep',sleep)
    assert obj.native_commission_once(dict(spec='spec.json',parent_sha256='parent'))['passed']
    assert waits==[2] and obj.manifest_samples==['checkpointed','training']
    assert len(obj.readset_reads)==1


@pytest.mark.parametrize('phase,reason',[('failed','smoke_complete'),('checkpointed','storage_gate'),
                                       ('checkpointed','user_stop_request')])
def test_only_exact_checkpointed_startup_can_wait(native_fixture,phase,reason):
    obj,_,_=native_fixture;obj.manifest_phase=phase;obj.manifest_stop_reason=reason
    with pytest.raises(ValueError):
        obj.native_commission_once(dict(spec='spec.json',parent_sha256='parent'))
    assert not obj.readset_reads


@pytest.mark.parametrize('failure_stage',['read','pins','finish'])
def test_strict_training_readset_errors_are_never_retried(native_fixture,monkeypatch,failure_stage):
    obj,_,_=native_fixture
    original=A.ReadSet
    error=ValueError('strict training input raced')
    class Refusing(original):
        pass
    def refuse(*args):raise error
    monkeypatch.setattr(Refusing,failure_stage,refuse)
    monkeypatch.setattr(A,'ReadSet',Refusing)
    sleep=Mock();monkeypatch.setattr(A.time,'sleep',sleep)
    with pytest.raises(ValueError) as caught:
        obj.native_commission_once(dict(spec='spec.json',parent_sha256='parent'))
    assert caught.value is error
    sleep.assert_not_called()


def test_initial_absentstate_then_commissioning_then_REF_and_continuous(native_fixture,monkeypatch):
    obj,_,root=native_fixture
    (root/'state.json').unlink()
    full_state=dict(obj.fixture_state);full_listing=obj.fixture_listing
    obj.fixture_ref=obj.ref
    obj.fixture_listing={k:[] for k in full_listing}
    obj.fixture_listing['replacement']=[full_listing['replacement'][0]]
    waits=[]
    def sleep(seconds):
        waits.append(seconds);obj.fixture_clock[0]+=seconds
        if len(waits)==1:
            assert not obj.audit_reads
            (root/'state.json').write_text('{}')
            obj.fixture_state=dict(status='COMMISSIONING',round=0,spec='spec.json',pid=42)
        elif len(waits)==2:
            assert not obj.audit_reads
            obj.fixture_ref=obj.expected_fixture_ref
            obj.fixture_listing=full_listing
        else:obj.fixture_state=full_state
    monkeypatch.setattr(A.time,'sleep',sleep)
    assert obj.native_commission_once(dict(spec='spec.json',parent_sha256='parent'))['passed']
    assert waits==[2,2,2]


@pytest.mark.parametrize('fault',['wrongREF','duplicateowner','childbeforestate','deadline'])
def test_prestate_boundaries_are_not_generic_pending(native_fixture,fault):
    obj,_,root=native_fixture
    (root/'state.json').unlink();obj.fixture_ref=obj.ref
    original=obj.fixture_listing
    obj.fixture_listing={k:[] for k in original}
    obj.fixture_listing['replacement']=[original['replacement'][0]]
    if fault=='wrongREF':obj.fixture_ref=dict(spec='unexpected')
    elif fault=='duplicateowner':obj.fixture_listing['replacement'].append(original['replacement'][0])
    elif fault=='childbeforestate':obj.fixture_listing['replacement'].append(original['replacement'][1])
    else:
        # The wait must terminate at180s even while the native owner is alive.
        pass
    with pytest.raises(ValueError,match='pre-state'):
        obj.native_commission_once(dict(spec='spec.json',parent_sha256='parent'))


@pytest.mark.parametrize('fault',['unknownREF','sourcefailure','duplicatelearner','foreignchild','duplicatecollector','bothsources'])
def test_native_publication_unknown_states_are_not_pending(native_fixture,fault):
    obj,_,_=native_fixture
    if fault=='unknownREF':obj.fixture_ref=dict(spec='UNEXPECTED.json')
    elif fault=='sourcefailure':obj.fixture_state['supply_stopped']=True
    elif fault=='duplicatelearner':obj.fixture_listing['replacement'].append(obj.fixture_listing['replacement'][-1])
    elif fault=='foreignchild':obj.fixture_listing['replacement'][-1].parent=999
    else:
        source=Mock();source.parent=42
        obj.fixture_listing['collector']=[source]
        if fault=='duplicatecollector':obj.fixture_listing['collector'].append(source)
        else:obj.fixture_listing['intake']=[source]
    with pytest.raises(ValueError):obj.native_commission_once(dict(spec='spec.json',parent_sha256='parent'))


def test_continuous_pin_error_is_never_generic_pending(tmp_path,monkeypatch):
    import check_connected_runtime_v33 as runtime
    import v33_release_contract_v1 as release
    obj=object.__new__(A.Adapter);obj.source_binding_sha='s'*64
    obj.native=Mock();obj.native.poll.return_value=None;obj.native_owned=Mock()
    monkeypatch.setattr(A,'ROOT',str(tmp_path))
    def read(path):
        name=str(path)
        if name.endswith('state.json'):
            return dict(status='VERIFIED_ACTIVE',supply_stopped=False,main_intake_stopped=False)
        if name==str(A.original.REF):return dict(spec='native-spec')
        if name.endswith('prepared.json'):return dict(source_binding_sha256='s'*64)
        return {}
    monkeypatch.setattr(A.original,'read',read)
    monkeypatch.setattr(A.original,'sha',lambda path:'s'*64)
    monkeypatch.setattr(release,'validate',Mock())
    original_error=ValueError('native contract pin changed')
    monkeypatch.setattr(runtime,'check',Mock(side_effect=original_error))
    sleep=Mock();monkeypatch.setattr(A.time,'sleep',sleep)
    monkeypatch.setattr(A.time,'monotonic',lambda:10.)
    with pytest.raises(ValueError) as caught:obj.start_continuous_and_verify_advance({})
    assert caught.value is original_error
    sleep.assert_not_called()
