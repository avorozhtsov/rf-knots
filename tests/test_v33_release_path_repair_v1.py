import ast
import copy
from pathlib import Path
import pytest
from v33_release_path_repair_v1 import (canonical_inputs,validate_failure_stage,
    PARENT,PARENT_SHA,ORIGIN,ORIGIN_SHA,Adapter)

def test_repository_absolute_and_relative_same_target_merge(tmp_path):
    relative='scripts/a.py';absolute=str(tmp_path/relative)
    result=canonical_inputs(tmp_path,{absolute:'a'*64},{relative:'a'*64,'scripts/b.py':'b'*64})
    assert result=={relative:'a'*64,'scripts/b.py':'b'*64}

@pytest.mark.parametrize('other',[{'scripts/a.py':'b'*64},{'../outside.py':'a'*64},
    {'/outside/a.py':'a'*64}])
def test_conflicts_and_outside_never_hidden(tmp_path,other):
    with pytest.raises(ValueError):canonical_inputs(tmp_path,{str(tmp_path/'scripts/a.py'):'a'*64},other)

def stage():
    failed=dict(sequence=3,event='FAILED_PRESERVE_REVIEW',details=dict(
        error="EvidenceRefused('invalid input path')",stop_requested=True))
    clean=dict(sequence=2,event='old_clean_full_stop',details=dict(step=3615523,checkpoint=PARENT,
        checkpoint_sha256=PARENT_SHA,learner_exit_code=0,supervisor_exit_code=0,finite_AdamW_states=71,
        all_old_owned_workers_absent=True,RNG_EMA_origins_preserved=True,source_integrity_verified=True))
    source=dict(status='ready_for_next_batch',next_batch=1621,completed=[])
    origin=dict(status='captured_cutover_NOT_NATIVE_RELEASE',parent=dict(checkpoint=PARENT,step=3615523,
        checkpoint_sha256=PARENT_SHA),source_transition=dict(actual_exit_codes=dict(owner=0,learner=0,MAIN=0)))
    settings=dict(D_origin=ORIGIN,D_origin_sha256=ORIGIN_SHA,rollout_teacher=PARENT,rollout_teacher_sha256=PARENT_SHA)
    return [failed,clean,source,origin,settings]

def test_only_exact_stopped_boundary_is_repairable():validate_failure_stage(*stage())

@pytest.mark.parametrize('index,key,value',[(0,'event','other'),(0,'sequence',4),
    (2,'next_batch',1625),(2,'completed',[{}]),(2,'status','failed'),(3,'status','native_done'),
    (4,'D_origin_sha256','bad'),(4,'rollout_teacher_sha256','bad')])
def test_existing_advanced_or_partial_phase_refused(index,key,value):
    values=stage();values[index][key]=value
    with pytest.raises(ValueError):validate_failure_stage(*values)

def test_no_old_effects_and_native_method_only_path_canonicalization_changed():
    code=Path('scripts/execute_v33_release_path_repair_v1.py').read_text()
    calls={n.func.attr for n in ast.walk(ast.parse(code)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
    assert not calls & {'cpu_check','initialize_stream','capture_and_pin_origin_once','transaction',
        'request_root_then_learner_full_stop','stop_MAIN_preserving_cursor','hold_owner'}
    import inspect
    from v33_source_cutover_adapter_v1 import Adapter as Old
    import textwrap
    old=inspect.getsource(Old.native_commission_once).replace(
        "reads.pins(manifest['contract']['inputs']); reads.finish()",
        "reads.pins(canonical_inputs(original.REPO,manifest['contract']['inputs'])); reads.finish()")
    assert ast.dump(ast.parse(textwrap.dedent(old)),include_attributes=False)==ast.dump(
        ast.parse(textwrap.dedent(inspect.getsource(Adapter.native_commission_once))),include_attributes=False)

@pytest.mark.parametrize('commit',[False,True])
def test_continuation_reuses_stage_and_never_repeats_old_operations(tmp_path,monkeypatch,commit):
    import json,hashlib
    from unittest.mock import Mock
    import v33_release_path_repair_v1 as R
    import v33_cutover_adapter_v1 as O
    from execute_v33_release_path_repair_v1 import continue_once
    monkeypatch.chdir(tmp_path);monkeypatch.setattr(O,'REPO',tmp_path)
    monkeypatch.setattr(O,'REF',Path('REF.json'));monkeypatch.setattr(O,'launch_headroom',lambda:None)
    monkeypatch.setattr(R,'REPAIR','repair');monkeypatch.setattr(R,'discover',lambda:{'owner':[]})
    def write(name,body):
        data=(json.dumps(body) if isinstance(body,dict) else body).encode();(tmp_path/name).write_bytes(data)
        return hashlib.sha256(data).hexdigest()
    code_sha=write('code.py','pass\n');plan=dict(code_inputs={'code.py':code_sha})
    plan_sha=write('plan.json',plan);review_sha=write('review.txt','independent fixture review')
    write('REF.json',{'old':True});before=(tmp_path/'REF.json').read_bytes()
    a=Mock();a.ref={'old':True};a.validate_stopped_stage.return_value={'actual':'fixture only'}
    a.publish_existing_release.return_value={'spec':'fixture-spec'}
    a.native_commission_once.return_value=dict(passed=True,from_parent_sha256=R.PARENT_SHA,
        accepted_native_updates_preserved=True)
    a.start_continuous_and_verify_advance.return_value=dict(verified_advancing=True,LIVE=3615526)
    answer=continue_once(a,plan,'plan.json',plan_sha,'review.txt',review_sha,commit)
    a.validate_stopped_stage.assert_called_once_with(plan)
    for name in ('cpu_check','initialize_stream','capture_and_pin_origin_once','stop_MAIN_preserving_cursor'):
        getattr(a,name).assert_not_called()
    if commit:
        assert answer['status']=='VERIFIED_V33_ACTIVE' and (tmp_path/'repair/COMPLETED.json').exists()
        with pytest.raises(FileExistsError):continue_once(a,plan,'plan.json',plan_sha,'review.txt',review_sha,True)
    else:
        assert answer['status']=='VERIFIED_EXISTING_STOPPED_STAGE_NOT_NATIVE'
        a.native_commission_once.assert_not_called();assert not (tmp_path/'repair').exists()
    assert (tmp_path/'REF.json').read_bytes()==before
