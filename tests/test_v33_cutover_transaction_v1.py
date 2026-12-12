import copy
from contextlib import contextmanager
import pytest
from v33_cutover_transaction_v1 import (
    REQUIRED_COMPONENTS,CutoverRefused,transaction,ready_components,same_owner,
)
from v33_risk_acceptance_v1 import validate,AUTHORITY_PATH,AUTHORITY_SHA,CPU004_SHA,LONG_SHA,FORMULA_PINS


def bundle():
    return dict(schema='v33-cutover-components-v1',formula_change=False,optimizer_reset=False,
        components={k:dict(verified=True,receipt=k+'.json',sha256='a'*64)
                    for k in REQUIRED_COMPONENTS})


def snapshot():
    return dict(owner=dict(pid=123,started='unique-start',command_sha256='a'*64),
        ref_sha256='b'*64,durable_step=3000000,live_step=3000003,
        health=dict(runtime_verified=True,supervisors=1,learners=1,replacement_learners=0,
            failure=False,supply_stopped=False,intake_stopped=False,collector_processes=0,
            intake_processes=0,random_status='ready_for_next_batch',random_next_batch=400,
            pending_random_views=32,pending_MAIN_paths=32,stable_free_samples_GiB=[20.,20.,20.],
            learner_elapsed_seconds=300.,stop_marker_exists=False,all_pins_verified=True))


class Fake:
    """In-memory ONLY; no signals/files/processes/model calls."""
    def __init__(self):
        self.events=[];self.initial=snapshot();self.current=copy.deepcopy(self.initial)
        self.snapshots=0;self.fail=None;self.paused=False
        self.source=dict(exit_code=0,status='requested_or_storage_stop',
            reason='authorized v33 cutover preserve frozen MAIN cursor',
            cursor_and_frozen_actors_preserved=True,completed_searches_repeated=0)
        self.parent=dict(step=3000005,latest_actual_full=True,learner_exit_code=0,
            supervisor_exit_code=0,stop_reason='user_stop_request',
            all_old_owned_workers_absent=True,finite_AdamW_states=71,
            RNG_EMA_origins_preserved=True,source_integrity_verified=True,
            checkpoint_sha256='c'*64)

    def event(self,name):
        self.events.append(name)
        if self.fail==name:raise RuntimeError(name)

    def verify_components(self,b):self.event('verify')

    @contextmanager
    def exclusive_transaction(self):
        self.event('lock')
        try:yield
        finally:self.event('unlock')

    def snapshot(self):
        self.snapshots+=1
        return copy.deepcopy(self.initial if self.snapshots==1 else self.current)

    def hold_owner(self,o):self.paused=True;self.event('hold')
    def owner_state(self,o):return dict(self.current['owner'],state='stopped')
    def resume_same_owner(self,o):
        self.event('resume');assert same_owner(o,self.initial['owner']);self.paused=False
    def journal(self,name,body):self.events.append('journal:'+name)
    def stop_MAIN_preserving_cursor(self):self.event('stop_MAIN');return self.source
    def request_root_then_learner_full_stop(self):self.event('root_then_leaf_STOP')
    def wait_learner_full_exit(self):
        self.event('wait_learner');return dict(exit_code=0,full_save_verified=True,final_step=3000005)
    def wait_owner_clean_exit(self,o):self.event('wait_owner')
    def validate_latest_parent(self):self.event('latest_parent');return self.parent
    def capture_and_pin_origin_once(self,p,s):
        self.event('origin_once');return dict(parent_sha256=p['checkpoint_sha256'])
    def freeze_technical_release(self,p,o,b):self.event('release');return p
    def native_commission_once(self,r):
        self.event('native');return dict(passed=True,from_parent_sha256=r['checkpoint_sha256'],
                                        accepted_native_updates_preserved=True)
    def start_continuous_and_verify_advance(self,p):
        self.event('continuous');return dict(verified_advancing=True)


def test_sequence_uses_latest_full_after_clean_exit_not_initial_snapshot():
    a=Fake();r=transaction(a,bundle())
    assert r['status']=='VERIFIED_V33_ACTIVE' and r['parent']['step']==3000005
    assert a.events.index('stop_MAIN')<a.events.index('root_then_leaf_STOP')
    assert a.events.index('wait_learner')<a.events.index('resume')<a.events.index('wait_owner')
    assert a.events.index('latest_parent')<a.events.index('origin_once')<a.events.index('native')
    assert a.events[-1]=='unlock' and not a.paused


def test_initial_pending_does_not_pause_or_stop():
    a=Fake();a.initial['health']['collector_processes']=1
    assert transaction(a,bundle())['status']=='PENDING_SAFE_WINDOW'
    assert 'hold' not in a.events and 'stop_MAIN' not in a.events


def test_collector_appearing_at_barrier_resumes_without_stop():
    a=Fake();a.current['health']['collector_processes']=1
    assert transaction(a,bundle())['status']=='PENDING_BARRIER_RECHECK'
    assert 'resume' in a.events and not a.paused and 'stop_MAIN' not in a.events


@pytest.mark.parametrize('field',['pid','started','command_sha256'])
def test_pid_reuse_or_command_change_refuses_stop(field):
    a=Fake();a.current['owner'][field]=124 if field=='pid' else 'changed'
    with pytest.raises(CutoverRefused):transaction(a,bundle())
    assert 'stop_MAIN' not in a.events and 'resume' in a.events


def test_REF_change_refuses_stop():
    a=Fake();a.current['ref_sha256']='d'*64
    with pytest.raises(CutoverRefused):transaction(a,bundle())
    assert 'stop_MAIN' not in a.events and not a.paused


def test_live_step_regression_at_barrier_refuses_stop():
    a=Fake();a.current['live_step']=3000002
    with pytest.raises(CutoverRefused):transaction(a,bundle())
    assert 'stop_MAIN' not in a.events and not a.paused


def test_latest_full_cannot_drop_updates_accepted_after_observation():
    a=Fake();a.parent['step']=3000004
    with pytest.raises(CutoverRefused):transaction(a,bundle())
    assert 'origin_once' not in a.events


def test_parent_cannot_be_replaced_by_unexpected_later_state():
    a=Fake();a.parent['step']=3000006
    with pytest.raises(CutoverRefused):transaction(a,bundle())
    assert 'origin_once' not in a.events


def test_failed_native_commission_never_starts_continuous():
    a=Fake();a.native_commission_once=lambda r:dict(passed=False)
    with pytest.raises(CutoverRefused):transaction(a,bundle())
    assert 'continuous' not in a.events


@pytest.mark.parametrize('event',['hold','stop_MAIN','root_then_leaf_STOP','wait_learner'])
def test_held_owner_thawed_on_partial_errors_no_native(event):
    a=Fake();a.fail=event
    with pytest.raises(RuntimeError):transaction(a,bundle())
    assert not a.paused and 'native' not in a.events
    assert 'journal:FAILED_PRESERVE_REVIEW' in a.events


@pytest.mark.parametrize('patch',[dict(exit_code=1),dict(status='partial_failure'),
    dict(reason='storage_gate'),dict(completed_searches_repeated=1),
    dict(cursor_and_frozen_actors_preserved=False)])
def test_partial_or_wrong_source_stop_preserved_no_leaf_stop(patch):
    a=Fake();a.source.update(patch)
    with pytest.raises(CutoverRefused):transaction(a,bundle())
    assert 'root_then_leaf_STOP' not in a.events and not a.paused


@pytest.mark.parametrize('patch',[dict(step=2999999),dict(finite_AdamW_states=70),
    dict(latest_actual_full=False),dict(learner_exit_code=1),dict(supervisor_exit_code=1),
    dict(all_old_owned_workers_absent=False),dict(RNG_EMA_origins_preserved=False),
    dict(source_integrity_verified=False)])
def test_no_origin_or_native_without_latest_full_proof(patch):
    a=Fake();a.parent.update(patch)
    with pytest.raises(CutoverRefused):transaction(a,bundle())
    assert 'origin_once' not in a.events and 'native' not in a.events


@pytest.mark.parametrize('component',sorted(REQUIRED_COMPONENTS))
def test_missing_integrated_component_never_pauses(component):
    a=Fake();b=bundle();del b['components'][component]
    with pytest.raises(CutoverRefused):transaction(a,b)
    assert not a.events


@pytest.mark.parametrize('key',['formula_change','optimizer_reset'])
def test_authority_does_not_allow_formula_or_reset_change(key):
    b=bundle();b[key]=True
    with pytest.raises(CutoverRefused):ready_components(b)


def risk_inputs():
    receipt=dict(schema='v33-human-risk-acceptance-v1',
        status='accepted_current_v33_preference_tradeoff',authority=AUTHORITY_PATH,
        authority_sha256=AUTHORITY_SHA,CPU004_sha256=CPU004_SHA,long_assessment_sha256=LONG_SHA,
        technical_release_created=False,native_launch_authorized=False)
    c=dict(status='failed_STAGED_TRAIN_retention_canary_v33',TRAIN_canary=dict(passed=False),
        AdamW_states=71,updates=8,exact_CPU_restore=True,teacher_frozen=True,
        teacher_RNG_neutral=True,no_live_writes=True,weights_saved=False,
        active_clock_modified=False,native_verified=False,cutover=False,D_origin_initialized=False,
        results=[dict(actual_MCTS_norm_share=.5,real_AdamW_steps_this_update=1,
            rollout_ownership_checked=True,aux_loss=0.,rehearsal_encoder_grad_norm=0.,
            F_loss=1.,positive_loss=1.,F_raw_full_norm=1.,MCTS_raw_full_norm=1.,balance_ema_f=1.,
            positive_sampling_source='retained' if i%2==0 else 'random') for i in range(8)])
    pins={AUTHORITY_PATH:AUTHORITY_SHA,**FORMULA_PINS}
    return receipt,c,pins


def test_accepted_risk_preserves_failed_canary_not_native_release():
    r,c,p=risk_inputs();before=copy.deepcopy(c)
    proof=validate(r,c,p)
    assert proof['canary_still_failed'] and not proof['native_launch_authorized']
    assert c==before


@pytest.mark.parametrize('key',['authority_sha256','CPU004_sha256','long_assessment_sha256'])
def test_wrong_authority_or_evidence_rejected(key):
    r,c,p=risk_inputs();r[key]='x'*64
    with pytest.raises(ValueError):validate(r,c,p)


def test_status_only_or_rewritten_pass_rejected():
    r,c,p=risk_inputs();c['TRAIN_canary']['passed']=True
    with pytest.raises(ValueError):validate(r,c,p)
    with pytest.raises(ValueError):validate(r,{},p)


@pytest.mark.parametrize('key',['exact_CPU_restore','teacher_frozen','teacher_RNG_neutral'])
def test_technical_failures_not_waived(key):
    r,c,p=risk_inputs();c[key]=False
    with pytest.raises(ValueError):validate(r,c,p)


@pytest.mark.parametrize('patch',[dict(actual_MCTS_norm_share=.6),dict(F_raw_full_norm=0.),
    dict(positive_loss=float('nan')),dict(rollout_ownership_checked=False),
    dict(real_AdamW_steps_this_update=2),dict(aux_loss=.1)])
def test_invalid_engineering_update_not_waived(patch):
    r,c,p=risk_inputs();c['results'][0].update(patch)
    with pytest.raises(ValueError):validate(r,c,p)


def test_formula_pin_must_remain_current_v33():
    r,c,p=risk_inputs();p[next(iter(FORMULA_PINS))]='x'*64
    with pytest.raises(ValueError):validate(r,c,p)
