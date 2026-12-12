"""Fake strict adapter/transaction tests, never RF controls."""
from unittest.mock import Mock
import pytest
import execute_v33_source_cutover_v1 as D


def test_competing_new_or_legacy_driver_refused_not_self():
    D.no_other_driver([(1,['python','scripts/execute_v33_source_cutover_v1.py'])],1)
    for name in ('execute_v33_cutover_v2.py','rehearse_v33_observer_v5.py','wait_v33_cutover_window_v1.py'):
        with pytest.raises(ValueError,match='competing'):
            D.no_other_driver([(2,['python','scripts/'+name])],1)


def test_execute_environment_cannot_defer_writer_refusal_until_after_STOP():
    from pathlib import Path
    valid=dict(RF_KNOTS_COMPACT_ROOT='/repo',RF_KNOTS_COMPACT_V31='1',RF_KNOTS_COMPACT_WRITE='1')
    D.writer_environment(Path('/repo'),valid)
    for key in valid:
        bad=dict(valid);bad[key]='wrong'
        with pytest.raises(ValueError,match='before any STOP'):D.writer_environment(Path('/repo'),bad)


def health():
    return dict(old_runtime_status='VERIFIED_V30_UPDATES_WITH_HISTORICAL_SOURCE_FAILURE',
        old_source_status='DEGRADED_DATAFLOW',old_supply_stopped=True,old_incident_pins_verified=True,
        replacement_data_status='VERIFIED_COMPLETED_COLLECTION_NOT_INSTALLED',replacement_source_contract_verified=True,
        supervisors=1,learners=1,replacement_learners=0,failure=False,intake_stopped=False,
        collector_processes=0,intake_processes=0,random_next_batch=1621,random_status='ready_for_next_batch',
        pending_random_views=48,pending_MAIN_paths=40,stable_free_samples_GiB=[20]*3,
        learner_elapsed_seconds=900,stop_marker_exists=False,all_pins_verified=True)


@pytest.mark.parametrize('commit',[False,True])
def test_strict_spaced_route_never_swaps_adapter(commit,monkeypatch):
    import v33_replacement_cutover_transaction_v2 as core
    adapter=Mock();adapter.snapshot.return_value=dict(health=health())
    transaction=Mock(return_value=dict(status='fake transaction only'))
    monkeypatch.setattr(core,'transaction',transaction)
    sleep=Mock();components=D.bundle('preflight','a'*64)
    answer=D.execute(adapter,components,commit=commit,sleep=sleep)
    assert adapter.snapshot.call_count==3 and sleep.call_args_list==[((5,),),((5,),)]
    if commit:transaction.assert_called_once_with(adapter,components)
    else:
        transaction.assert_not_called()
        assert answer['stop_requested'] is False


@pytest.mark.parametrize('field,value', [('pending_MAIN_paths',-1),('collector_processes',1),
    ('old_supply_stopped',False),('replacement_source_contract_verified',False)])
def test_guardholds_never_starttransaction(monkeypatch,field,value):
    import v33_replacement_cutover_transaction_v2 as core
    h=health();h[field]=value
    adapter=Mock();adapter.snapshot.return_value=dict(health=h)
    transaction=Mock();monkeypatch.setattr(core,'transaction',transaction)
    answer=D.execute(adapter,{},commit=True,sleep=lambda _:None)
    assert answer['holds'] and not answer['stop_requested']
    transaction.assert_not_called()


@pytest.mark.parametrize('error',[AssertionError('handoff'),ValueError('pin'),FileNotFoundError('minute')])
def test_unknown_orhandoff_failure_is_not_swallowed_pending(error,monkeypatch):
    import v33_replacement_cutover_transaction_v2 as core
    adapter=Mock();adapter.snapshot.side_effect=error
    transaction=Mock();monkeypatch.setattr(core,'transaction',transaction)
    with pytest.raises(type(error)) as caught:D.execute(adapter,{},commit=True,sleep=lambda _:None)
    assert caught.value is error and adapter.snapshot.call_count==1
    transaction.assert_not_called()
