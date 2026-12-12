"""Pure origin boundary fixtures; no actual ledger/model/process operations."""
from unittest.mock import Mock
import pytest
import v33_source_cutover_origin_v1 as O


def claims():
    from paired_learning_cd_gate_v1 import C_SHA
    return dict(candidate=dict(checkpoint='C.pt',checkpoint_sha256=C_SHA),
        parent=dict(checkpoint='LATEST.pt',checkpoint_sha256='a'*64,step=100,contract_sha256='c'*64),
        active=1000.,ledger=dict(before_episodes=2000),
        boundary=dict(first_new_MAIN_batch=10,first_new_MAIN_task=320,
            committed_MAIN_prefix=[],excluded_prestarted_MAIN_batches=[9]),source_sha='d'*64,
        saved=dict(step=100,metrics=dict(balance_origin_step=1645639,balance_ema_f=1.)),
        settings=dict(balance_origin_step=1645639,sampler_origin_step=351232),
        old_state=dict(status='STOPPED_LEARNER',exit_code=0,supply_stopped=True,main_intake_stopped=False),
        exits=dict(owner=0,learner=0,MAIN=0),source_review=dict(path='review',sha256='e'*64),binding_sha='f'*64)


def test_origin_preserves_old_failure_latestparent_and_excluded_wholebatch():
    source=claims();out=O.origin_payload(**source)
    assert out['parent']==source['parent']
    assert out['excluded_prestarted_MAIN_batches']==[9]
    assert out['source_transition']['old_supply_stopped'] is True
    assert out['source_transition']['route']=='direct_degraded_v30_to_v33'
    assert out['source_transition']['source_binding_sha256']=='f'*64


@pytest.mark.parametrize('change',[
    lambda c:c['old_state'].update(supply_stopped=False),
    lambda c:c['old_state'].update(status='DEGRADED_DATAFLOW'),
    lambda c:c['old_state'].update(exit_code=1),
    lambda c:c['exits'].update(MAIN=7),
    lambda c:c['exits'].update(learner=False),
    lambda c:c['saved'].update(step=99),
    lambda c:c['settings'].update(sampler_origin_step=0),
    lambda c:c['candidate'].update(checkpoint_sha256='x'*64),
])
def test_cannot_forge_clean_history_or_dropacceptedupdates(change):
    value=claims();change(value)
    with pytest.raises(ValueError):O.origin_payload(**value)


def test_actual_capture_refuses_liveworker_before_parent_or_source_calls(monkeypatch,tmp_path):
    import v33_source_cutover_adapter_v1 as adapter
    import paired_learning_cd_gate_v1 as ledger
    monkeypatch.setattr(adapter,'discover',lambda:dict(owner=[object()]))
    monkeypatch.setattr(ledger,'ORIGIN',tmp_path/'absent.json')
    obj=Mock()
    with pytest.raises(ValueError,match='workers'):O.capture_origin(obj,{}, {})
    obj.verify_source_review.assert_not_called()
