import copy
import time
from pathlib import Path

import pytest

import check_v30_historical_source_cutover_v1 as c
from inspect_source_recovery_v1 import INCIDENT_PINS


@pytest.fixture
def numerical(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    parent=3589731;live=parent+4
    ref=dict(spec='artifacts/spec.json',spec_sha256='a'*64,out='artifacts/old',registered_step=parent+2)
    settings=dict(version='connected-v30',balance_origin_step=1645639,parent_step=parent,
        fresh_retained_ids=['main'],fresh_random_ids=['random'],v30_introduced_random_ids=['random'],
        positive_bank_sha256='main-bank',random_positive_bank_sha256='random-bank')
    metrics=dict(balance_origin_step=1645639,balance_update=live-1645639,
        actual_MCTS_norm_share=.5,target_MCTS_norm_share=.5,F_effective_full_norm=.1,
        MCTS_effective_full_norm=.1,aux_loss=0,rehearsal_encoder_grad_norm=0,
        consumed_positive_bank_sha256='main-bank',consumed_random_bank_sha256='random-bank',
        connected_consumption=dict(retained=2,random=2,new_retained=2,new_random=2,
                                   distinct_new_path_ids=['main','random']))
    rows={'artifacts/connected-learning-live-v30/state.json':dict(status='DEGRADED_DATAFLOW',
          supply_stopped=True,main_intake_stopped=False,learner_pid=123,spec=ref['spec']),
          'artifacts/connected-learning-live-v30/prepared.json':dict(spec=ref['spec']),
          'artifacts/continuous-r2-current-training.json':ref,ref['spec']:settings,
          'artifacts/old/manifest.json':dict(status='training',optimizer_steps=parent+2),
          'artifacts/old/progress.json':dict(pid=123,timestamp=time.time()-1,
              live_optimizer_steps=live,metrics=metrics)}
    monkeypatch.setattr(c,'read',lambda path:copy.deepcopy(rows[str(path)]))
    monkeypatch.setattr(c,'sha',lambda path:INCIDENT_PINS.get(str(path),'a'*64))
    monkeypatch.setattr(c,'numerical_gate',lambda metrics:None)
    monkeypatch.setattr(c,'mcts_weight',lambda *args:.5)
    return rows


def test_honest_training_not_old_source_active(numerical):
    result=c.check()
    assert result['status']=='VERIFIED_V30_UPDATES_WITH_HISTORICAL_SOURCE_FAILURE'
    assert 'source_recovery_authorized' not in result and result['LIVE']>result['durable']


@pytest.mark.parametrize('change',['cleared_failure','main_stopped','future','stale','wrong_pid',
    'saved_only','unknown_bank','nonfresh','unapproved_label','extra_updates','wrong_phase'])
def test_strict_numerical_and_historical_boundary(numerical,change):
    state=numerical['artifacts/connected-learning-live-v30/state.json']
    p=numerical['artifacts/old/progress.json'];metrics=p['metrics']
    if change=='cleared_failure':state['supply_stopped']=False
    elif change=='main_stopped':state['main_intake_stopped']=True
    elif change=='future':p['timestamp']=time.time()+60
    elif change=='stale':p['timestamp']=time.time()-181
    elif change=='wrong_pid':p['pid']=124
    elif change=='saved_only':p['live_optimizer_steps']=numerical['artifacts/old/manifest.json']['optimizer_steps']
    elif change=='unknown_bank':metrics['consumed_random_bank_sha256']='unknown'
    elif change=='nonfresh':metrics['connected_consumption']['new_random']=1
    elif change=='unapproved_label':metrics['connected_consumption']['distinct_new_path_ids'].append('heldout')
    elif change=='extra_updates':metrics['connected_consumption']['retained']=3
    else:metrics['balance_update']-=1
    with pytest.raises(AssertionError):c.check()


def test_incident_pin_drift_cannot_be_waived(numerical,monkeypatch):
    monkeypatch.setattr(c,'sha',lambda path:'0'*64)
    with pytest.raises(AssertionError,match='historical'):c.check()
