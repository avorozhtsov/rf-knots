"""Strict numerical/consumption check for the explicitly known492 failure only.

NOT old source health/ACTIVE, NOT replacement-source or cutover permission.
All original model/gradient/source-consumption checks remain unchanged.
"""
import time
import math
from pathlib import Path
from build_mcts_training_supervision import sha
from run_continuous_train_mcts_v1 import read
from balanced_new_mcts_f_v29 import mcts_weight,numerical_gate


def check():
    root=Path('artifacts/connected-learning-live-v30');state=read(root/'state.json')
    from inspect_source_recovery_v1 import INCIDENT_PINS
    assert state['status']=='DEGRADED_DATAFLOW' and state.get('supply_stopped') is True
    assert state.get('main_intake_stopped') is False and not (root/'failure.json').exists()
    for filename,digest in INCIDENT_PINS.items():
        assert sha(Path(filename))==digest,'historical source failure changed'
    # This proves current TRAINING only. It never reports old source health.
    # Replacement-source content/continuity is checked separately by the adapter.
    r=read(Path('artifacts/continuous-r2-current-training.json'));s=read(Path(r['spec']))
    assert sha(Path(r['spec']))==r['spec_sha256'] and s['version']=='connected-v30'
    initial=read(Path(read(root/'prepared.json')['spec']))
    assert s['balance_origin_step']==initial['balance_origin_step'],'warmup reset at bank handoff'
    out=Path(r['out']);m=read(out/'manifest.json');p=read(out/'progress.json')
    assert m['status']=='training' and time.time()-p['timestamp']<180
    assert type(p['timestamp']) in (int,float) and math.isfinite(p['timestamp'])
    assert 0<=time.time()-p['timestamp']<180,'future/stale numerical progress refused'
    assert p['pid']==state['learner_pid'] and state['spec']==r['spec']
    assert type(p['live_optimizer_steps']) is int and type(m['optimizer_steps']) is int
    assert p['live_optimizer_steps']>m['optimizer_steps'],'saved state alone is not live progress'
    live=p['live_optimizer_steps'];assert live>r['registered_step'],'awaiting real post-commissioning progress'
    metrics=p['metrics'];numerical_gate(metrics)
    assert metrics['balance_origin_step']==s['balance_origin_step']
    assert metrics['balance_update']==live-s['balance_origin_step']
    assert abs(metrics['actual_MCTS_norm_share']-mcts_weight(live-1,s['balance_origin_step']))<1e-6
    c=metrics['connected_consumption']
    assert c['retained']+c['random']==live-s['parent_step'] and abs(c['retained']-c['random'])<=1
    assert c['retained']==c['new_retained']>0 and c['random']==c['new_random']>0
    assert set(c['distinct_new_path_ids'])<=set(s['fresh_retained_ids'])|set(s['fresh_random_ids'])
    repair_consumed=set(c['distinct_new_path_ids'])&set(s['v30_introduced_random_ids'])
    assert repair_consumed,'new version random labels not yet observed in actual AdamW updates'
    for source,prefix in [('retained','positive'),('random','random_positive')]:
        key='consumed_'+('positive' if source=='retained' else 'random')+'_bank_sha256'
        assert metrics[key]==s[prefix+'_bank_sha256']
    assert read(Path('artifacts/continuous-r2-current-training.json'))==r,'REF changed during numerical check'
    return dict(status='VERIFIED_V30_UPDATES_WITH_HISTORICAL_SOURCE_FAILURE',LIVE=live,durable=m['optimizer_steps'],
        balance_origin_step=s['balance_origin_step'],actual_MCTS_share=metrics['actual_MCTS_norm_share'],
        target_MCTS_share=metrics['target_MCTS_norm_share'],F_norm=metrics['F_effective_full_norm'],
        MCTS_norm=metrics['MCTS_effective_full_norm'],extra_auxiliary=metrics['aux_loss'],
        extra_rehearsal=metrics['rehearsal_encoder_grad_norm'],
        counts={k:v for k,v in c.items() if k!='distinct_new_path_ids'},
        distinct_fresh_paths=len(c['distinct_new_path_ids']),
        distinct_v30_random_paths_consumed=len(repair_consumed),
        v30_random_path_ids=sorted(repair_consumed))


if __name__=='__main__':
    result=check();result.pop('v30_random_path_ids',None);print(result)
