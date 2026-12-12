"""Read-only native V33 release, current-input, consumption and progress proof."""
import time
from pathlib import Path

def successor_progress_proof(state,progress,counts):
    if (progress.get('pid')!=state.get('learner_pid') or not state.get('learner_pid')
        or min(counts.get(k,0) for k in ('retained','random','new_retained','new_random'))<=1):
        raise ValueError('awaiting BOTH new post-recovery source draws and actual learner minute')


def check():
    from build_mcts_training_supervision import sha
    from run_continuous_train_mcts_v1 import read
    from balanced_rollout_preferences_v33 import numerical_gate
    from learning_pipeline_v28 import pins_ok
    from v33_release_contract_v1 import validate
    root = Path('artifacts/connected-learning-live-v33-prefix-v1')
    state = read(root/'state.json')
    if (state['status'] != 'VERIFIED_ACTIVE' or (root/'failure.json').exists()
            or state.get('supply_stopped') or state.get('main_intake_stopped')
            or state.get('pending_READY_age_seconds', 0) > 7200):
        raise ValueError('V33 supervisor/source not verified active')
    refpath = Path('artifacts/continuous-r2-current-training.json')
    ref = read(refpath);s = read(Path(ref['spec']))
    if sha(Path(ref['spec'])) != ref['spec_sha256']:
        raise ValueError('authoritative native spec changed')
    validate(s)
    out = Path(ref['out']);m = read(out/'manifest.json');p = read(out/'progress.json')
    pins_ok(m['contract']['inputs'])
    if (m['status'] != 'training' or time.time()-p['timestamp'] > 180
            or p['live_optimizer_steps'] <= max(ref['registered_step'], m['optimizer_steps'])):
        raise ValueError('awaiting advancing native V33 minute')
    metrics = p['metrics'];numerical_gate(metrics)
    c = metrics['connected_consumption'];live = p['live_optimizer_steps']
    successor_progress_proof(state,p,c)
    if (c['retained']+c['random'] != live-s['parent_step']
            or abs(c['retained']-c['random']) > 1
            or c['retained'] != c['new_retained'] or c['random'] != c['new_random']
            or min(c['retained'], c['random']) <= 0
            or metrics['balance_origin_step'] != 1645639
            or metrics['balance_update'] != live-1645639):
        raise ValueError('V33 absolute phase/fresh source accounting differs')
    if not set(c['distinct_new_path_ids']) <= set(s['fresh_retained_ids'])|set(s['fresh_random_ids']):
        raise ValueError('unapproved source path consumed')
    for key in ['rollout_teacher_sha256', 'rollout_ownership_registry_sha256']:
        if metrics[key] != s[key]:
            raise ValueError('V33 teacher/ownership identity changed')
    for key, prefix in [('consumed_positive_bank_sha256', 'positive'),
                        ('consumed_random_bank_sha256', 'random_positive')]:
        if metrics[key] != s[prefix+'_bank_sha256']:
            raise ValueError('consumed bank differs')
    if read(refpath) != ref:
        raise ValueError('concurrent handoff; repeat read-only check')
    from v33_source_cutover_adapter_v1 import discover
    actual=discover()
    owners=[v for v in actual['replacement'] if v.process.pid==state['pid']]
    learners=[v for v in actual['replacement'] if v.process.pid==state['learner_pid']]
    if (actual['owner'] or actual['learner'] or len(owners)!=1 or len(learners)!=1
        or learners[0].parent!=state['pid'] or len(actual['MAIN'])!=1
        or actual['MAIN'][0].parent!=state['pid']
        or not any(Path(a).name=='connected_learning_supervisor_v33_owner_repair_v1.py' for a in owners[0].command)
        or not any(Path(a).name=='train_connected_learning_live_v33a.py' for a in learners[0].command)):
        raise ValueError('actual recovery owner/continuous/MAIN ownership differs')
    source=source_proof(root,state,actual)
    return dict(status='VERIFIED_V33_ACTIVE', source=source, LIVE=live, durable=m['optimizer_steps'],
        source_counts={k: c[k] for k in ['retained', 'random', 'new_retained', 'new_random']},
        actual_MCTS_share=metrics['actual_MCTS_norm_share'],
        frozen_teacher_sha256=s['rollout_teacher_sha256'], D_origin_sha256=s['D_origin_sha256'],
        accepted_preference_regression_risk=True, historical_canary_passed=False)



def source_proof(root,state,actual):
    """New source must be actually owned collecting or have a committed window.

    Initial copied READY and an empty source manifest alone cannot prove recovery.
    No writes, process signals, model or independent source execution.
    """
    from build_mcts_training_supervision import sha
    from run_continuous_train_mcts_v1 import read
    from v33_phase_evidence_v3 import require
    import v33_prefix_source_binding_v1 as binding
    prepared=read(root/'prepared.json')
    require(sha(root/'source-binding.json')==prepared['source_binding_sha256'],'source binding changed')
    body=read(root/'source-binding.json')
    binding.validate_source_contract(body);binding.require_external_closure(body['inputs'])
    manifest=read(Path(binding.STREAM)/'manifest.json')
    require(manifest['status'] in ('collecting','collecting_window','ready_for_next_batch'),'source failed/partial review required')
    if manifest['status']=='ready_for_next_batch':
        binding.complete_cursor(binding.FIRST,manifest['next_batch'],manifest['completed'])
        require(bool(manifest['completed']),'copied initial READY is not recovered source proof')
        start=manifest['next_batch']-4
        receipt=read(Path(binding.STREAM)/f'control-{start:06d}/COMPLETED.json')
        exit_receipt=read(root/f'source-exit-{start:06d}.json')
        require(receipt['first_batch']==start and receipt['last_batch']==start+3
            and receipt['status']=='COMPLETED_V33_SOURCE_WINDOW'
            and type(exit_receipt['actual_exit_code']) is int
            and exit_receipt['actual_exit_code']==0
            and exit_receipt['first_batch']==start
            and exit_receipt['source_manifest_sha256']==sha(Path(binding.STREAM)/'manifest.json')
            and exit_receipt['status']=='REAPED_COMPLETED_SOURCE_WINDOW','actual source commit/exit required')
        return dict(phase='COMMITTED_WINDOW',next_batch=manifest['next_batch'],new_window_passed=True)
    pid=state.get('collector_pid')
    workers=[p for p in actual['collector'] if p.process.pid==pid]
    require(len(workers)==1 and workers[0].parent==state['pid'],'actual owned prefix collector required')
    command=workers[0].command
    target=str(Path.cwd()/'scripts/collect_connected_learning_v33_prefix_v1.py')
    require(target in command and '--binding' in command and
        command[command.index('--binding')+1]==str(root/'source-binding.json')
        and '--binding-sha256' in command and
        command[command.index('--binding-sha256')+1]==prepared['source_binding_sha256'],
        'dedicated preimport source bootstrap/contract command differs')
    return dict(phase='OWNED_COLLECTING',next_batch=manifest['next_batch'],new_window_passed=False)

if __name__=='__main__':
    print(check())
