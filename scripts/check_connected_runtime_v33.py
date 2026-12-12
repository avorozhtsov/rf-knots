"""Read-only native V33 release, current-input, consumption and progress proof."""
import time
from pathlib import Path


def check():
    from build_mcts_training_supervision import sha
    from run_continuous_train_mcts_v1 import read
    from balanced_rollout_preferences_v33 import numerical_gate
    from learning_pipeline_v28 import pins_ok
    from v33_release_contract_v1 import validate
    root = Path('artifacts/connected-learning-live-v33')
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
    return dict(status='VERIFIED_V33_ACTIVE', LIVE=live, durable=m['optimizer_steps'],
        source_counts={k: c[k] for k in ['retained', 'random', 'new_retained', 'new_random']},
        actual_MCTS_share=metrics['actual_MCTS_norm_share'],
        frozen_teacher_sha256=s['rollout_teacher_sha256'], D_origin_sha256=s['D_origin_sha256'],
        accepted_preference_regression_risk=True, historical_canary_passed=False)


if __name__ == '__main__':
    print(check())
