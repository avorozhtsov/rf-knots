import copy
import pytest
from v33_handoff_phase_v3 import classify, HOURLY_REASON


@pytest.fixture
def evidence():
    rows = [dict(offset=n, source=('retained' if i%2==0 else 'random'),
                 actual_share=w, target_share=w, F_norm=1., MCTS_norm=1.)
            for i, (n, w) in enumerate(zip([0,1,2000,2001,4000,4001],[.2,.2,.35,.35,.5,.5]))]
    cpu = dict(sha_and_all_input_pins_verified=True, sha256='d'*64, completed_at=9700,
        body=dict(status='passed_balanced_CPU_v29', updates=6, AdamW_states=71,
            source_sha256='a'*64, positive_bank_sha256='b'*64, random_positive_bank_sha256='c'*64,
            weights_saved=False, active_clock_modified=False, results=rows))
    spec = dict(sha_verified=True, sha256='e'*64, path='artifacts/next.json', version='connected-v30',
        parent_sha256='a'*64, parent_step=100, positive_bank_sha256='b'*64,
        random_positive_bank_sha256='c'*64, cpu_report_sha256='d'*64)
    command = ['python', 'scripts/train_connected_learning_live_v30.py', '--spec', spec['path'], '--stop-after', '2']
    return dict(now=10000, transaction_exists=False, root_failure=False, root_stop=False,
        source_failure=False, replacement_worker=False, owner_count=1,
        owner=dict(identity_verified=True, pid=42, command_sha256='f'*64, started=8000),
        old_spec_sha_verified=True, parent_FULL_sha_verified=True,
        frozen_ready_sha_and_audits_verified=True,
        hourly_marker=dict(reason=HOURLY_REASON, sha_verified=True, created_at=9000),
        parent_sha256='a'*64, parent_step=100, main_sha256='b'*64, random_sha256='c'*64,
        frozen_main_ready='main-READY.json', frozen_random_ready='random-READY.json', cpu_out='CPU',
        cpu_receipt=cpu, next_spec=spec,
        phase_processes=[dict(identity_verified=True, pid=43, ppid=42, started=9950,
            script='scripts/train_connected_learning_live_v30.py', argv=command)])


def assert_never_release(result):
    for key in ['stop_authorized', 'native_launch_authorized', 'runtime_verified', 'transaction_retry_authorized']:
        assert result[key] is False


def test_real_phase_not_expired_marker_alone(evidence):
    # Marker is1000s old (>old900s) but this concrete native phase is only50s.
    result = classify(evidence)
    assert result['status'] == 'PENDING_PHASE_ONLY'
    assert result['phase'] == 'COMMISSION'
    assert_never_release(result)


def test_owned_CPU_phase(evidence):
    e = evidence
    e['cpu_receipt'] = None;e['next_spec'] = None
    e['phase_processes'] = [dict(identity_verified=True, pid=43, ppid=42, started=9100,
        script='scripts/smoke_balanced_new_mcts_f_v30.py', argv=['python',
            'scripts/smoke_balanced_new_mcts_f_v30.py', '--main-ready', e['frozen_main_ready'],
            '--random-ready', e['frozen_random_ready'], '--out', e['cpu_out']])]
    result = classify(e)
    assert result['phase'] == 'CPU'
    assert_never_release(result)


def test_bounded_spec_preparation_after_complete_CPU(evidence):
    evidence['next_spec'] = None;evidence['phase_processes'] = []
    assert classify(evidence)['phase'] == 'PREPARE'
    evidence['cpu_receipt']['completed_at'] = 9000
    assert classify(evidence)['status'] == 'REQUIRES_REVIEW'


def test_first_continuous_minute_needs_actual_native_audit_and_REF(evidence):
    e = evidence
    e['phase_processes'][0]['argv'] = ['python', 'scripts/train_connected_learning_live_v30.py',
                                      '--spec', e['next_spec']['path'], '--resume']
    assert classify(e)['status'] == 'REQUIRES_REVIEW'
    e['native_audit'] = dict(sha_and_body_verified=True,
        status='passed_native_MPS_balanced_fresh_MCTS_F', spec_sha256='e'*64,
        checkpoint_step=102, parent_sha256='a'*64, sha256='f'*64, checkpoint_sha256='c'*64)
    e['REF_spec_sha256'] = 'e'*64
    result = classify(e)
    assert result['phase'] == 'STARTUP'
    assert_never_release(result)


@pytest.mark.parametrize('key', ['transaction_exists','root_failure','root_stop','source_failure','replacement_worker'])
def test_failure_or_started_transaction_never_pending(evidence, key):
    evidence[key] = True
    assert classify(evidence)['status'] == 'REQUIRES_REVIEW'


@pytest.mark.parametrize('key', ['old_spec_sha_verified','parent_FULL_sha_verified','frozen_ready_sha_and_audits_verified'])
def test_missing_independent_pins_refuse(evidence, key):
    evidence[key] = False
    assert classify(evidence)['status'] == 'REQUIRES_REVIEW'


@pytest.mark.parametrize('change', ['wrong_parent','unverified','duplicate','old_phase','predates_CPU','wrong_spec'])
def test_owned_native_worker_identity_and_phase_deadline(evidence, change):
    p = evidence['phase_processes'][0]
    if change == 'wrong_parent':p['ppid'] = 99
    if change == 'unverified':p['identity_verified'] = False
    if change == 'duplicate':evidence['phase_processes'].append(copy.deepcopy(p))
    if change == 'old_phase':p['started'] = 9000
    if change == 'predates_CPU':p['started'] = 9699
    if change == 'wrong_spec':p['argv'][3] = 'other.json'
    assert classify(evidence)['status'] == 'REQUIRES_REVIEW'


@pytest.mark.parametrize('field', ['source_sha256','positive_bank_sha256','random_positive_bank_sha256','status','AdamW_states'])
def test_CPU_receipt_not_just_status_string(evidence, field):
    evidence['cpu_receipt']['body'][field] = 'invalid'
    assert classify(evidence)['status'] == 'REQUIRES_REVIEW'


def test_failed_CPU_gate_and_nonfinite_metrics_never_pending(evidence):
    evidence['cpu_receipt']['body']['results'][0]['actual_share'] = float('nan')
    assert classify(evidence)['status'] == 'REQUIRES_REVIEW'


def test_total_phase_clock_and_manual_marker(evidence):
    evidence['hourly_marker']['created_at'] = 6000
    assert classify(evidence)['status'] == 'REQUIRES_REVIEW'
    evidence['hourly_marker']['reason'] = 'human stop'
    assert classify(evidence)['status'] == 'NOT_HANDOFF'


def test_invalid_clock_and_missing_evidence(evidence):
    assert classify({})['status'] == 'REQUIRES_REVIEW'
    evidence['now'] = float('nan')
    assert classify(evidence)['status'] == 'REQUIRES_REVIEW'


@pytest.mark.parametrize('field', ['parent_sha256','positive_bank_sha256','random_positive_bank_sha256','cpu_report_sha256','sha256'])
def test_immutable_next_spec_provenance(evidence, field):
    evidence['next_spec'][field] = '0'*64
    # Its independently verified SHA can be any real digest, but CPU/parent/banks
    # must be exact. A changed spec SHA itself only matters at startup audit/REF.
    if field == 'sha256':evidence['next_spec'][field] = 'invalid'
    assert classify(evidence)['status'] == 'REQUIRES_REVIEW'
