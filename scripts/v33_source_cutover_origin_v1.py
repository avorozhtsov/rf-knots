"""Route-B D-origin capture. No CLI/writer/launch; never clears old failure.

Called only by the one-shot adapter after authoritative clean exits. The actual
capture repeats full parent, immutable C and independently audited MAIN prefix
checks; the pure payload helper is not an origin/execution capability.
"""
from pathlib import Path

from v33_phase_evidence_v3 import require


def origin_payload(*, candidate, parent, active, ledger, boundary, source_sha,
                   saved, settings, old_state, exits, source_review, binding_sha):
    from paired_learning_cd_gate_v1 import C_SHA
    require(old_state.get('status') == 'STOPPED_LEARNER' and old_state.get('exit_code') == 0
            and old_state.get('supply_stopped') is True
            and old_state.get('main_intake_stopped') is False, 'honest historical source stop required')
    require(all(type(exits.get(k)) is int and exits[k] == 0 for k in ('owner','learner','MAIN')),
            'actual clean exit codes required')
    require(parent.get('step') == saved.get('step') and parent['step'] > 0
            and candidate['checkpoint_sha256'] == C_SHA
            and settings['balance_origin_step'] == saved['metrics']['balance_origin_step'] == 1645639
            and settings['sampler_origin_step'] == 351232
            and saved['metrics']['balance_ema_f'] > 0, 'parent/C/history differs')
    return dict(schema='rf-knots-C-D-cutover-origin-v1', status='captured_cutover_NOT_NATIVE_RELEASE',
        baseline_C=dict(checkpoint=candidate['checkpoint'], checkpoint_sha256=C_SHA, step=2753566),
        parent=parent, active_origin_since_A=active,
        MAIN_episodes_committed_at_origin=ledger['before_episodes'],
        source_manifest_sha256=source_sha, original_balance_origin=1645639,
        balance_ema_f=saved['metrics']['balance_ema_f'], **boundary,
        source_transition=dict(route='direct_degraded_v30_to_v33',
            old_source_status='window_yield_stop', old_supply_stopped=True,
            old_failure_preserved=True, source_binding_sha256=binding_sha,
            source_review=source_review, actual_exit_codes=dict(exits)))


def capture_origin(adapter, parent_proof, source_proof):
    """Return actual metadata once; publication belongs to the pinned adapter."""
    from paired_learning_cd_gate_v1 import ORIGIN, check_C, checked_sources, source_boundary
    from paired_learning_comparison_v3 import training_delta
    from connected_learning_supervisor_v30 import validate_parent
    from v33_source_cutover_adapter_v1 import discover
    from v33_cutover_adapter_v1 import read, sha, OLD, SOURCE, REASON
    from inspect_source_recovery_v1 import INCIDENT_PINS
    require(not ORIGIN.exists(), 'D origin exists; no recapture')
    require(not any(discover().values()), 'old/replacement workers still present')
    adapter.verify_source_review()
    for name, expected in INCIDENT_PINS.items():
        require(sha(name) == expected, 'historical incident changed')
    require(not (OLD/'failure.json').exists(), 'new old-root failure')
    require(read(OLD/'STOP_REQUEST') == dict(reason=REASON), 'old root cutover marker differs')
    settings, folder, manifest, entry, saved = validate_parent()
    checkpoint = str(folder/entry['file'])
    require(settings['version'] == 'connected-v30' and manifest['stop_reason'] == 'user_stop_request'
            and entry['step'] == parent_proof['step'] == saved['step']
            and entry['sha256'] == parent_proof['checkpoint_sha256']
            and checkpoint == parent_proof['checkpoint'], 'actual FINAL accepted parent differs')
    candidate = check_C()
    a, ledger, source, start, entries = checked_sources()
    require(Path(a['main_search']) == SOURCE and source['status'] == 'requested_or_storage_stop'
            and read(SOURCE/'STOP_REQUEST') == dict(reason=REASON)
            and source_proof['reason'] == REASON and source_proof['exit_code'] == 0,
            'actual MAIN cutover boundary differs')
    boundary = source_boundary(start, entries, source['next_task'], [int(b) for b in source['batches']])
    return origin_payload(candidate=candidate,
        parent=dict(checkpoint=checkpoint, checkpoint_sha256=entry['sha256'],
                    step=entry['step'], contract_sha256=manifest['contract_sha256']),
        active=training_delta(a, folder), ledger=ledger, boundary=boundary,
        source_sha=sha(SOURCE/'manifest.json'), saved=saved, settings=settings,
        old_state=read(OLD/'state.json'),
        exits=dict(owner=adapter.owner_exit['exit_code'], learner=adapter.learner_exit['exit_code'],
                   MAIN=source_proof['exit_witness']['exit_code']),
        source_review=dict(path=adapter.source_review_path, sha256=adapter.source_review_sha),
        binding_sha=adapter.source_binding_sha)
