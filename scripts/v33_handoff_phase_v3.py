"""Offline handoff-phase review; NOT a driver, release, stop or launch command.

Pure phase classification consumes evidence checked by a future read-only
collector. A pending classification can NEVER authorize a cutover or substitute
for the unchanged source-safe guards. No V1/V2 file or preflight is modified.
"""
import math


HOURLY_REASON = 'authorized hourly full-state audited snapshot intake'
PHASE_LIMITS = {'CPU': 1800, 'PREPARE': 900, 'COMMISSION': 900, 'STARTUP': 180}
TOTAL_LIMIT = 3600


def _hash(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in '0123456789abcdef' for c in value))


def _age(now, started, limit):
    return (type(started) in (int, float) and math.isfinite(started)
            and 0 <= now-started <= limit)


def _owned(process, owner, script, spec=None):
    if not isinstance(process, dict):
        return False
    command = process.get('argv', [])
    return (process.get('identity_verified') is True
            and type(process.get('pid')) is int and process['pid'] > 1
            and process.get('ppid') == owner['pid']
            and process.get('script') == script
            and isinstance(command, list) and script in command
            and (spec is None or _option(command, '--spec') == spec))


def _option(command, flag):
    if command.count(flag) != 1:
        return None
    index = command.index(flag)+1
    return command[index] if index < len(command) else None


def cpu_receipt_ok(receipt, parent_sha, main_sha, random_sha):
    """Actual six-update V30 technical receipt, NOT V33 retention acceptance."""
    if not isinstance(receipt, dict):
        return False
    if (receipt.get('sha_and_all_input_pins_verified') is not True
            or not _hash(receipt.get('sha256'))):
        return False
    body = receipt.get('body', {})
    if (body.get('status') != 'passed_balanced_CPU_v29'
            or body.get('updates') != 6 or body.get('AdamW_states') != 71
            or body.get('source_sha256') != parent_sha
            or body.get('positive_bank_sha256') != main_sha
            or body.get('random_positive_bank_sha256') != random_sha
            or body.get('weights_saved') is not False
            or body.get('active_clock_modified') is not False):
        return False
    rows = body.get('results', [])
    if len(rows) != 6:
        return False
    for row, offset, target in zip(rows, [0, 1, 2000, 2001, 4000, 4001], [.2, .2, .35, .35, .5, .5]):
        share = row.get('actual_share', float('nan'))
        if (row.get('offset') != offset or type(share) not in (int, float)
                or not math.isfinite(share) or abs(share-target) > 1e-6
                or row.get('target_share') != target):
            return False
        if any(type(row.get(k)) not in (int, float) or not math.isfinite(row[k])
               or row[k] <= 0 for k in ['F_norm', 'MCTS_norm']):
            return False
    return sorted(r.get('source', '') for r in rows) == ['random']*3+['retained']*3


def classify(evidence):
    """Only NOT_HANDOFF / PENDING_PHASE_ONLY / REQUIRES_REVIEW, never ACTIVE.

    The future collector must independently verify exact file SHAs/body/source
    pins, same PID/start/argv/cwd/UID and authoritative parent checkpoint. These
    booleans are an explicit interface, NOT permission to fabricate proofs.
    This function alone is intentionally NOT integrated with live execution.
    """
    e = evidence
    result = dict(stop_authorized=False, native_launch_authorized=False,
                  runtime_verified=False, transaction_retry_authorized=False)

    def reply(status, reason, phase=None):
        return dict(result, status=status, reason=reason, phase=phase)

    if any(e.get(k) is not False for k in ['transaction_exists', 'root_failure',
            'root_stop', 'source_failure', 'replacement_worker']):
        return reply('REQUIRES_REVIEW', 'failure/stop/transaction/ambiguous evidence')
    now = e.get('now')
    if type(now) not in (int, float) or not math.isfinite(now):
        return reply('REQUIRES_REVIEW', 'invalid clock')
    owner = e.get('owner', {})
    if (e.get('owner_count') != 1 or owner.get('identity_verified') is not True
            or type(owner.get('pid')) is not int or owner['pid'] <= 1
            or not _hash(owner.get('command_sha256'))
            or type(owner.get('started')) not in (int, float)
            or not math.isfinite(owner['started']) or owner['started'] > now
            or e.get('old_spec_sha_verified') is not True
            or e.get('parent_FULL_sha_verified') is not True
            or e.get('frozen_ready_sha_and_audits_verified') is not True):
        return reply('REQUIRES_REVIEW', 'missing real owner/spec/FULL/source proofs')
    marker = e.get('hourly_marker', {})
    if marker.get('reason') != HOURLY_REASON or marker.get('sha_verified') is not True:
        return reply('NOT_HANDOFF', 'not the exact independently checked hourly marker')
    if not _age(now, marker.get('created_at'), TOTAL_LIMIT):
        return reply('REQUIRES_REVIEW', 'overall handoff deadline exceeded/regressed')
    if any(not _hash(e.get(k)) for k in ['parent_sha256', 'main_sha256', 'random_sha256']):
        return reply('REQUIRES_REVIEW', 'missing exact parent/bank identities')
    processes = e.get('phase_processes', [])
    if not isinstance(processes, list) or len(processes) > 1:
        return reply('REQUIRES_REVIEW', 'duplicate/ambiguous handoff workers')
    worker = processes[0] if processes else None
    cpu = e.get('cpu_receipt')
    cpu_ok = cpu_receipt_ok(cpu, e['parent_sha256'], e['main_sha256'], e['random_sha256'])
    if _owned(worker, owner, 'scripts/smoke_balanced_new_mcts_f_v30.py'):
        command = worker['argv']
        if (_option(command, '--main-ready') != e.get('frozen_main_ready')
                or _option(command, '--random-ready') != e.get('frozen_random_ready')
                or _option(command, '--out') != e.get('cpu_out')
                or type(worker.get('started')) not in (int, float)
                or worker['started'] < marker['created_at']
                or not _age(now, worker.get('started'), PHASE_LIMITS['CPU'])):
            return reply('REQUIRES_REVIEW', 'CPU identity/phase deadline mismatch')
        return reply('PENDING_PHASE_ONLY', 'owned CPU gate; not continuous native progress', 'CPU')
    if (not cpu_ok or not _age(now, cpu.get('completed_at') if cpu else None, TOTAL_LIMIT)
            or cpu['completed_at'] < marker['created_at']):
        return reply('REQUIRES_REVIEW', 'no complete independently pinned CPU gate')
    spec = e.get('next_spec')
    if spec is None and worker is None:
        if not _age(now, cpu.get('completed_at'), PHASE_LIMITS['PREPARE']):
            return reply('REQUIRES_REVIEW', 'spec preparation deadline exceeded')
        return reply('PENDING_PHASE_ONLY', 'bounded preparation after actual passed CPU receipt', 'PREPARE')
    if (not isinstance(spec, dict) or spec.get('sha_verified') is not True
            or not _hash(spec.get('sha256')) or not spec.get('path')
            or spec.get('version') != 'connected-v30'
            or spec.get('parent_sha256') != e['parent_sha256']
            or spec.get('parent_step') != e.get('parent_step')
            or spec.get('positive_bank_sha256') != e['main_sha256']
            or spec.get('random_positive_bank_sha256') != e['random_sha256']
            or spec.get('cpu_report_sha256') != cpu['sha256']):
        return reply('REQUIRES_REVIEW', 'next immutable spec not bound to real parent/CPU/banks')
    if not _owned(worker, owner, 'scripts/train_connected_learning_live_v30.py', spec.get('path')):
        return reply('REQUIRES_REVIEW', 'missing exact owned next-round native worker')
    command = worker['argv']
    if type(worker.get('started')) not in (int, float) or worker['started'] < cpu['completed_at']:
        return reply('REQUIRES_REVIEW', 'native worker predates this CPU gate')
    if _option(command, '--stop-after') == '2' and '--resume' not in command:
        if not _age(now, worker.get('started'), PHASE_LIMITS['COMMISSION']):
            return reply('REQUIRES_REVIEW', 'native commissioning deadline exceeded')
        return reply('PENDING_PHASE_ONLY', 'two ordinary commissioning updates still awaiting audit', 'COMMISSION')
    audit = e.get('native_audit', {})
    if (command.count('--resume') != 1 or '--stop-after' in command
            or audit.get('sha_and_body_verified') is not True
            or not _hash(audit.get('sha256')) or not _hash(audit.get('checkpoint_sha256'))
            or audit.get('status') != 'passed_native_MPS_balanced_fresh_MCTS_F'
            or audit.get('spec_sha256') != spec.get('sha256')
            or audit.get('checkpoint_step') != spec['parent_step']+2
            or audit.get('parent_sha256') != e['parent_sha256']
            or e.get('REF_spec_sha256') != spec.get('sha256')
            or not _age(now, worker.get('started'), PHASE_LIMITS['STARTUP'])):
        return reply('REQUIRES_REVIEW', 'startup lacks real native audit/REF or exceeds first-minute bound')
    return reply('PENDING_PHASE_ONLY', 'verified commissioning is not yet advancing continuous health', 'STARTUP')
