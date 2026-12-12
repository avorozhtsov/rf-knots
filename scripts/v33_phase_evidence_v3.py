"""Read-only phase evidence collection. No writes, signals or execution driver.

An explicit old-spec SHA anchor must come from an earlier authoritative REF.
Results are diagnostic ONLY; even a pending phase never grants stop/launch.
Use the v31a reader environment when any pinned input is archived.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import time

from v33_handoff_phase_v3 import classify, cpu_receipt_ok, HOURLY_REASON


class EvidenceRefused(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise EvidenceRefused(reason)


def identity(s):
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_nlink)


def digest(path):
    # Path.open deliberately inherits the opt-in v31a archive reader. No restore.
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def strict_json(data):
    def pairs(items):
        out = {}
        for k, v in items:
            require(k not in out, 'duplicate JSON field')
            out[k] = v
        return out

    def number(text):
        value = float(text)
        require(math.isfinite(value), 'nonfinite JSON number')
        return value

    def invalid(text):
        raise EvidenceRefused('nonfinite JSON constant')

    return json.loads(data, object_pairs_hook=pairs, parse_float=number, parse_constant=invalid)


class ReadSet:
    """Stable physical metadata/checkpoints, including absence and final recheck.

    Content-pinned archive inputs are rehashed separately. No file is created,
    overwritten or fsynced. Atomic replacement during observation refuses.
    """
    def __init__(self, root):
        self.root = Path(root)
        require(self.root.is_absolute() and self.root.resolve(strict=True) == self.root,
                'explicit existing symlink-free root required')
        self.seen = {}
        self.pinned = {}

    def path(self, name):
        p = Path(name)
        require(not p.is_absolute() and '..' not in p.parts and p.parts,
                'repository-relative path required')
        p = self.root/p
        require(p.parent.resolve(strict=False) == p.parent, 'symlinked parent refused')
        return p

    def absent(self, name):
        p = self.path(name)
        try:
            s = p.lstat()
        except FileNotFoundError:
            self.seen.setdefault(str(name), None)
            require(self.seen[str(name)] is None, 'file disappeared during read')
            return True
        require(not stat.S_ISLNK(s.st_mode), 'symlink refused')
        return False

    def read(self, name, expected=None, *, binary=False, limit=8*1024*1024):
        require(type(limit) is int and 0 < limit <= 64*1024*1024, 'bounded read limit required')
        p = self.path(name)
        fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        h = hashlib.sha256();chunks = [];size = 0
        with os.fdopen(fd, 'rb') as f:
            before = os.fstat(f.fileno())
            require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1,
                    'single-link regular file required')
            require(binary or before.st_size <= limit, 'metadata too large: '+str(name))
            for block in iter(lambda: f.read(1024*1024), b''):
                h.update(block)
                if not binary:
                    chunks.append(block)
                    size += len(block)
                    require(size <= limit, 'metadata grew')
            after = os.fstat(f.fileno())
        require(identity(before) == identity(after) == identity(p.lstat()), 'file raced read')
        old = self.seen.setdefault(str(name), identity(after))
        require(old == identity(after), 'file changed between reads')
        sha = h.hexdigest()
        require(expected is None or sha == expected, 'SHA mismatch: '+str(name))
        return dict(body=None if binary else strict_json(b''.join(chunks)), sha256=sha,
                    mtime=after.st_mtime)

    def pins(self, pins):
        require(isinstance(pins, dict) and bool(pins), 'missing input pins')
        for name, sha in pins.items():
            # Paths may be virtual CAS rows; do not require physical existence.
            p = Path(name)
            require(not p.is_absolute() and '..' not in p.parts, 'invalid input path')
            require(digest(self.root/p) == sha, 'input pin changed: '+name)
            require(self.pinned.setdefault(name, sha) == sha, 'conflicting input SHA')

    def finish(self):
        for name, before in self.seen.items():
            p = self.path(name)
            if before is None:
                require(not os.path.lexists(p), 'previously absent evidence appeared')
            else:
                require(identity(p.lstat()) == before, 'evidence changed at boundary')
        for name, sha in self.pinned.items():
            require(digest(self.root/name) == sha, 'input changed at boundary')


def processes(root):
    """Real read-only catalogue, PID/start/argv/cwd/UID/parent revalidated twice."""
    import psutil
    from v33_owned_process_v1 import OwnedProcess
    owners = {'resume_after_transport_review_v31a.py', 'connected_learning_supervisor_v30.py'}
    phases = {'smoke_balanced_new_mcts_f_v30.py', 'train_connected_learning_live_v30.py'}
    rows = [];handles = []
    for p in psutil.process_iter(['pid', 'cmdline', 'uids']):
        info = p.info
        if not info['uids'] or info['uids'].real != os.getuid():
            continue
        command = info['cmdline'] or []
        scripts = [Path(s).name for s in command[1:] if s.endswith('.py')]
        matching = [s for s in scripts if s in owners|phases or
                    s.startswith(('train_connected_learning_live_', 'connected_learning_supervisor_'))]
        if not matching:
            continue
        require(len(matching) == 1, 'ambiguous worker command')
        handle = OwnedProcess(info['pid'], cwd=root, command=command)
        require(handle.verify() not in [psutil.STATUS_STOPPED, psutil.STATUS_ZOMBIE],
                'paused/zombie matching process')
        script = matching[0]
        role = 'owner' if script in owners else ('phase' if script in phases else 'replacement')
        rows.append(dict(handle.identity(), identity_verified=True, ppid=handle.parent,
                         script='scripts/'+script, argv=command, role=role))
        handles.append(handle)
    for handle in handles:
        handle.verify()
    return sorted(rows, key=lambda row: row['pid'])


def ready(reads, name):
    r = reads.read(name)['body']
    bank = reads.read(str(Path(r['bank'])/'manifest.json'), r['manifest_sha256'])['body']
    audit = reads.read(r['audit'], r['audit_sha256'])['body']
    require(audit['status'] == 'passed_data_only' and
            audit['manifest_sha256'] == r['manifest_sha256'], 'READY audit body mismatch')
    reads.pins(bank['inputs'])
    return r


def native_metrics_ok(metrics):
    for key in ['F_loss', 'positive_loss', 'F_raw_full_norm', 'MCTS_raw_full_norm',
                'F_effective_full_norm', 'MCTS_effective_full_norm',
                'combined_grad_norm', 'balance_ema_f']:
        value = metrics.get(key)
        require(type(value) in (float, int) and math.isfinite(value) and value >= 0,
                'invalid native numerical metric')
    require(min(metrics['F_raw_full_norm'], metrics['MCTS_raw_full_norm']) > 1e-12 and
            abs(metrics['actual_MCTS_norm_share']-.5) <= 1e-6 and
            metrics['target_MCTS_norm_share'] == .5 and metrics['aux_loss'] == 0 and
            metrics['rehearsal_encoder_grad_norm'] == 0 and
            metrics['real_AdamW_steps_this_update'] == 1, 'native budget mismatch')


def collect(root, old_spec, old_spec_sha256):
    """Collect actual CPU/PREPARE/COMMISSION/STARTUP evidence; never execute.

    The anchor may span REF publication. A missing/changed file/process, race or
    unsupported phase returns REQUIRES_REVIEW, never healthy or a retry license.
    A future reviewed observer must bind this module's SHA independently.
    """
    result = dict(stop_authorized=False, native_launch_authorized=False,
                  runtime_verified=False, transaction_retry_authorized=False)
    try:
        reads = ReadSet(root)
        match = re.fullmatch(r'artifacts/continuous-r2-start-spec-connected-v30-(\d{3}).json', old_spec)
        require(match is not None, 'explicit original V30 spec anchor required')
        n = int(match[1]);require(n < 999, 'round namespace exhausted')
        old = reads.read(old_spec, old_spec_sha256)['body']
        require(old['version'] == 'connected-v30' and
                old['out'] == f'artifacts/continuous-r2-connected-v30-{n:03d}',
                'old version/output mismatch')
        base = 'artifacts/connected-learning-live-v30'
        for name in ['artifacts/v33-cutover-v1', base+'/failure.json', base+'/STOP_REQUEST',
                     'artifacts/continuous-train-mcts-v2/STOP_REQUEST',
                     'artifacts/random-TRAIN-stream-v30/STOP_REQUEST']:
            require(reads.absent(name), 'stop/failure/transaction exists')
        state = reads.read(base+'/state.json')['body']
        require(state['status'] in ['VERIFIED_ACTIVE', 'LAUNCHED_AWAITING_PROGRESS'] and
                state.get('supply_stopped') is False and state.get('main_intake_stopped') is False,
                'root stopped/degraded/ambiguous')
        for folder, allowed in [('continuous-train-mcts-v2', ['collecting']),
                                ('random-TRAIN-stream-v30', ['collecting', 'ready_for_next_batch'])]:
            # MAIN's append-only historical batch ledger is already >12MiB.
            # This is a bounded read-only parse, not a publication-limit change.
            source = reads.read('artifacts/'+folder+'/manifest.json', limit=64*1024*1024)['body']
            require(source['status'] in allowed, 'source status not healthy')
        rows = processes(reads.root)
        owners = [r for r in rows if r['role'] == 'owner']
        require(len(owners) == 1 and not any(r['role'] == 'replacement' for r in rows),
                'missing/duplicate/replacement owner')
        workers = [r for r in rows if r['role'] == 'phase']
        require(len(workers) <= 1, 'ambiguous/duplicate phase workers')
        ref = reads.read('artifacts/continuous-r2-current-training.json')['body']
        marker_name = str(Path(old['out'])/'STOP_REQUEST')
        if reads.absent(marker_name):
            require(ref['spec'] == old_spec and ref['spec_sha256'] == old_spec_sha256,
                    'REF changed without anchored hourly marker')
            reads.finish();require(processes(reads.root) == rows, 'process catalogue changed')
            return dict(result, status='NOT_HANDOFF', reason='no anchored hourly marker', phase=None)
        marker = reads.read(marker_name)
        require(marker['body'] == dict(reason=HOURLY_REASON), 'not exact hourly marker')
        m = reads.read(str(Path(old['out'])/'manifest.json'))['body']
        require(m['status'] == 'checkpointed' and m['stop_reason'] == 'user_stop_request',
                'old FULL checkpoint not yet complete')
        checkpoint = m['checkpoints'][-1]
        require(checkpoint['step'] == m['optimizer_steps'] and
                type(checkpoint['step']) is int and checkpoint['step'] > 0,
                'FULL manifest final step mismatch')
        parent = str(Path(old['out'])/checkpoint['file'])
        reads.read(parent, checkpoint['sha256'], binary=True)
        main_path = f'{base}/round-{n+1:03d}-main-READY.json'
        random_path = f'{base}/round-{n+1:03d}-random-READY.json'
        main = ready(reads, main_path);random = ready(reads, random_path)
        cpu_out = f'{base}/round-{n+1:03d}-CPU'
        e = dict(now=time.time(), transaction_exists=False, root_failure=False, root_stop=False,
                 source_failure=False, replacement_worker=False, owner_count=1, owner=owners[0],
                 old_spec_sha_verified=True, parent_FULL_sha_verified=True,
                 frozen_ready_sha_and_audits_verified=True,
                 hourly_marker=dict(reason=HOURLY_REASON, sha_verified=True, created_at=marker['mtime']),
                 parent_sha256=checkpoint['sha256'], parent_step=checkpoint['step'],
                 main_sha256=main['manifest_sha256'], random_sha256=random['manifest_sha256'],
                 frozen_main_ready=main_path, frozen_random_ready=random_path, cpu_out=cpu_out,
                 phase_processes=workers, cpu_receipt=None, next_spec=None)
        cpu_name = cpu_out+'/report.json'
        if not reads.absent(cpu_name):
            cpu = reads.read(cpu_name);reads.pins(cpu['body']['inputs'])
            e['cpu_receipt'] = dict(body=cpu['body'], sha256=cpu['sha256'],
                completed_at=cpu['mtime'], sha_and_all_input_pins_verified=True)
            require(cpu_receipt_ok(e['cpu_receipt'], e['parent_sha256'], e['main_sha256'],
                                   e['random_sha256']), 'CPU body not verified')
        next_path = f'artifacts/continuous-r2-start-spec-connected-v30-{n+1:03d}.json'
        if not reads.absent(next_path):
            spec = reads.read(next_path);s = spec['body']
            require(s['parent'] == parent and s['cpu_report'] == cpu_name and
                    s['out'] == f'artifacts/continuous-r2-connected-v30-{n+1:03d}' and
                    s['positive_bank'] == main['bank'] and s['random_positive_bank'] == random['bank'] and
                    s['commissioning_updates'] == 2, 'next spec source/parent path mismatch')
            e['next_spec'] = dict(s, sha_verified=True, sha256=spec['sha256'], path=next_path)
            require(ref['spec'] in [old_spec, next_path], 'unrelated REF')
            expected_ref_sha = old_spec_sha256 if ref['spec'] == old_spec else spec['sha256']
            require(ref['spec_sha256'] == expected_ref_sha, 'REF SHA mismatch')
            if ref['spec'] == next_path:
                audit = reads.read(str(Path(s['out'])/'commissioning-audit.json'))
                a = audit['body'];c = a['checkpoint']
                native_metrics_ok(a['metrics'])
                require(a['updates'] == 2 and a['AdamW_states'] == 71 and
                        all(a['consumption'][k] == 1 for k in ['retained','random','new_retained','new_random']) and
                        ref['registered_step'] == c['step'], 'native audit consumption/REF mismatch')
                reads.read(str(Path(s['out'])/c['file']), c['sha256'], binary=True)
                e['native_audit'] = dict(a, sha_and_body_verified=True, sha256=audit['sha256'],
                    checkpoint_step=c['step'], checkpoint_sha256=c['sha256'])
                e['REF_spec_sha256'] = ref['spec_sha256']
        else:
            require(ref['spec'] == old_spec and ref['spec_sha256'] == old_spec_sha256,
                    'REF advanced before next spec')
        reads.finish()
        require(processes(reads.root) == rows, 'owned processes changed during evidence collection')
        e['now'] = time.time()
        return dict(classify(e), evidence=e)
    except (EvidenceRefused, OSError, KeyError, TypeError, IndexError, ValueError) as error:
        return dict(result, status='REQUIRES_REVIEW', phase=None, reason=str(error))


def main():
    import argparse
    parser = argparse.ArgumentParser(description='One READONLY phase diagnostic; no retry/stop/launch')
    parser.add_argument('--old-spec', required=True)
    parser.add_argument('--old-spec-sha256', required=True)
    args = parser.parse_args()
    result = collect(Path(__file__).resolve().parent.parent, args.old_spec, args.old_spec_sha256)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
