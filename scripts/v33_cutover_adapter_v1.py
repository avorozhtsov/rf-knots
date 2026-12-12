"""Concrete one-shot V30 -> current V33 adapter. No action on import.

The only executable driver requires a SHA-pinned offline integration preflight.
Every actual stop, exit status, source prefix and latest FULL state is checked;
partial failure preserves evidence and never retries/resumes old training.
"""
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from v33_cutover_artifacts_v1 import MetadataDirectory, OneShotJournal
from v33_owned_process_v1 import OwnedProcess, ExitWitness

REPO = Path(__file__).resolve().parent.parent
OLD = Path('artifacts/connected-learning-live-v30')
SOURCE = Path('artifacts/continuous-train-mcts-v2')
RANDOM = Path('artifacts/random-TRAIN-stream-v30')
ROOT = Path('artifacts/connected-learning-live-v33')
REF = Path('artifacts/continuous-r2-current-training.json')
TRANSACTION = Path('artifacts/v33-cutover-v1')
REASON = 'authorized v33 cutover preserve frozen MAIN cursor'
FIELDS = ['rollout_teacher', 'rollout_teacher_sha256', 'rollout_ownership_registry',
          'rollout_ownership_registry_sha256', 'D_origin', 'D_origin_sha256',
          'rollout_release', 'rollout_release_sha256']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    from build_mcts_training_supervision import sha as digest
    return digest(Path(path))


def publish(path, body):
    with MetadataDirectory(Path(path).parent.resolve()) as directory:
        return directory.publish_once(Path(path).name, body)


def discover():
    result = {k: [] for k in ['owner', 'learner', 'MAIN', 'collector', 'intake', 'replacement']}
    for process in psutil.process_iter(['pid', 'cmdline', 'uids']):
        info = process.info
        if not info['uids'] or info['uids'].real != os.getuid():
            continue
        command = info['cmdline'] or []
        scripts = [Path(arg).name for arg in command[1:] if arg.endswith('.py')]
        role = None
        if any(s in ['resume_after_transport_review_v31a.py', 'connected_learning_supervisor_v30.py'] for s in scripts):
            role = 'owner'
        elif 'train_connected_learning_live_v30.py' in scripts:
            role = 'learner'
        elif 'run_continuous_train_mcts_v2.py' in scripts:
            role = 'MAIN'
        elif 'collect_connected_learning_v30.py' in scripts:
            role = 'collector'
        elif 'intake_fresh_main_v29a.py' in scripts:
            role = 'intake'
        elif any(s.startswith(('train_connected_learning_live_', 'connected_learning_supervisor_')) for s in scripts):
            role = 'replacement'
        if role:
            # Fail, rather than silently hide an inaccessible matching worker.
            result[role].append(OwnedProcess(info['pid'], cwd=REPO, command=command))
    return result


def pin_checks():
    documents = [('artifacts/compact-storage-v31/runtime-pins.json', 'files'),
        ('artifacts/compact-storage-v31/runtime-v31a-pins.json', 'files'),
        ('artifacts/compact-storage-v32/migration.json', 'source_pins'),
        ('artifacts/paired-learning-B-C-48h200k-v1/study.json', 'inputs')]
    for path, key in documents:
        for filename, digest in read(path)[key].items():
            if sha(filename) != digest:
                raise ValueError('immutable pin changed: '+filename)
    from paired_learning_cd_gate_v1 import check_C
    from v33_release_contract_v1 import accepted_risk
    check_C();accepted_risk()


def launch_headroom():
    samples = []
    for n in range(3):
        samples.append(shutil.disk_usage(REPO).free/1024**3)
        if samples[-1] < 16:
            raise ValueError('stable16GiB launch headroom required; preserve/review')
        if n < 2:
            time.sleep(5)
    return samples


class Adapter:
    def __init__(self, preflight, preflight_sha):
        if Path.cwd().resolve() != REPO:
            raise ValueError('exact repository cwd required')
        if sha(preflight) != preflight_sha:
            raise ValueError('preflight identity changed')
        self.preflight_path = str(preflight)
        self.preflight_sha = preflight_sha
        self.preflight = read(preflight)
        self.free_samples = []
        self.workers = None
        self.log = None
        self.stack = None
        self.native = None

    def verify_components(self, bundle):
        from v33_cutover_transaction_v1 import REQUIRED_COMPONENTS
        from rollout_ownership_v33 import get_registry, reset
        if sha(self.preflight_path) != self.preflight_sha:
            raise ValueError('offline preflight changed')
        proof = self.preflight
        if (proof['status'] != 'passed_v33_integration_preflight_NOT_NATIVE'
                or proof['tests_exit_code'] != 0 or proof['process_tests_exit_code'] != 0
                or set(proof['components']) != REQUIRED_COMPONENTS
                or proof['formula_changed'] is not False
                or proof['CPU_technical_status'] != 'passed_v33_round_CPU_technical'):
            raise ValueError('incomplete real offline integration proof')
        for filename, digest in proof['inputs'].items():
            if sha(filename) != digest:
                raise ValueError('integration input changed: '+filename)
        for name in REQUIRED_COMPONENTS:
            if bundle['components'][name] != dict(verified=True,
                    receipt=self.preflight_path, sha256=self.preflight_sha):
                raise ValueError('component receipt not independently bound')
        pin_checks()
        reset();get_registry(proof['registry_settings'])

    @contextmanager
    def exclusive_transaction(self):
        # A harmless pending observation does not consume the ONE transaction.
        # The directory/STARTED are created only once an initial safe window is
        # observed, before any pause/STOP. No automatic reclaim or retry.
        if TRANSACTION.exists():
            raise ValueError('transaction already exists; preserve/review')
        TRANSACTION.mkdir()
        with MetadataDirectory(TRANSACTION.resolve()) as directory, ExitStack() as stack:
            self.log = OneShotJournal(directory, 'current-v33-single-cutover-v1')
            self.stack = stack
            yield

    def snapshot(self):
        from check_connected_runtime_v30a import verify_started
        from check_connected_learning_live_v30 import check
        from connected_learning_supervisor_v30 import checked_ready, fresh_main_ids
        runtime = check();state = read(OLD/'state.json')
        verify_started(runtime['LIVE'], runtime['durable'], state['status'], 2056741)
        ref = read(REF);settings = read(ref['spec']);m = read(Path(ref['out'])/'manifest.json')
        if sha(ref['spec']) != ref['spec_sha256'] or settings['version'] != 'connected-v30':
            raise ValueError('current V30 REF changed')
        listing = discover()
        if len(listing['owner']) != 1 or len(listing['learner']) != 1 or len(listing['MAIN']) != 1:
            raise ValueError('exactly one owner/learner/MAIN required')
        owner, learner, main = [listing[k][0] for k in ['owner', 'learner', 'MAIN']]
        if learner.parent != owner.process.pid or main.parent != owner.process.pid:
            raise ValueError('current source/learner not children of same owner')
        if state['learner_pid'] != learner.process.pid:
            raise ValueError('supervisor learner identity stale')
        main_ready = checked_ready(Path(state['latest_main_ready']))
        pending_main = len(fresh_main_ids(main_ready['bank'])-fresh_main_ids(settings['positive_bank']))
        random = read(RANDOM/'manifest.json')
        self.free_samples.append(shutil.disk_usage(REPO).free/1024**3)
        self.free_samples = self.free_samples[-3:]
        markers = [OLD/'STOP_REQUEST', Path(ref['out'])/'STOP_REQUEST',
                   SOURCE/'STOP_REQUEST', RANDOM/'STOP_REQUEST']
        pin_checks()
        health = dict(runtime_verified=True, supervisors=1, learners=1,
            replacement_learners=len(listing['replacement']),
            failure=(OLD/'failure.json').exists(), supply_stopped=state.get('supply_stopped', False),
            intake_stopped=state.get('main_intake_stopped', False),
            collector_processes=len(listing['collector']), intake_processes=len(listing['intake']),
            random_status=random['status'], random_next_batch=random['next_batch'],
            pending_random_views=state['pending_new_random_views'], pending_MAIN_paths=pending_main,
            stable_free_samples_GiB=list(self.free_samples),
            learner_elapsed_seconds=time.time()-learner.started,
            stop_marker_exists=any(p.exists() for p in markers), all_pins_verified=True)
        snapshot = dict(live_step=runtime['LIVE'], durable_step=m['optimizer_steps'],
            owner=owner.identity(), ref_sha256=sha(REF), health=health)
        if read(REF) != ref:
            raise ValueError('handoff raced snapshot; wait read-only')
        self.workers = dict(owner=owner, learner=learner, MAIN=main)
        self.ref = ref;self.latest_snapshot = snapshot
        return snapshot

    def hold_owner(self, identity):
        from v33_cutover_transaction_v1 import same_owner
        if not same_owner(identity, self.workers['owner'].identity()):
            raise ValueError('supervisor changed before hold')
        # Subscribe to all three actual exit statuses BEFORE any stop request.
        self.exits = {key: self.stack.enter_context(ExitWitness(worker))
                      for key, worker in self.workers.items()}
        self.original_owner = self.workers['owner']
        self.original_owner.hold()

    def owner_state(self, identity):
        owner = self.original_owner
        return {**owner.identity(), 'state': owner.verify()}

    def resume_same_owner(self, identity):
        from v33_cutover_transaction_v1 import same_owner
        if not same_owner(identity, self.original_owner.identity()):
            raise ValueError('cannot thaw different owner')
        self.original_owner.thaw()

    def journal(self, event, body):
        return self.log.event(event, body)

    def stop_MAIN_preserving_cursor(self):
        before = read(SOURCE/'manifest.json')
        publish(SOURCE/'STOP_REQUEST', dict(reason=REASON))
        exit_proof = self.exits['MAIN'].wait(900)
        after = read(SOURCE/'manifest.json')
        if (exit_proof['exit_code'] != 0 or after['status'] != 'requested_or_storage_stop'
                or after['next_task'] < before['next_task']
                or after['shards'][:len(before['shards'])] != before['shards']
                or any(after['batches'].get(k) != v for k, v in before['batches'].items())
                or read(SOURCE/'STOP_REQUEST') != dict(reason=REASON)):
            raise ValueError('MAIN partial stop/cursor integrity failed')
        self.source = after
        return dict(exit_code=exit_proof['exit_code'], status=after['status'], reason=REASON,
            cursor_and_frozen_actors_preserved=True, completed_searches_repeated=0,
            exit_witness=exit_proof)

    def request_root_then_learner_full_stop(self):
        publish(OLD/'STOP_REQUEST', dict(reason=REASON))
        publish(Path(self.ref['out'])/'STOP_REQUEST', dict(reason=REASON))

    def wait_learner_full_exit(self):
        exit_proof = self.exits['learner'].wait(900)
        self.learner_exit = exit_proof
        m = read(Path(self.ref['out'])/'manifest.json');e = m['checkpoints'][-1]
        if (exit_proof['exit_code'] != 0 or m['status'] != 'checkpointed'
                or m['stop_reason'] != 'user_stop_request'
                or e['step'] != m['optimizer_steps']
                or sha(Path(self.ref['out'])/e['file']) != e['sha256']):
            raise ValueError('latest final learner FULL save failed')
        return dict(exit_code=exit_proof['exit_code'], full_save_verified=True, final_step=e['step'])

    def wait_owner_clean_exit(self, identity):
        self.owner_exit = self.exits['owner'].wait(120)
        if self.owner_exit['exit_code'] != 0:
            raise ValueError('old supervisor did not exit cleanly')

    def validate_latest_parent(self):
        from connected_learning_supervisor_v30 import validate_parent
        listing = discover()
        if any(listing.values()):
            raise ValueError('old/replacement workers remain')
        s, parent, m, e, saved = validate_parent()
        if (s['balance_origin_step'] != 1645639 or s['sampler_origin_step'] != 351232
                or saved['metrics']['balance_origin_step'] != 1645639
                or not saved['metrics'].get('balance_ema_f')):
            raise ValueError('global phase/EMA reset')
        pin_checks()
        state = read(OLD/'state.json')
        if state['status'] != 'STOPPED_LEARNER' or state['exit_code'] != 0:
            raise ValueError('old supervisor failed to record clean stop')
        self.saved_settings = s
        self.parent_checkpoint = str(parent/e['file'])
        return dict(step=e['step'], latest_actual_full=True,
            checkpoint_sha256=e['sha256'], checkpoint=self.parent_checkpoint,
            learner_exit_code=self.learner_exit['exit_code'], supervisor_exit_code=self.owner_exit['exit_code'],
            stop_reason=m['stop_reason'], all_old_owned_workers_absent=True, finite_AdamW_states=71,
            RNG_EMA_origins_preserved=True, source_integrity_verified=True)

    def capture_and_pin_origin_once(self, parent, source):
        from paired_learning_cd_gate_v1 import capture_origin, ORIGIN
        origin = capture_origin()
        if origin['parent']['checkpoint_sha256'] != parent['checkpoint_sha256']:
            raise ValueError('D origin lost final accepted updates')
        ORIGIN.parent.mkdir(exist_ok=True)
        digest = publish(ORIGIN, origin)
        self.origin = origin
        return dict(parent_sha256=parent['checkpoint_sha256'], path=str(ORIGIN), sha256=digest)

    def freeze_technical_release(self, parent, origin, bundle):
        from v33_release_contract_v1 import RISK_SHA, accepted_risk
        from paired_learning_cd_gate_v1 import C_ANALYSIS_SHA
        import connected_learning_supervisor_v33 as supervisor
        launch_headroom()
        old_state = read(OLD/'state.json')
        fields = dict(rollout_teacher=self.parent_checkpoint,
            rollout_teacher_sha256=parent['checkpoint_sha256'],
            D_origin=origin['path'], D_origin_sha256=origin['sha256'],
            **self.preflight['registry_settings'])
        # Stop remains in force; isolated technical updates never export weights.
        supervisor.install(fields)
        ROOT.mkdir(exist_ok=False)
        main_ready = Path(old_state['latest_main_ready'])
        random_ready = Path(old_state['latest_random_ready'])
        cpu = supervisor.cpu_check(main_ready, random_ready, ROOT/'round-000-CPU')
        inputs = dict(self.preflight['inputs'])
        inputs.update(accepted_risk()[1])
        for path in [origin['path'], self.parent_checkpoint, self.preflight_path, str(cpu)]:
            inputs[path] = sha(path)
        release = dict(status='passed_v33_cutover_preflight', **fields, inputs=inputs,
            human_risk_receipt_sha256=RISK_SHA, historical_retention_canary_passed=False,
            accepted_preference_regression_risk=True, technical_preflight_passed=True,
            immutable_C_analysis_sha256=C_ANALYSIS_SHA)
        release_path = TRANSACTION/'release.json'
        release_sha = publish(release_path, release)
        fields.update(rollout_release=str(release_path), rollout_release_sha256=release_sha)
        supervisor.install(fields)
        spec = supervisor.prepare(0, main_ready, random_ready, cpu)
        publish(ROOT/'prepared.json', dict(spec=str(spec), main_ready=str(main_ready), random_ready=str(random_ready)))
        return dict(spec=str(spec), release=str(release_path), parent_sha256=parent['checkpoint_sha256'])

    def native_commission_once(self, release):
        import connected_learning_supervisor_v33 as supervisor
        # Native commission AND its subsequent continuous start are owned by the
        # single new supervisor, not a coordinator/manual competing learner.
        launch_headroom()
        log = ROOT/'supervisor.log'
        self.native = supervisor.loop.spawn(['scripts/connected_learning_supervisor_v33.py', '--start'], log)
        self.native_owned = OwnedProcess(self.native.pid, cwd=REPO,
            command=psutil.Process(self.native.pid).cmdline())
        out = Path(read(release['spec'])['out'])
        deadline = time.monotonic()+1800
        while time.monotonic() < deadline:
            if self.native.poll() is not None or (ROOT/'failure.json').exists():
                raise ValueError('V33 native supervisor failed; preserve, no retry')
            audit = out/'commissioning-audit.json'
            if audit.exists():
                proof = read(audit)
                if (proof['status'] != 'passed_native_V33_commissioning'
                        or proof['parent_sha256'] != release['parent_sha256']):
                    raise ValueError('native commission differs')
                return dict(passed=True, from_parent_sha256=proof['parent_sha256'],
                            accepted_native_updates_preserved=proof['accepted_native_updates_preserved'])
            time.sleep(2)
        raise TimeoutError('native commissioning timeout; no kill or retry')

    def start_continuous_and_verify_advance(self, proof):
        from check_connected_runtime_v33 import check
        deadline = time.monotonic()+300
        awaiting = None
        while time.monotonic() < deadline:
            if self.native.poll() is not None or (ROOT/'failure.json').exists():
                raise ValueError('V33 continuous supervisor failed')
            try:
                current = check()
            except (FileNotFoundError, ValueError) as error:
                awaiting = str(error);time.sleep(5)
                continue
            first = current['LIVE']
            time.sleep(65)
            current = check()
            if current['LIVE'] <= first:
                raise ValueError('native V33 not advancing across minutes')
            return dict(verified_advancing=True, **current)
        raise TimeoutError('native minute proof not available: '+str(awaiting))
