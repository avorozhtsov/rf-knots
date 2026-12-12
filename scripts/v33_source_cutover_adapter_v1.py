"""Separately reviewed route-B adapter. No operation occurs on import.

Old DEGRADED_DATAFLOW/supply_stopped remains honest. Replacement persisted data
and a future source contract are verified separately, never forged old ACTIVE.
Inherited control order is unchanged; snapshots after STARTED/barrier are strict.
"""
import copy
import json
import os
from pathlib import Path
import shutil
import time

import psutil
import v33_cutover_adapter_v1 as original
from v33_phase_evidence_v3 import ReadSet, require
from v33_source_binding_v1 import PREFLIGHT, PREFLIGHT_SHA
from v33_source_binding_v1 import ROOT, STREAM, RECOVERY, FIRST, RECOVERY_READY_SHA, IMPLEMENTATION_FILES

ROUTE = 'direct_degraded_v30_to_v33'
BINDING = ROOT+'/source-binding.json'
FILES = frozenset({
    'scripts/v33_source_cutover_adapter_v1.py','tests/test_v33_source_cutover_adapter_v1.py',
    'scripts/v33_source_cutover_origin_v1.py','tests/test_v33_source_cutover_origin_v1.py',
    'scripts/execute_v33_source_cutover_v1.py','tests/test_execute_v33_source_cutover_v1.py',
})


def canonical_sha(body):
    import hashlib
    return hashlib.sha256((json.dumps(body, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False)+'\n').encode()).hexdigest()


def role(command):
    """Also catches the explicit script argument of the -S/-c source bootstrap."""
    names = [Path(arg).name for arg in command[1:] if arg.endswith('.py')]
    if any(n in ('resume_after_transport_review_v31a.py','connected_learning_supervisor_v30.py') for n in names):
        return 'owner'
    if 'train_connected_learning_live_v30.py' in names:
        return 'learner'
    if 'run_continuous_train_mcts_v2.py' in names:
        return 'MAIN'
    if any(n.startswith(('collect_connected_learning_', 'recovery_collector_worker_'))
           or ('recovery' in n and 'controller' in n) for n in names):
        return 'collector'
    if any(n.startswith('intake_fresh_main_') for n in names):
        return 'intake'
    if any(n.startswith(('train_connected_learning_live_', 'connected_learning_supervisor_')) for n in names):
        return 'replacement'
    return None


def discover():
    result = {k: [] for k in ('owner','learner','MAIN','collector','intake','replacement')}
    for process in psutil.process_iter(['pid','cmdline','uids']):
        info = process.info
        if not info['uids'] or info['uids'].real != os.getuid():
            continue
        command = info['cmdline'] or []
        category = role(command)
        if category:
            result[category].append(original.OwnedProcess(info['pid'], cwd=original.REPO, command=command))
    return result


def native_publication_ready(state, current_ref, expected_ref, old_ref, listing, owner_identity):
    """Only the exact known initial native publication may wait; never health.

    Called with actual owned handles in production. Old REF is permitted only
    while the exact new owner reports its initial COMMISSIONING state.
    """
    pid = owner_identity['pid']
    require(state.get('spec') == expected_ref['spec'] and state.get('round') == 0
            and state.get('pid') == pid, 'native root/spec/owner publication differs')
    require(all(state.get(k) is None or state.get(k) is False
                for k in ('supply_stopped','main_intake_stopped')), 'native source/intake failure')
    require(not listing['owner'] and not listing['learner'], 'old owner/learner remains')
    owner = [p for p in listing['replacement'] if p.identity() == owner_identity]
    require(len(owner) == 1, 'exact native owner absent/duplicated')
    children = [p for p in listing['replacement'] if p is not owner[0]]
    require(len(children) <= 1, 'competing native learner')
    for child in children:
        command = child.command
        require(child.parent == pid and 'scripts/train_connected_learning_live_v33a.py' in command
                and command.count('--spec') == 1
                and command[command.index('--spec')+1:command.index('--spec')+2] == [expected_ref['spec']],
                'native learner ownership/spec differs')
        resume = command.count('--resume') == 1 and '--stop-after' not in command
        commission = '--resume' not in command and command.count('--stop-after') == 1 and \
            command[command.index('--stop-after')+1:command.index('--stop-after')+2] == ['2']
        require(resume or commission, 'unknown native learner command')
    require(len(listing['MAIN']) <= 1 and len(listing['collector']) <= 1
            and len(listing['intake']) <= 1 and not (listing['collector'] and listing['intake']) and
            all(p.parent == pid for p in listing['MAIN']+listing['collector']+listing['intake']),
            'foreign/duplicate source worker after native start')
    if current_ref == old_ref:
        require(state.get('status') == 'COMMISSIONING', 'old REF outside exact commissioning publication')
        return False
    require(current_ref == expected_ref, 'unexpected native REF publication')
    if state.get('status') == 'COMMISSIONING':
        return False
    require(state.get('status') in ('LAUNCHED_AWAITING_PROGRESS','VERIFIED_ACTIVE')
            and state.get('supply_stopped') is False and state.get('main_intake_stopped') is False,
            'unknown native source publication state')
    require(len(children) == 1 and children[0].command.count('--resume') == 1
            and '--stop-after' not in children[0].command
            and state.get('learner_pid') == children[0].process.pid and len(listing['MAIN']) == 1,
            'actual same-owned continuous learner/MAIN not published')
    return True


class Adapter(original.Adapter):
    def __init__(self, preflight, preflight_sha, source_review, source_review_sha):
        require(str(preflight) == PREFLIGHT and preflight_sha == PREFLIGHT_SHA,
                'unchanged original143-input preflight required')
        super().__init__(preflight, preflight_sha)
        self.source_review_path, self.source_review_sha = str(source_review), source_review_sha
        self.sample_times = []
        self.verify_source_review()

    def verify_source_review(self):
        from v33_source_binding_v1 import require_external_closure, validate_source_contract
        reads = ReadSet(original.REPO)
        body = reads.read(self.source_review_path, self.source_review_sha)['body']
        require(body.get('status') == 'passed_v33_source_bound_cutover_review_NOT_NATIVE'
                and body.get('route') == ROUTE and body.get('preflight_sha256') == PREFLIGHT_SHA
                and type(body.get('tests_exit_code')) is int and body['tests_exit_code'] == 0
                and body.get('native_launch_authorized') is False
                and body.get('formula_changed') is False, 'independent source-bound review absent')
        reads.read(body['test_log'], body['test_log_sha256']) if body.get('test_log_json') else reads.read(
            body['test_log'], body['test_log_sha256'], binary=True)
        reads.read(body['independent_review'], body['independent_review_sha256'], binary=True)
        binding = body['source_binding']
        require(type(binding) is dict and binding.get('status') == 'reviewed_v33_replacement_source_binding'
                and binding.get('route') == ROUTE and binding.get('namespace') == STREAM
                and binding.get('first_batch') == FIRST
                and binding.get('recovery_ready_sha256') == RECOVERY_READY_SHA
                and binding.get('old_source_failure_preserved') is True
                and canonical_sha(binding) == body['source_binding_sha256'], 'future source binding differs')
        validate_source_contract(binding)
        needed = IMPLEMENTATION_FILES | FILES
        require(needed <= body['inputs'].keys() and needed <= binding['inputs'].keys(),
                'complete source-bound helper/test closure required')
        require_external_closure(body['inputs'])
        require_external_closure(binding['inputs'])
        for name, expected in binding['inputs'].items():
            require(body['inputs'].get(name) == expected, 'review/binding dependency mismatch')
        reads.pins(body['inputs']); reads.pins(binding['inputs']); reads.finish()
        self.source_review = copy.deepcopy(body)
        self.source_binding = copy.deepcopy(binding)
        self.source_binding_sha = body['source_binding_sha256']
        return body

    def verify_components(self, bundle):
        super().verify_components(bundle)
        require(len(self.preflight['inputs']) == 143, 'original preflight coverage differs')
        self.verify_source_review()

    def snapshot(self):
        from check_v30_historical_source_cutover_v1 import check
        from recovery_collection_context_v2 import sample
        from v33_source_binding_v1 import bind_recovery
        from connected_learning_supervisor_v30 import checked_ready, fresh_main_ids
        from inspect_source_recovery_v1 import INCIDENT_PINS
        self.verify_source_review()
        reads = ReadSet(original.REPO)
        ref = reads.read(str(original.REF))
        settings = reads.read(ref['body']['spec'], ref['body']['spec_sha256'])['body']
        require(settings['version'] == 'connected-v30', 'old accepted V30 required')
        before = sample(original.REPO)['fields']
        require(before['spec'] == ref['body']['spec'] and before['status'] == 'DEGRADED_DATAFLOW'
                and before['supply_stopped'] is True and before['main_intake_stopped'] is False,
                'only honest exact historical failure route supported')
        for name, expected in INCIDENT_PINS.items():
            reads.read(name, expected)
        # A previous partial migration is never resumed/reclaimed.
        require(reads.absent(ROOT) and reads.absent(STREAM), 'new source/root namespace already exists')
        bound = bind_recovery()
        replacement = bound['ready']; proof = bound['proof']
        require(proof['status'] == 'VERIFIED_COMPLETED_COLLECTION_NOT_INSTALLED'
                and proof['source_cursor'] == FIRST and len(proof['windows']) == 4,
                'independent complete four-window replacement required')
        old_ready = original.read(original.RANDOM/'READY.json')
        require(settings['random_positive_bank'] == old_ready['bank']
                and settings['random_positive_bank_sha256'] == old_ready['manifest_sha256'],
                'old active random source differs from preserved492 bank')
        main_ready = checked_ready(Path(before['latest_main_ready']))
        main_identity = reads.read(before['latest_main_ready'])
        require(main_identity['body'] == main_ready, 'published MAIN READY raced audit check')
        new_audit = original.read(Path(replacement['audit']))
        old_audit = original.read(Path(settings['random_positive_audit']))
        pending_random = new_audit['normalized_views']-old_audit['normalized_views']
        require(type(pending_random) is int and pending_random >= 0, 'replacement views regressed')
        pending_main = len(fresh_main_ids(main_ready['bank'])-fresh_main_ids(settings['positive_bank']))
        listing = discover()
        require(all(len(listing[k]) == 1 for k in ('owner','learner','MAIN')), 'exact old worker ownership required')
        owner, learner, main = (listing[k][0] for k in ('owner','learner','MAIN'))
        require(learner.parent == main.parent == owner.process.pid
                and learner.process.pid == before['learner_pid']
                and str(ref['body']['spec']) in learner.command
                and '--resume' in learner.command and '--stop-after' not in learner.command,
                'exact same-owned continuous learner/MAIN required')
        runtime = check()  # Fresh numerical proof AFTER the expensive replacement verification.
        require(runtime['status'] == 'VERIFIED_V30_UPDATES_WITH_HISTORICAL_SOURCE_FAILURE'
                and runtime['LIVE'] > runtime['durable'], 'real advancing old runtime required')
        free = shutil.disk_usage(original.REPO).free/2**30
        require(free >= 16, 'current launch headroom below16GiB')
        now = time.monotonic()
        require(not self.sample_times or now >= self.sample_times[-1], 'disk sample clock regressed')
        if not self.sample_times or now-self.sample_times[-1] >= 5:
            self.sample_times = (self.sample_times+[now])[-3:]
            self.free_samples = (self.free_samples+[free])[-3:]
        markers = [original.OLD/'STOP_REQUEST', Path(ref['body']['out'])/'STOP_REQUEST',
                   original.SOURCE/'STOP_REQUEST', original.RANDOM/'STOP_REQUEST', Path(RECOVERY)/'STOP_REQUEST']
        original.pin_checks()
        health = dict(old_runtime_status=runtime['status'], old_source_status=before['status'],
            old_supply_stopped=True, old_incident_pins_verified=True,
            replacement_data_status=proof['status'], replacement_source_contract_verified=True,
            supervisors=len(listing['owner']), learners=len(listing['learner']),
            replacement_learners=len(listing['replacement']),
            failure=not reads.absent(str(original.OLD/'failure.json')),
            intake_stopped=before['main_intake_stopped'], collector_processes=len(listing['collector']),
            intake_processes=len(listing['intake']), random_status='ready_for_next_batch',
            random_next_batch=FIRST, pending_random_views=pending_random, pending_MAIN_paths=pending_main,
            stable_free_samples_GiB=list(self.free_samples), learner_elapsed_seconds=time.time()-learner.started,
            stop_marker_exists=any(not reads.absent(str(p)) for p in markers), all_pins_verified=True)
        require(sample(original.REPO)['fields'] == before, 'source locator raced strict snapshot')
        require(reads.read(str(original.REF), ref['sha256'])['body'] == ref['body'], 'REF raced strict snapshot')
        for worker in (owner, learner, main): worker.verify()
        require({k:[p.identity() for p in v] for k,v in discover().items()}
                == {k:[p.identity() for p in v] for k,v in listing.items()}, 'worker catalogue raced')
        reads.finish()
        self.workers = dict(owner=owner, learner=learner, MAIN=main)
        self.ref = ref['body']; self.recovery_ready = replacement
        self.frozen_main_ready = before['latest_main_ready']
        self.frozen_main_ready_sha = main_identity['sha256']
        self.latest_snapshot = dict(live_step=runtime['LIVE'], durable_step=runtime['durable'],
            owner=owner.identity(), ref_sha256=ref['sha256'], health=health)
        return self.latest_snapshot

    def validate_latest_parent(self):
        require(not any(discover().values()), 'old/new source workers remain')
        return super().validate_latest_parent()

    def capture_and_pin_origin_once(self, parent, source):
        from v33_source_cutover_origin_v1 import capture_origin
        from paired_learning_cd_gate_v1 import ORIGIN
        origin = capture_origin(self, parent, source)
        require(origin['parent']['checkpoint_sha256'] == parent['checkpoint_sha256'], 'origin lost final updates')
        ORIGIN.parent.mkdir(exist_ok=True)
        digest = original.publish(ORIGIN, origin)
        self.origin = origin
        return dict(parent_sha256=parent['checkpoint_sha256'], path=str(ORIGIN), sha256=digest)

    def freeze_technical_release(self, parent, origin, bundle):
        from v33_release_contract_v1 import RISK_SHA, accepted_risk
        from paired_learning_cd_gate_v1 import C_ANALYSIS_SHA
        import connected_learning_supervisor_v33_source_v1 as wrapper
        from v33_source_binding_v1 import initialize_stream
        self.verify_components(bundle)
        original.launch_headroom()
        before = ReadSet(original.REPO)
        before.read(self.frozen_main_ready, self.frozen_main_ready_sha); before.finish()
        fields = dict(rollout_teacher=self.parent_checkpoint,
            rollout_teacher_sha256=parent['checkpoint_sha256'], D_origin=origin['path'],
            D_origin_sha256=origin['sha256'], **self.preflight['registry_settings'])
        Path(ROOT).mkdir(exist_ok=False)
        require(original.publish(Path(BINDING), self.source_binding) == self.source_binding_sha,
                'published source binding SHA differs')
        initialize_stream(self.source_binding, self.source_binding_sha)
        native = wrapper.install(fields)
        self.source_native = native
        main_ready, random_ready = Path(self.frozen_main_ready), Path(STREAM)/'READY.json'
        cpu = native.cpu_check(main_ready, random_ready, Path(ROOT)/'round-000-CPU')
        self.verify_source_review()
        from recovery_source_binding_v1 import merge_pins
        inputs = merge_pins(self.preflight['inputs'], accepted_risk()[1], self.source_review['inputs'],
            self.source_binding['inputs'], {
                origin['path']:origin['sha256'], self.parent_checkpoint:parent['checkpoint_sha256'],
                self.preflight_path:self.preflight_sha, str(cpu):original.sha(cpu),
                BINDING:self.source_binding_sha, self.source_review_path:self.source_review_sha,
                self.frozen_main_ready:self.frozen_main_ready_sha,
                self.source_review['test_log']:self.source_review['test_log_sha256'],
                self.source_review['independent_review']:self.source_review['independent_review_sha256']})
        verification = ReadSet(original.REPO)
        verification.pins(inputs); verification.finish()
        release = dict(status='passed_v33_cutover_preflight', **fields, inputs=inputs,
            human_risk_receipt_sha256=RISK_SHA, historical_retention_canary_passed=False,
            accepted_preference_regression_risk=True, technical_preflight_passed=True,
            immutable_C_analysis_sha256=C_ANALYSIS_SHA, source_route=ROUTE,
            source_binding=BINDING, source_binding_sha256=self.source_binding_sha,
            source_review=self.source_review_path, source_review_sha256=self.source_review_sha)
        path = original.TRANSACTION/'release.json'
        digest = original.publish(path, release)
        fields.update(rollout_release=str(path), rollout_release_sha256=digest)
        native.install(fields)
        spec = native.prepare(0, main_ready, random_ready, cpu)
        original.publish(Path(ROOT)/'prepared.json', dict(spec=str(spec), main_ready=str(main_ready),
            random_ready=str(random_ready), source_binding_sha256=self.source_binding_sha))
        return dict(spec=str(spec), release=str(path), parent_sha256=parent['checkpoint_sha256'])

    def native_commission_once(self, release):
        original.launch_headroom()
        spawned_at = time.monotonic()
        self.native = self.source_native.loop.spawn([
            'scripts/connected_learning_supervisor_v33_source_v1.py', '--start'], Path(ROOT)/'supervisor.log')
        self.native_owned = original.OwnedProcess(self.native.pid, cwd=original.REPO,
            command=psutil.Process(self.native.pid).cmdline())
        settings = original.read(release['spec'])
        from v33_release_contract_v1 import validate
        validate(settings)
        out = Path(settings['out'])
        expected_ref = dict(out=str(out), spec=release['spec'], spec_sha256=original.sha(release['spec']),
            registered_step=settings['parent_step']+2, bank_manifest_sha256=settings['bank_sha256'])
        deadline = spawned_at+1800
        prestate_deadline = spawned_at+180
        while time.monotonic() < deadline:
            self.native_owned.verify()
            require(self.native.poll() is None and not (Path(ROOT)/'failure.json').exists(),
                    'source-bound native supervisor failed; no retry')
            # Atomic REF is published ONLY AFTER audit file+directory fsync.
            # Never read an O_EXCL audit merely because a partial file exists.
            current_ref = original.read(original.REF)
            listing = discover()
            state_path = Path(ROOT)/'state.json'
            require(not state_path.is_symlink(), 'native state symlink refused')
            # Recheck absence AFTER the actual catalogue. If state appeared
            # before a child was spawned, take the real published-state branch.
            if not state_path.exists():
                require(current_ref == self.ref and time.monotonic() < prestate_deadline,
                        'native pre-state deadline/REF differs')
                require(all(not listing[k] for k in ('owner','learner','MAIN','collector','intake'))
                        and len(listing['replacement']) == 1
                        and listing['replacement'][0].identity() == self.native_owned.identity(),
                        'native pre-state owner/child catalogue differs')
                prepared = original.read(Path(ROOT)/'prepared.json')
                require(prepared['spec'] == release['spec']
                        and prepared['source_binding_sha256'] == self.source_binding_sha
                        and original.sha(BINDING) == self.source_binding_sha
                        and original.sha(release['spec']) == expected_ref['spec_sha256'],
                        'native pre-state immutable preparation changed')
                validate(settings)  # Original release/origin/input checks, never fake runtime.
                time.sleep(2)
                continue
            state = original.read(state_path)
            ready = native_publication_ready(state,current_ref,expected_ref,self.ref,
                                             listing,self.native_owned.identity())
            if current_ref == expected_ref:
                path = out/'commissioning-audit.json'
                proof = original.read(path)
                require(proof['status'] == 'passed_native_V33_commissioning'
                        and proof['parent_sha256'] == release['parent_sha256']
                        and proof['spec_sha256'] == expected_ref['spec_sha256']
                        and proof['updates'] == 2 and proof['AdamW_states'] == 71
                        and proof['accepted_native_updates_preserved'] is True,
                        'source-bound native commission proof differs')
                from balanced_rollout_preferences_v33 import numerical_gate
                numerical_gate(proof['metrics'])
                metrics = proof['metrics']; counts = metrics['connected_consumption']
                require(all(counts[k] == 1 for k in ('retained','random','new_retained','new_random'))
                        and metrics['rollout_teacher_sha256'] == settings['rollout_teacher_sha256']
                        and metrics['rollout_ownership_registry_sha256'] == settings['rollout_ownership_registry_sha256']
                        and proof['D_origin_sha256'] == settings['D_origin_sha256'],
                        'native commission source/history metrics differ')
                checkpoint = proof['checkpoint']; name = checkpoint['file']
                require(Path(name).name == name and name not in ('.','..')
                        and checkpoint['step'] == settings['parent_step']+2
                        and original.sha(out/name) == checkpoint['sha256'], 'native checkpoint bytes differ')
                require(original.read(original.REF) == expected_ref, 'native REF changed after proof')
                if ready:
                    # The pinned native writer atomically replaces the manifest
                    # once on --resume startup. Sample its coherent content only
                    # AFTER the actual owned continuous process is published;
                    # this sample is NOT runtime/immutable-input verification.
                    # No long-lived ReadSet spans checkpointed -> training.
                    initial = original.read(out/'manifest.json')
                    require(checkpoint in initial['checkpoints'] and
                            initial['contract']['inputs'].get(release['spec']) == expected_ref['spec_sha256'],
                            'native startup checkpoint/spec contract differs')
                    if initial.get('status') == 'checkpointed':
                        require(initial.get('stop_reason') == 'smoke_complete'
                                and initial.get('optimizer_steps') == settings['parent_step']+2,
                                'not the exact native checkpointed startup')
                        require(time.monotonic() < deadline, 'native initialization exceeded original deadline')
                        time.sleep(2)
                        continue
                    require(initial.get('status') == 'training', 'unknown native manifest publication state')
                    reads = ReadSet(original.REPO)
                    manifest = reads.read(str(out/'manifest.json'))['body']
                    require(manifest.get('status') == 'training' and checkpoint in manifest['checkpoints']
                            and manifest['contract']['inputs'].get(release['spec']) == expected_ref['spec_sha256'],
                            'native training checkpoint/spec contract differs')
                    reads.pins(manifest['contract']['inputs']); reads.finish()
                    require(original.read(original.REF) == expected_ref, 'native REF changed after final proof')
                    require(time.monotonic() < deadline, 'native publication exceeded original deadline')
                    return dict(passed=True, from_parent_sha256=proof['parent_sha256'],
                                accepted_native_updates_preserved=True)
            time.sleep(2)
        raise TimeoutError('source-bound native commission timed out; preserve/no retry')

    def start_continuous_and_verify_advance(self, proof):
        from check_connected_runtime_v33 import check
        from v33_release_contract_v1 import validate
        deadline = time.monotonic()+300
        first = None
        while time.monotonic() < deadline:
            self.native_owned.verify()
            require(self.native.poll() is None and not (Path(ROOT)/'failure.json').exists(), 'new supervisor failed')
            state = original.read(Path(ROOT)/'state.json')
            require(state.get('supply_stopped') is False and state.get('main_intake_stopped') is False,
                    'new source/intake failed')
            ref = original.read(original.REF)
            settings = original.read(ref['spec']); validate(settings)
            require(original.sha(BINDING) == self.source_binding_sha
                    and original.read(Path(ROOT)/'prepared.json')['source_binding_sha256'] == self.source_binding_sha,
                    'native source binding changed')
            if state['status'] == 'LAUNCHED_AWAITING_PROGRESS':
                time.sleep(5); continue
            require(state['status'] == 'VERIFIED_ACTIVE', 'unknown native state; no generic pending')
            try:
                current = check()
            except ValueError as error:
                if str(error) != 'awaiting advancing native V33 minute': raise
                time.sleep(5); continue
            if first is None:
                first = current['LIVE']; time.sleep(65); continue
            require(current['LIVE'] > first, 'native V33 not advancing across minutes')
            return dict(verified_advancing=True, **current)
        raise TimeoutError('source-bound advancing minute proof absent; no retry')
