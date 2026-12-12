"""Staged dedicated worker payload, NOT a launchable CLI/controller.

The future parent must enforce aggregate CPU/wall/disk/ownership and validate a
reviewed immutable protocol BEFORE calling this payload in one fresh child.
No RF work is performed on import. Existing source/learner files are untouched.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

DEPENDENCIES = {
    'scripts/recovery_worker_limits_v1.py':'cbe750ba44065a603fbc5ff373cfcfcad4b7a5034752ea80d4901a7ee60bb214',
    'tests/test_recovery_worker_limits_v1.py':'a27c1c8ed7b0af0871572ae1f10c196748eda21444fec6bc0541d671214b378c',
    'scripts/v33_cutover_artifacts_v1.py':'54e8cd28a416ed528394770ab477988971825d06bac54d056fd708a43a8007fe',
    'tests/test_v33_cutover_artifacts_v1.py':'b925a6ca16e1bf5acee4444a823af8ea338ff6fd0c532ca593d816e99d3aa2fd',
    'scripts/recovery_collection_context_v2.py':'77935d1b5abaa03cf45d62b5c8533f2edf0181ace9e688af6974ae0bd12ba10d',
    'tests/test_recovery_collection_context_v2.py':'2404a89a3b42bc22446aec618d1e883b849bf260631fc913709d256d03ceb8b8',
}
WORKER_INPUTS = {'scripts/recovery_collector_worker_v1.py','tests/test_recovery_collector_worker_v1.py'}


def verify_worker_limit(root, arguments, limit):
    """Reject direct payload calls without the actual bootstrap process cap."""
    import resource
    from recovery_worker_limits_v1 import WORKER
    from v33_phase_evidence_v3 import require
    require(Path(sys.argv[0]) == root/'scripts'/WORKER,
            'payload only in the dedicated worker process')
    cpu = limit.get('hard_cpu_seconds')
    require(limit.get('status') == 'INSTALLED_PROCESS_CPU_LIMIT_NOT_RECOVERY'
            and limit.get('pid') == os.getpid() and limit.get('parent_pid') == os.getppid()
            and type(cpu) is int and 0 < cpu < arguments['total_cpu']
            and limit.get('soft_cpu_seconds') == cpu
            and resource.getrlimit(resource.RLIMIT_CPU) == (cpu,cpu),
            'actual worker CPU cap/parent readback differs')


def run_payload(root, arguments, *, control, expected_parent_pid, worker_cpu_seconds, reviewed_inputs):
    """Install process CPU bound before heavy imports, then one-shot payload.

    No main/CLI yet: parent limit handshake, aggregate resources and scheduling
    are still required. In particular this function is NOT execution authority.
    """
    from recovery_worker_limits_v1 import install_cpu_limit
    limit = install_cpu_limit(worker_cpu_seconds, expected_parent_pid=expected_parent_pid, root=root)
    from recovery_source_binding_v1 import bind
    binding = bind(Path(root), **arguments)
    if worker_cpu_seconds >= arguments['total_cpu']:
        raise ValueError('explicit controller CPU reserve required')
    return collect_bound(root, arguments, binding, control=control, limit=limit,reviewed_inputs=reviewed_inputs)


def collect_bound(root, arguments, binding, *, control, limit, reviewed_inputs):
    """Concrete original collect(4) loop with immutable per-batch evidence.

    Called only by the future reviewed bootstrap after fresh503 binding. The
    binding is evidence, not launch permission. No retry/resume/salvage path.
    """
    import recovery_collection_context_v2 as contexts
    from recovery_source_binding_v1 import REF, merge_pins, repository_pins
    from v33_cutover_artifacts_v1 import MetadataDirectory, OneShotJournal
    from v33_phase_evidence_v3 import ReadSet, require
    from inspect_source_recovery_v1 import INCIDENT_PINS
    root = Path(root)
    require(root == Path.cwd().resolve(), 'explicit repository cwd required')
    verify_worker_limit(root,arguments,limit)
    namespace = Path(arguments['namespace'])
    report = binding['report']
    require(report['status'] == 'BOUND_INITIAL_RECOVERY_SOURCE_NOT_EXECUTION'
            and report['namespace'] == str(namespace) and report['source_cursor'] == 1605
            and report['search_version'] == 'verified_reduction_search_v28'
            and report['stop_on_first_failed_window'] is True, 'fresh canonical incident binding required')
    windows = arguments['windows']
    require(type(windows) is int and 1 <= windows <= 4 and len(report['windows']) == windows,
            'exact prospective window count required')
    for index, value in enumerate(report['windows']):
        require(value['first_batch'] == 1605+4*index and value['last_batch'] == 1608+4*index,
                'fixed nonoverlapping window schedule required')
    # Instantiate the existing validated cursor class before creating any files.
    contexts.BatchContext(root, str(namespace), arguments['registry'], arguments['registry_sha'], 4*windows)
    control = Path(control)
    require(control.is_absolute() and control.parent == root/'artifacts'
            and control.name.startswith('random-TRAIN-recovery-control-')
            and control != root/namespace and not control.is_relative_to(root/namespace)
            and not (root/namespace).is_relative_to(control), 'separate explicit control directory required')
    reads = ReadSet(root)
    require(type(reviewed_inputs) is dict and set(reviewed_inputs) == WORKER_INPUTS
            and all(type(h) is str and len(h)==64 and all(c in '0123456789abcdef' for c in h)
                    for h in reviewed_inputs.values()), 'explicit externally reviewed worker/test SHAs required')
    code_pins = merge_pins(DEPENDENCIES,reviewed_inputs)
    reads.pins(code_pins)
    reads.pins(repository_pins(root, binding['inputs']))
    require(reads.absent(str(namespace)), 'new namespace required, no retry/resume')
    old_ready = 'artifacts/random-TRAIN-stream-v30/READY.json'
    ready = reads.read(old_ready, INCIDENT_PINS[old_ready])['body']
    reads.finish()
    with MetadataDirectory(control) as directory:
        require(not any(control.iterdir()), 'fresh empty worker control directory required')
        # Exclusive STARTED is permanent even if mkdir/PLAN/fsync/collection fails.
        journal = OneShotJournal(directory, 'bounded-random-recovery-worker-v1')
        try:
            # Mutable REF is INITIAL boundary evidence, not a bank dependency.
            immutable = merge_pins(repository_pins(root,
                {p:h for p,h in binding['inputs'].items() if p != REF}),code_pins)
            plan_sha = directory.publish_once('WORKER_PLAN.json', dict(
                schema='bounded-recovery-worker-plan-v1', arguments=arguments,
                initial_binding=report, immutable_inputs=immutable, CPU_limit=limit,
                total_limits_enforced=False, source_recovery_authorized=False))
            plan_name = str((control/'WORKER_PLAN.json').relative_to(root))

            class JournaledContext(contexts.BatchContext):
                def before_generation(self, batch):
                    super().before_generation(batch)
                    self.pins = merge_pins(self.pins, immutable, {plan_name:plan_sha})
                    body = dict(batch=batch, inputs=self.pins, boundary=self.last_boundary,
                        context_sha256={k:hashlib.sha256(json.dumps(sorted(v)).encode()).hexdigest()
                                        for k,v in self.context.items()},
                        no_automatic_retry=True, source_recovery_authorized=False)
                    digest = directory.publish_once(f'context-{batch:06d}.json', body)
                    # Failure of either durable write refuses BEFORE generation.
                    journal.event('BATCH_CONTEXT_BOUND', dict(batch=batch, context_sha256=digest))

            context = JournaledContext(root, str(namespace), arguments['registry'], arguments['registry_sha'],4*windows)
            # Do not reconstruct/resume an existing or partially initialized source.
            (root/namespace).mkdir(parents=False, exist_ok=False)
            with MetadataDirectory(root/namespace) as source:
                source.publish_once('manifest.json', dict(status='ready_for_next_batch', next_batch=1605,
                    current_bank=ready['bank'],current_audit=ready['audit'],completed=[],
                    incident_manifest_sha256=INCIDENT_PINS['artifacts/random-TRAIN-stream-v30/manifest.json']))
            with contexts.installed(context) as pipeline:
                for index in range(windows):
                    first = 1605+4*index
                    journal.event('WINDOW_BEGIN', dict(first_batch=first, last_batch=first+3))
                    pipeline.collect(namespace, Path(ready['bank']),Path(ready['audit']),4)
                    # Checks failed/partial/yield/audit/READY; first failure exits.
                    context.commit_completed_window()
                    journal.event('WINDOW_COMMITTED', dict(first_batch=first,last_batch=first+3))
            require(context.next_batch == 1605+4*windows and not context.poisoned,
                    'scheduled collection not complete')
            result = dict(status='COMPLETED_FIXED_COLLECTION_NOT_SOURCE_HEALTH',
                fixed_windows=windows,next_batch=context.next_batch,namespace=str(namespace),
                no_automatic_retry=True, source_recovery_authorized=False,
                native_launch_authorized=False, runtime_verified=False, total_limits_enforced=False)
            journal.event('WORKER_PAYLOAD_COMPLETED',result)
            directory.publish_once('WORKER_COMPLETED.json',result)
            return result
        except BaseException as original:
            # Parent must additionally handle SIGKILL/CPU death (cannot reach here).
            try:
                directory.publish_once('WORKER_FAILED.json',dict(status='WORKER_FAILED_REVIEW_REQUIRED',
                    error_type=type(original).__name__,error=str(original)[:1024],
                    no_automatic_retry=True,source_recovery_authorized=False))
            except BaseException:
                pass  # Never replace the actual collection/evidence failure.
            raise
