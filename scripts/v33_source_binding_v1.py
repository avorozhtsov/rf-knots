"""Explicit replacement-source boundary. Never rewrites the failed v30 source.

Read-only binding/novelty API; no launch, stop, observer or native permission.
The bounded recovery source is immutable. Future windows belong to a separate
namespace and must start at1621 with all old and recovery rosters excluded.
"""
from pathlib import Path
import hashlib
import json

from frozen_source_context_v1 import capture, state
from recovery_collection_context_v1 import accepted_rows
from recovery_source_binding_v1 import merge_pins, repository_pins
from source_exclusion_inventory_v1 import InventoryReads
from v33_phase_evidence_v3 import ReadSet, require

RECOVERY = 'artifacts/random-TRAIN-recovery-v1-staged'
STREAM = 'artifacts/random-TRAIN-stream-v33'
ROOT = 'artifacts/connected-learning-live-v33'
REF = 'artifacts/continuous-r2-current-training.json'
FIRST = 1621
RECOVERY_PROTOCOL = 'artifacts/random-TRAIN-recovery-protocol-v1/PLAN.json'
RECOVERY_PROTOCOL_SHA = '7fcf8e749a0486c95eac19616bf341cdd68a049ab18ebeaefd36a86ba8711a41'
PREFLIGHT = 'artifacts/v33-integration-preflight-v1/report.json'
PREFLIGHT_SHA = '6e20ba28832ccf8fd18c31d47477ba5d68121ffada87be663ba7b66db6ab7b26'
REGISTRY = 'artifacts/rollout-ownership-v33-staged-001/registry.json'
REGISTRY_SHA = 'd551d402386f261332f03f07cd11094d8b0ad101d7f45eae1c05b3262652bfbd'
RECOVERY_READY_SHA = 'f4293594837f5d6eae6d3e0293788c6627cc33f469d4d5ad6a0b164b2a307c6d'
RECOVERY_BANK_SHA = '95fe16f0df56c0ac6a063555c54e4ee5fea4c48c7b7f9a86f162fc4c5f483d2f'
RESOURCES = dict(process_cpu_seconds=1725,absolute_wall_seconds=3600,
    rss_limit_bytes=8*2**30,rss_sample_seconds=15,descendants_forbidden=True,windows_per_child=1)
SOURCE_CONTRACT = dict(minimum_solved_views=8,maximum_CPU_per_solved_view=300,
    batches=4,all_batches_count=True,search_simulations=16,search_CPU_per_condition=20,
    seed=20261023460,weights=[10,1000],seeds=[20261023461,20261023462],min_strands=3,
    min_depth=4,max_depth=8,max_strands=6,generation_CPU=30,
    generation_opportunities=256,roots_per_batch=4)
IMPLEMENTATION_FILES = frozenset({
    'scripts/verify_recovery_collection_v1.py',
    'tests/test_verify_recovery_collection_v1.py',
    'scripts/v33_source_binding_v1.py','tests/test_v33_source_binding_v1.py',
    'scripts/v33_source_bootstrap_v1.py','tests/test_v33_source_bootstrap_v1.py',
    'scripts/collect_connected_learning_v33_source_v1.py',
    'tests/test_collect_connected_learning_v33_source_v1.py',
    'scripts/connected_learning_source_loop_v33_v1.py',
    'scripts/connected_learning_supervisor_v33_source_v1.py',
    'tests/test_connected_learning_supervisor_v33_source_v1.py',
    'scripts/check_v30_historical_source_cutover_v1.py',
    'tests/test_check_v30_historical_source_cutover_v1.py',
    'scripts/v33_replacement_cutover_guards_v1.py',
    'scripts/v33_replacement_cutover_transaction_v1.py',
    'tests/test_v33_replacement_cutover_guards_v1.py',
    'scripts/v33_replacement_cutover_guards_v2.py',
    'scripts/v33_replacement_cutover_transaction_v2.py',
    'tests/test_v33_replacement_cutover_guards_v2.py',
    'scripts/prepare_v33_source_cutover_v1.py',
    'tests/test_prepare_v33_source_cutover_v1.py',
    'scripts/prepare_v33_source_cutover_v2.py',
    'tests/test_prepare_v33_source_cutover_v2.py',
})


def validate_source_contract(body):
    require(type(body) is dict and body.get('status') == 'reviewed_v33_replacement_source_binding'
            and body.get('route') == 'direct_degraded_v30_to_v33'
            and body.get('namespace') == STREAM and body.get('first_batch') == FIRST
            and body.get('recovery_ready_sha256') == RECOVERY_READY_SHA
            and body.get('old_source_failure_preserved') is True
            and body.get('resources') == RESOURCES and body.get('source_contract') == SOURCE_CONTRACT,
            'exact replacement-source/generation/search/resource contract required')
    for key,expected in (('resources',RESOURCES),('source_contract',SOURCE_CONTRACT)):
        require(all(type(body[key][name]) is type(value) for name,value in expected.items()),
                'source contract field types differ')
    return body


def require_external_closure(inputs,root=None):
    """Reuse the independently frozen recovery closure, not dynamic self-hash.

    A later external review must additionally pin every new implementation/test.
    The original185 pins include installed(), its tests and the full helpers.
    """
    stable=ReadSet(Path.cwd().resolve() if root is None else Path(root))
    protocol=stable.read(RECOVERY_PROTOCOL,RECOVERY_PROTOCOL_SHA)['body']
    required=protocol['reviewed_inputs']
    require(IMPLEMENTATION_FILES <= inputs.keys()
            and inputs.get(RECOVERY_PROTOCOL) == RECOVERY_PROTOCOL_SHA,
            'new implementation/tests and exact independently reviewed protocol required')
    for name,digest in required.items():
        require(inputs.get(name) == digest,'missing/changed externally reviewed helper: '+name)
    require(REF not in inputs and ROOT+'/state.json' not in inputs,
            'mutable locator cannot enter immutable closure')
    stable.pins(repository_pins(stable.root,inputs))
    stable.finish()


def complete_cursor(first, next_batch, completed):
    require(type(first) is int and first == FIRST and type(next_batch) is int
            and next_batch >= first and (next_batch-first) % 4 == 0,
            'complete four-batch cursor relative to1621 required')
    require(type(completed) is list and len(completed) == (next_batch-first)//4,
            'full consecutive source history required')
    for offset, entry in enumerate(completed):
        start = first+4*offset
        require(entry.get('first_batch') == start and entry.get('last_batch') == start+3
                and type(entry.get('bank_sha256')) is str
                and len(entry['bank_sha256']) == 64, 'source window gap/duplicate')


def roster_paths(namespace, first, end):
    actual = tuple(sorted(str(p) for p in Path(namespace).glob('batch-*/supply.json')))
    expected = tuple(f'{namespace}/batch-{i:06d}/supply.json' for i in range(first,end))
    require(actual == expected, 'every preceding successful/failed/partial roster required')
    return actual


def bind_recovery():
    """Full persisted-content verification, NOT live health or installation."""
    from verify_recovery_collection_v1 import verify
    proof = verify(Path.cwd().resolve())
    require(proof['final_bank_sha256'] == RECOVERY_BANK_SHA
            and proof['source_cursor'] == FIRST, 'exact reviewed replacement bank required')
    reads = InventoryReads()
    ready = reads.read(RECOVERY+'/READY.json', 'replacement_READY', RECOVERY_READY_SHA)
    reads.finish()
    return dict(status='BOUND_COMPLETED_REPLACEMENT_NOT_INSTALLED', ready=ready,
                proof=proof, old_source_failure_preserved=True,
                source_recovery_authorized=False, native_launch_authorized=False)


def initialize_stream(source_binding,expected_sha):
    """One-shot metadata initialization; caller must already prove clean stop.

    Does NOT launch/generate/search/replay/train or write old source/REF/origin.
    Partial initialization remains permanent evidence and cannot be retried.
    """
    from v33_cutover_artifacts_v1 import MetadataDirectory
    raw=(json.dumps(source_binding,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    require(hashlib.sha256(raw).hexdigest() == expected_sha,'exact reviewed source binding required')
    validate_source_contract(source_binding)
    require_external_closure(source_binding['inputs'])
    root=Path.cwd().resolve();reads=ReadSet(root)
    require(reads.absent(STREAM),'new source namespace required; never retry initialization')
    bound=bind_recovery();reads.finish()
    directory_path=root/STREAM
    directory_path.mkdir(exist_ok=False)
    with MetadataDirectory(directory_path) as directory:
        directory.publish_once('STARTED.json',dict(status='INITIALIZED_SOURCE_NOT_NATIVE',
            source_binding_sha256=expected_sha,first_batch=FIRST,
            recovery_ready_sha256=RECOVERY_READY_SHA,no_automatic_retry=True))
        try:
            ready=bound['ready']
            directory.publish_once('manifest.json',dict(status='ready_for_next_batch',
                next_batch=FIRST,current_bank=ready['bank'],current_audit=ready['audit'],completed=[],
                predecessor_namespace=RECOVERY,predecessor_ready_sha256=RECOVERY_READY_SHA,
                source_binding_sha256=expected_sha))
            directory.publish_once('READY.json',ready)
        except BaseException as error:
            try:
                directory.publish_once('FAILED.json',dict(status='SOURCE_INITIALIZATION_FAILED_REVIEW',
                    error=repr(error)[:2048],no_automatic_retry=True))
            except BaseException:
                pass
            raise
    return str(Path(STREAM)/'READY.json')


def refresh_generation(batch):
    """Bind current accepted V33 banks and ALL prior rosters BEFORE generation.

    Includes MAIN published ahead of the active spec. No mutable REF/state hash
    becomes a bank dependency. Endpoint equality is not continuous ownership.
    Refuses normal handoff races; there is no retry or stale-context fallback.
    """
    require(type(batch) is int and batch >= FIRST, 'future source cursor required')
    root = Path.cwd().resolve()
    stable = ReadSet(root)
    ref = stable.read(REF)
    settings = stable.read(ref['body']['spec'],ref['body']['spec_sha256'])['body']
    require(settings.get('version') == 'connected-v33', 'accepted native V33 spec required')
    locator_path = ROOT+'/state.json'
    def locator():
        short = ReadSet(root)
        body = short.read(locator_path)['body']
        fields = ('status','round','spec','learner_pid','latest_main_ready',
                  'latest_random_ready','active_random_bank','supply_stopped',
                  'main_intake_stopped')
        require(all(k in body for k in fields), 'complete source locator required')
        require(body['status'] in ('VERIFIED_ACTIVE','LAUNCHED_AWAITING_PROGRESS')
                and body['supply_stopped'] is False and body['main_intake_stopped'] is False
                and body['spec'] == ref['body']['spec'], 'V33 source locator not accepted')
        short.finish()
        return {k:body[k] for k in fields}
    before = locator()
    frozen = capture(ref['body']['spec'],ref['body']['spec_sha256'],REGISTRY,REGISTRY_SHA)
    reads = InventoryReads()
    current_rows = accepted_rows(reads,before['latest_main_ready'])
    from rf_knots.embedding_normalization import fast_normalize_global_view as normalize
    context = {k:set(value) for k,value in frozen['context'].items()}
    for row in current_rows:
        context['known'].add(normalize(*state(row['instance'])))
    recovery_rosters = roster_paths(RECOVERY,1605,FIRST)
    own_rosters = roster_paths(STREAM,FIRST,batch)
    for path in recovery_rosters+own_rosters:
        roster = reads.read(path,'prior_novelty_roster')
        require(type(roster.get('rows')) is list, 'invalid prior roster')
        for row in roster['rows']:
            context['known'].add(normalize(*state(row['witness']['start'])))
    for path in ('scripts/v33_source_binding_v1.py','tests/test_v33_source_binding_v1.py'):
        reads.read(path,'source_binding_implementation',json_body=False)
    inputs = repository_pins(root,merge_pins(frozen['inputs'],reads.pins))
    require(REF not in inputs and locator_path not in inputs,'mutable dependency refused')
    stable.pins(inputs)
    reads.finish();stable.finish()
    require(roster_paths(RECOVERY,1605,FIRST) == recovery_rosters
            and roster_paths(STREAM,FIRST,batch) == own_rosters
            and locator() == before,'source/roster boundary changed')
    require(stable.read(REF,ref['sha256'])['body'] == ref['body'],'REF changed')
    return dict(context=context,inputs=inputs,batch=batch,
        boundary=dict(REF_sha256=ref['sha256'],source_fields=before,
                      endpoint_equality_only=True,runtime_verified=False))
