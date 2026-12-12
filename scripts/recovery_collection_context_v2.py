"""Versioned source-locator boundary for a disposable recovery worker.

No collector/controller/CLI/launch. A coherent state file is read separately at
each endpoint; ONLY listed source/round/identity/stop fields must remain equal.
Unrelated minute metrics may advance. This is not runtime or process proof.
"""
from pathlib import Path

import recovery_collection_context_v1 as previous
from frozen_source_context_v1 import capture, state
from recovery_source_binding_v1 import REF, merge_pins, repository_pins
from source_exclusion_inventory_v1 import InventoryReads, discovery
from v33_phase_evidence_v3 import ReadSet, require

ROOT_STATE = previous.ROOT_STATE
FIELDS = ('status', 'round', 'spec', 'pid', 'learner_pid', 'latest_main_ready',
          'latest_random_ready', 'active_random_bank', 'collector_pid', 'intake_pid',
          'supply_stopped', 'main_intake_stopped')
FIXED = {
    'scripts/recovery_collection_context_v1.py':
        '86db0544b2bc34b7cf548227950527a7857814f677e173c4a1c43128b94ce9a1',
    'tests/test_recovery_collection_context_v1.py':
        'ce1f4fa26503bd467d4ea6d1946cf6c20c3b1aac5af7c8dfbfe1eaa632d17dbe',
}


def projection(body):
    require(type(body) is dict and all(k in body for k in FIELDS), 'source locator fields missing')
    for key in ('round', 'pid', 'learner_pid'):
        require(type(body[key]) is int and body[key] >= (0 if key == 'round' else 1),
                'invalid source locator identity field')
    for key in ('supply_stopped', 'main_intake_stopped'):
        require(type(body[key]) is bool, 'invalid source stop flag')
    for key in ('collector_pid', 'intake_pid'):
        require(body[key] is None or (type(body[key]) is int and body[key] > 0),
                'invalid recorded source-worker identity')
    require(type(body['status']) is str and bool(body['status']), 'source status missing')
    for key in ('spec', 'latest_main_ready', 'latest_random_ready', 'active_random_bank'):
        value = body[key]
        require(type(value) is str and bool(value) and not Path(value).is_absolute()
                and '..' not in Path(value).parts, 'invalid source locator path')
    # Actual kernel ownership is NOT inferred from these recorded PID fields.
    return {key: body[key] for key in FIELDS}


def sample(root):
    reads = ReadSet(root)
    value = reads.read(ROOT_STATE)
    result = projection(value['body'])
    reads.finish()  # Refuse in-read replacement, malformed/unsafe files.
    return dict(fields=result, sha256=value['sha256'])


def refresh_current(root, registry, registry_sha):
    root = Path(root)
    require(root == Path.cwd().resolve(), 'explicit repository cwd required')
    inventory = discovery()
    stable = ReadSet(root)
    ref_value = stable.read(REF)
    ref = ref_value['body']
    settings = stable.read(ref['spec'], ref['spec_sha256'])['body']
    require(settings.get('version') == 'connected-v30', 'accepted V30 source spec required')
    before = sample(root)
    require(before['fields']['spec'] == ref['spec'], 'source locator/REF spec differs')
    current = capture(ref['spec'], ref['spec_sha256'], registry, registry_sha)
    reads = InventoryReads()
    rows = previous.accepted_rows(reads, before['fields']['latest_main_ready'])
    for name, expected in FIXED.items():
        reads.read(name, 'frozen_context_implementation', expected, json_body=False)
    for name in ('scripts/recovery_collection_context_v2.py', 'tests/test_recovery_collection_context_v2.py'):
        reads.read(name, 'locator_boundary_implementation', json_body=False)
    from rf_knots.embedding_normalization import fast_normalize_global_view as normalize
    context = {key: set(value) for key, value in current['context'].items()}
    for row in rows:
        context['known'].add(normalize(*state(row['instance'])))
    pins = repository_pins(root, merge_pins(current['inputs'], reads.pins))
    require(REF not in pins and ROOT_STATE not in pins, 'mutable source input refused')
    stable.pins(pins)
    reads.finish()
    require(discovery() == inventory, 'protected inventory changed during refresh')
    stable.finish()  # Strict REF/spec/immutable pins, NEVER whole long-lived state.
    require(discovery() == inventory, 'protected inventory changed after refresh')
    after = sample(root)
    require(before['fields'] == after['fields'], 'source locator boundary changed')
    # Final REF sample also refuses normal hourly publication, not generic pending.
    require(stable.read(REF, ref_value['sha256'])['body'] == ref, 'REF boundary changed')
    return dict(context=context, inputs=pins, boundary=dict(
        REF_sha256=ref_value['sha256'], source_before=before, source_after=after,
        checked_fields=list(FIELDS), endpoint_equality_only=True,
        runtime_verified=False, collection_authorized=False,
        limitation='Endpoint source-field equality, not continuous ABA/ownership/process health proof. No old source failure is waived.'))


class BatchContext(previous.BatchContext):
    """Preserves504 cursor/roster/window rules, changes ONLY refresh boundary.

    Explicit version choice; the frozen504 implementation remains unchanged.
    No global monkeypatching of its refresh function is used.
    """
    def before_generation(self, batch):
        require(not self.poisoned and batch == self.next_batch and batch < self.end,
                'one-shot consecutive generation cursor required')
        self.poisoned = True
        if batch > 1605 and (batch-1605) % 4 == 0:
            require(batch-4 in self.committed_windows,
                    'previous FULL window must be independently committed before collection')
        self.append_rosters()
        require(len(self.roster_pins) == batch-1605, 'every preceding supply roster required')
        fresh = refresh_current(self.root, self.registry, self.registry_sha)
        context = {key: set(value) for key, value in fresh['context'].items()}
        if self.context is not None:
            require(context['groups'] == self.context['groups'] and
                    context['protected'] == self.context['protected'], 'protection changed; new review required')
        self.known.update(context['known'])
        context['known'] = set(self.known)
        require(REF not in fresh['inputs'] and ROOT_STATE not in fresh['inputs'],
                'mutable locator cannot become persistent bank input')
        self.pins = merge_pins(self.pins, fresh['inputs'], self.roster_pins)
        self.context = context
        self.last_boundary = fresh['boundary']


# Reuses504's effective shallow generator, BOTH registry consumers and exact
# reverse-order restoration. It calls context.generate(), hence this override.
installed = previous.installed
