"""Staged per-generation integration, NOT an execution entrypoint.

Refreshes current accepted roots and binds every new supply roster before the
next generation. Installs the existing shallow generator and BOTH independent
registry consumers in a disposable single-threaded collector worker only.
No CLI, namespace initialization, watchdog, launch or recovery authorization.
"""
from contextlib import contextmanager
from pathlib import Path

from frozen_source_context_v1 import capture, state
from recovery_source_binding_v1 import REF, merge_pins, repository_pins
from source_exclusion_inventory_v1 import InventoryReads, discovery
from inspect_source_recovery_v1 import INCIDENT_PINS
from v33_phase_evidence_v3 import ReadSet, require

ROOT_STATE = 'artifacts/connected-learning-live-v30/state.json'


def accepted_rows(reads, ready_path):
    """SHA-bound published audit evidence; NOT a fresh geometric replay proof."""
    ready = reads.read(ready_path, 'accepted_READY')
    bank = Path(ready['bank'])
    manifest = reads.read(bank/'manifest.json', 'accepted_manifest', ready['manifest_sha256'])
    audit = reads.read(ready['audit'], 'accepted_audit', ready['audit_sha256'])
    require(audit.get('status') == 'passed_data_only' and
            audit.get('manifest_sha256') == ready['manifest_sha256'], 'accepted audit binding differs')
    entries = manifest.get('paths')
    require(type(entries) is list and entries, 'accepted nonempty path bank required')
    names = set()
    rows = []
    for entry in entries:
        name = entry['file']
        require(type(name) is str and Path(name).name == name and name not in ('.', '..')
                and name not in names, 'invalid accepted bank row')
        names.add(name)
        rows.append(reads.read(bank/name, 'accepted_row', entry['sha256']))
    return rows


def refresh_current(root, registry, registry_sha):
    """Concrete read-only refresh; includes published MAIN ahead of active spec.

    Historical incident inventory is still fixed by capture(); new recovery
    rosters are separately maintained by BatchContext. REF or publication races
    refuse, never silently use a stale133/initial-only context.
    """
    root = Path(root)
    require(root == Path.cwd().resolve(), 'explicit repository cwd required')
    inventory = discovery()
    stable = ReadSet(root)
    ref = stable.read(REF)['body']
    spec = stable.read(ref['spec'], ref['spec_sha256'])['body']
    require(spec.get('version') == 'connected-v30', 'accepted V30 source spec required')
    current = capture(ref['spec'], ref['spec_sha256'], registry, registry_sha)
    # State is a locator only. Audit and every row are bound independently.
    locator = stable.read(ROOT_STATE)['body']
    require(type(locator.get('latest_main_ready')) is str, 'published MAIN locator missing')
    reads = InventoryReads()
    rows = accepted_rows(reads, locator['latest_main_ready'])
    for name in ['scripts/recovery_collection_context_v1.py',
                 'tests/test_recovery_collection_context_v1.py']:
        reads.read(name, 'collection_context_code', json_body=False)
    from rf_knots.embedding_normalization import fast_normalize_global_view as normalize
    context = {k: set(v) for k, v in current['context'].items()}
    for row in rows:
        context['known'].add(normalize(*state(row['instance'])))
    pins = repository_pins(root, merge_pins(current['inputs'], reads.pins))
    # Advancing locators are boundary evidence, NEVER bank/contract inputs:
    # the original collector rehashes contract.inputs after all searches.
    boundary = {REF: stable.read(REF)['sha256'], ROOT_STATE: stable.read(ROOT_STATE)['sha256']}
    # REF/spec pins and both discovery boundaries bracket the whole operation.
    stable.pins(pins)
    require(discovery() == inventory, 'protected inventory changed during refresh')
    reads.finish()
    stable.finish()
    require(discovery() == inventory, 'protected inventory changed after refresh')
    return dict(context=context, inputs=pins, boundary=boundary)


class BatchContext:
    """One-shot generation cursor and monotonic novelty ledger in ONE worker.

    Any generation attempt failure poisons the object, including bad arguments.
    No retry even if no supply.json was written.
    Existing partial/failed supply rows remain pinned, never become TRAIN labels.
    Durable one-shot/controller evidence must still be implemented outside this
    class; this in-memory cursor is not a restart/resume or execution capability.
    """
    def __init__(self, root, namespace, registry, registry_sha, batch_count):
        self.root = Path(root)
        self.namespace = Path(namespace)
        require(self.root == Path.cwd().resolve(), 'explicit repository cwd required')
        require(not self.namespace.is_absolute() and '..' not in self.namespace.parts
                and len(self.namespace.parts) == 2 and self.namespace.parts[0] == 'artifacts'
                and self.namespace.name.startswith('random-TRAIN-recovery-'), 'new recovery namespace required')
        require(type(batch_count) is int and batch_count in (4, 8, 12, 16), 'fixed 1..4 complete windows required')
        self.registry, self.registry_sha = registry, registry_sha
        self.next_batch, self.end = 1605, 1605+batch_count
        self.pins, self.roster_pins = {}, {}
        self.known = set()
        self.context = None
        self.poisoned = False
        self.committed_windows = set()

    def rosters(self):
        return tuple(sorted(str(p) for p in self.namespace.glob('batch-*/supply.json')))

    def append_rosters(self):
        """Append ALL rows, irrespective of completed/partial/zero-yield status."""
        from rf_knots.embedding_normalization import fast_normalize_global_view as normalize
        before = self.rosters()
        require(set(self.roster_pins) <= set(before), 'previous recovery roster disappeared')
        reads = InventoryReads()
        additions = set()
        for path in before:
            batch = Path(path).parent.name
            require(batch == f'batch-{int(batch.removeprefix("batch-")):06d}', 'noncanonical batch path')
            index = int(batch.removeprefix('batch-'))
            require(1605 <= index <= self.next_batch and index < self.end, 'unexpected recovery roster cursor')
            roster = reads.read(path, 'recovery_novelty', self.roster_pins.get(path))
            require(type(roster) is dict and type(roster.get('rows')) is list, 'invalid supply rows')
            for row in roster['rows']:
                additions.add(normalize(*state(row['witness']['start'])))
        reads.finish()
        require(self.rosters() == before, 'recovery roster inventory raced')
        self.roster_pins.update(reads.pins)
        self.known.update(additions)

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
        context = {k: set(v) for k, v in fresh['context'].items()}
        if self.context is not None:
            require(context['groups'] == self.context['groups'] and
                    context['protected'] == self.context['protected'], 'protection changed; new review required')
        self.known.update(context['known'])
        context['known'] = set(self.known)
        # Immutable input SHA conflicts cannot be overwritten across batches.
        require(REF not in fresh['inputs'] and ROOT_STATE not in fresh['inputs'],
                'mutable locator cannot become persistent bank input')
        self.pins = merge_pins(self.pins, fresh['inputs'], self.roster_pins)
        self.context = context

    def commit_completed_window(self):
        """Future controller calls ONLY after collect(4) returns, not mid-batch.

        collect() sets status=collecting BEFORE calling generate(), so testing
        ready_for_next_batch there would falsely refuse every second window.
        """
        require(not self.poisoned and self.next_batch > 1605 and
                (self.next_batch-1605) % 4 == 0, 'complete four-batch boundary required')
        first = self.next_batch-4
        require(first not in self.committed_windows, 'window commit is one-shot')
        self.poisoned = True
        self.previous_window_passed(first)
        self.committed_windows.add(first)
        self.poisoned = False

    def previous_window_passed(self, first):
        """No second window after yield/audit/partial failure, even via caller."""
        reads = InventoryReads()
        window = self.namespace/f'window-{first:06d}-{first+3:06d}'
        report = reads.read(window/'yield-audit.json', 'completed_window_yield')
        batches = report.get('batches')
        require(type(batches) is list and [v.get('batch') for v in batches] == list(range(first, first+4))
                and report.get('passed') is True and report.get('all_batches_counted') is True
                and report.get('conditions') == 64 and report.get('reference_labels') == 0,
                'previous four-batch window did not pass')
        solved, cpu = report.get('solved_normalized_views'), report.get('search_cpu_seconds')
        import math
        require(type(solved) is int and 8 <= solved <= 16 and type(cpu) in (int, float)
                and math.isfinite(cpu) and cpu >= 0 and cpu/solved <= 300,
                'original yield/CPU gate failed')
        for entry in batches:
            count, seconds = entry.get('solved_views'), entry.get('cpu_seconds')
            require(type(count) is int and 0 <= count <= 4 and type(seconds) in (int, float)
                    and math.isfinite(seconds) and seconds >= 0, 'invalid per-batch yield/CPU')
            collection = reads.read(self.namespace/f'batch-{entry["batch"]:06d}'/'collection.json',
                                    'completed_batch_collection')
            require(collection.get('conditions') == 16 and collection.get('reference_labels') == 0
                    and collection.get('solved_normalized_views') == count
                    and collection.get('search_cpu_seconds') == seconds, 'collection/yield totals differ')
        require(sum(v['solved_views'] for v in batches) == solved and
                math.isclose(sum(v['cpu_seconds'] for v in batches), cpu, rel_tol=1e-12, abs_tol=1e-8),
                'aggregate yield/CPU totals differ')
        manifest = reads.read(self.namespace/'manifest.json', 'completed_collection')
        require(manifest.get('status') == 'ready_for_next_batch' and manifest.get('next_batch') == first+4
                and manifest.get('current_bank') == str(window/'bank')
                and manifest.get('current_audit') == str(window/'bank-audit/report.json'),
                'previous window not independently published')
        completed = manifest.get('completed')
        require(type(completed) is list and len(completed) == (first-1605)//4+1,
                'complete fixed window chain required')
        for offset, entry in enumerate(completed):
            predecessor = 1605+4*offset
            require(entry.get('first_batch') == predecessor and entry.get('last_batch') == predecessor+3,
                    'window chain gap or duplicate')
            name = self.namespace/f'window-{predecessor:06d}-{predecessor+3:06d}'/'bank/manifest.json'
            bank = reads.read(name, 'completed_chain_bank', entry['bank_sha256'])
            if offset:
                expected_parent = self.namespace/f'window-{predecessor-4:06d}-{predecessor-1:06d}'/'bank'
                require(bank.get('parent_bank') == str(expected_parent), 'window predecessor bank differs')
            else:
                old_ready = 'artifacts/random-TRAIN-stream-v30/READY.json'
                parent = reads.read(old_ready, 'incident_accepted_parent', INCIDENT_PINS[old_ready])
                require(bank.get('parent_bank') == parent['bank'] and bank.get('parent_audit') == parent['audit'],
                        'first recovery bank differs from incident accepted parent')
            if predecessor == first:
                required = [window/'yield-audit.json', window/'contract.json',
                    *[self.namespace/f'batch-{i:06d}'/'collection.json' for i in range(first, first+4)]]
                pins = bank.get('inputs', {})
                for path in required:
                    reads.read(path, 'published_window_input', pins.get(str(path)))
                    require(str(path) in pins, 'published bank omitted window evidence')
                contract = reads.read(window/'contract.json', 'completed_window_contract')
                require(contract.get('first_batch') == first and contract.get('batches') == 4
                        and contract.get('minimum_solved_views') == 8
                        and contract.get('maximum_CPU_per_solved_view') == 300
                        and contract.get('all_batches_count') is True,
                        'original four-batch window contract differs')
                require(pins[str(window/'yield-audit.json')] == reads.pins[str(window/'yield-audit.json')],
                        'published bank yield binding differs')
                stable = ReadSet(self.root)
                stable.pins(repository_pins(self.root, pins))
                stable.finish()
        accepted_rows(reads, self.namespace/'READY.json')
        ready = reads.read(self.namespace/'READY.json', 'completed_READY')
        require(ready['bank'] == manifest['current_bank'] and ready['audit'] == manifest['current_audit'],
                'previous window READY differs')
        reads.finish()
        # Mutable namespace manifest/READY are not persistent bank inputs.

    def registry_values(self):
        require(self.context is not None, 'no per-batch context')
        # Mutable copies: the original generator adds accepted roots locally.
        return (set(self.context['groups']), set(self.context['protected']),
                set(self.known), dict(self.pins))

    def generate(self, generator, out, batch, prior_paths):
        try:
            require(type(batch) is int and Path(out) == self.namespace/f'batch-{batch:06d}',
                    'generation output differs')
            self.before_generation(batch)
        except BaseException:
            self.poisoned = True
            raise
        try:
            result = generator(out, batch, prior_paths)
        except BaseException:
            # Preserve the original failure even if partial metadata is corrupt.
            try:
                self.append_rosters()
            except Exception:
                pass
            raise
        self.append_rosters()
        path = str(Path(out)/'supply.json')
        require(path in self.roster_pins, 'generator omitted durable supply roster')
        reads = InventoryReads()
        saved = reads.read(path, 'returned_supply_body', self.roster_pins[path])
        reads.finish()
        require(saved == result, 'returned supply differs from persisted roster')
        require(result.get('status') == 'completed', 'partial supply; stop without retry')
        self.next_batch += 1
        self.poisoned = False
        return result


@contextmanager
def installed(context):
    """Concrete effective-generator/auditor wiring; no collection is invoked.

    Caller must be a fresh exclusive, single-threaded disposable worker. This
    does NOT initialize/launch it or grant permission to call pipeline.collect.
    """
    import collect_connected_learning_v28b as shallow
    import collect_connected_learning_v30 as original
    import learning_pipeline_v30 as pipeline
    import eligible_positive_bank_v28a as eligible
    patches = []
    def patch(obj, name, value):
        patches.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)
    try:
        patch(shallow, 'pipeline', pipeline)
        patch(shallow, 'FIRST_BATCH', 1605)
        patch(shallow, 'prior_rosters', original.rosters)
        patch(shallow, 'code_pins', original.pins)
        patch(pipeline, 'protected_registry', context.registry_values)
        # The eligible auditor imported v28's function directly: patch it too.
        patch(eligible, 'protected_registry', context.registry_values)
        patch(pipeline, 'generate', lambda out, batch, prior:
              context.generate(shallow.generate, out, batch, prior))
        patch(pipeline, 'write_bank', shallow.write_bank)
        patch(pipeline, 'audit_bank', eligible.audit)
        yield pipeline
    finally:
        for obj, name, previous in reversed(patches):
            setattr(obj, name, previous)
