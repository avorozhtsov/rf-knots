import json
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import recovery_collection_context_v1 as C


def roster(path, status='completed', word=(1, 1)):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(status=status, rows=[dict(witness=dict(
        start=dict(word=word, strands=2)))])))


@pytest.fixture
def context(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import rf_knots.embedding_normalization as normalization
    monkeypatch.setattr(normalization, 'fast_normalize_global_view', lambda w, s: (tuple(w), s))
    calls = []
    def refresh(*args):
        calls.append(len(calls))
        return dict(context=dict(groups={(1, 2)}, protected={((1,), 2)},
                    known={((len(calls)+10,), 2)}), inputs={'fixed': 'sha'})
    monkeypatch.setattr(C, 'refresh_current', refresh)
    return C.BatchContext(tmp_path, 'artifacts/random-TRAIN-recovery-fixture', 'r', 'h', 4), calls


def generate(ctx, batch, status='completed', error=None):
    out = ctx.namespace/f'batch-{batch:06d}'
    def worker(*args):
        roster(out/'supply.json', status, (1,)*(batch-1604))
        if error: raise error
        return json.loads((out/'supply.json').read_text())
    return ctx.generate(worker, out, batch, [])


def test_every_batch_refreshes_and_monotonically_keeps_roots(context):
    ctx, calls = context
    generate(ctx, 1605)
    generate(ctx, 1606)
    assert len(calls) == 2
    assert {((11,), 2), ((12,), 2), ((1,), 2), ((1, 1), 2)} <= ctx.known
    assert len(ctx.roster_pins) == 2
    assert ctx.next_batch == 1607


@pytest.mark.parametrize('status', ['cpu_ceiling', 'supply_exhausted', 'user_stop_partial_window'])
def test_partial_supply_stays_excluded_and_cannot_retry(context, status):
    ctx, calls = context
    with pytest.raises(ValueError, match='partial supply'): generate(ctx, 1605, status)
    assert ((1,), 2) in ctx.known and ctx.roster_pins
    with pytest.raises(ValueError, match='one-shot'): generate(ctx, 1605)
    assert len(calls) == 1


def test_original_exception_preserved_and_partial_roster_pinned(context):
    ctx, _ = context
    original = RuntimeError('original generator failure')
    with pytest.raises(RuntimeError) as caught: generate(ctx, 1605, error=original)
    assert caught.value is original and ctx.poisoned
    assert len(ctx.roster_pins) == 1


@pytest.mark.parametrize('mutation', ['change', 'remove', 'future', 'missing'])
def test_roster_change_removal_future_or_missing_refuses_before_generation(context, mutation):
    ctx, calls = context
    generate(ctx, 1605)
    path = ctx.namespace/'batch-001605/supply.json'
    if mutation == 'change': roster(path, word=(99,))
    if mutation == 'remove': path.unlink()
    if mutation == 'future': roster(ctx.namespace/'batch-001607/supply.json')
    if mutation == 'missing': ctx.next_batch = 1607
    with pytest.raises(ValueError): generate(ctx, ctx.next_batch)
    assert len(calls) == 1 and ctx.poisoned


def test_missing_supply_file_refuses_and_poisoned(context):
    ctx, _ = context
    with pytest.raises(ValueError, match='omitted durable'):
        ctx.generate(lambda *a: dict(status='completed'), ctx.namespace/'batch-001605', 1605, [])
    assert ctx.poisoned


def test_mutable_generator_copies_do_not_mutate_ledger(context):
    ctx, _ = context
    generate(ctx, 1605)
    groups, states, known, pins = ctx.registry_values()
    groups.clear(); states.clear(); known.clear(); pins.clear()
    assert ctx.registry_values()[0] and ctx.registry_values()[1]
    assert ctx.known and ctx.pins


@pytest.mark.parametrize('field', ['groups', 'protected'])
def test_protection_change_refuses(context, monkeypatch, field):
    ctx, _ = context
    generate(ctx, 1605)
    original = C.refresh_current
    def changed(*args):
        value = original(*args)
        value['context'][field] = set()
        return value
    monkeypatch.setattr(C, 'refresh_current', changed)
    with pytest.raises(ValueError, match='protection changed'): generate(ctx, 1606)


def test_fixed_input_change_refuses(context, monkeypatch):
    ctx, _ = context
    generate(ctx, 1605)
    original = C.refresh_current
    def changed(*args):
        value = original(*args); value['inputs']['fixed'] = 'different'; return value
    monkeypatch.setattr(C, 'refresh_current', changed)
    with pytest.raises(ValueError, match='conflicting bound SHA'): generate(ctx, 1606)


def test_mutable_live_locator_refused_as_persistent_input(context, monkeypatch):
    ctx, _ = context
    original = C.refresh_current
    def changed(*args):
        value = original(*args); value['inputs'][C.REF] = 'r'; return value
    monkeypatch.setattr(C, 'refresh_current', changed)
    with pytest.raises(ValueError, match='mutable locator'): generate(ctx, 1605)


def test_first_failed_window_cannot_advance_even_via_caller(context):
    ctx, _ = context
    ctx.end = 1613
    for batch in range(1605, 1609): generate(ctx, batch)
    with pytest.raises(ValueError, match='independently committed'): generate(ctx, 1609)
    assert ctx.poisoned


def test_commit_failure_permanently_poisoned(context):
    ctx, _ = context
    for batch in range(1605, 1609): generate(ctx, batch)
    with pytest.raises(FileNotFoundError): ctx.commit_completed_window()
    assert ctx.poisoned and not ctx.committed_windows


def test_commit_after_full_window_unlocks_exact_next_window(context, monkeypatch):
    ctx, _ = context
    ctx.end = 1613
    for batch in range(1605, 1609): generate(ctx, batch)
    calls = []
    monkeypatch.setattr(ctx, 'previous_window_passed', lambda first: calls.append(first))
    ctx.commit_completed_window()
    assert calls == [1605]
    generate(ctx, 1609)
    with pytest.raises(ValueError, match='complete four-batch'): ctx.commit_completed_window()


def test_returned_completed_cannot_disguise_partial_persisted_supply(context):
    ctx, _ = context
    out = ctx.namespace/'batch-001605'
    def worker(*args):
        roster(out/'supply.json', 'cpu_ceiling')
        saved = json.loads((out/'supply.json').read_text()); saved['status'] = 'completed'; return saved
    with pytest.raises(ValueError, match='differs from persisted'): ctx.generate(worker, out, 1605, [])
    assert ctx.poisoned


@pytest.mark.parametrize('failure', [False, True])
def test_current_ref_and_main_ahead_roots_are_bound_without_mutable_pins(tmp_path, monkeypatch, failure):
    monkeypatch.chdir(tmp_path)
    events = []
    class Stable:
        def __init__(self, root): pass
        def read(self, name, *args):
            body = {C.REF: dict(spec='spec', spec_sha256='s'),
                    'spec': dict(version='connected-v30'),
                    C.ROOT_STATE: dict(latest_main_ready='main-ready')}[name]
            return dict(body=body, sha256='h')
        def pins(self, value): events.append(value)
        def finish(self):
            if failure: raise ValueError('REF raced')
    class Inventory:
        def __init__(self): self.pins = {'main-row': 'm'}
        def read(self, *args, **kw): pass
        def finish(self): pass
    monkeypatch.setattr(C, 'ReadSet', Stable)
    monkeypatch.setattr(C, 'InventoryReads', Inventory)
    monkeypatch.setattr(C, 'discovery', lambda: {})
    monkeypatch.setattr(C, 'capture', lambda *a: dict(inputs={'spec': 's'},
        context=dict(groups=set(), protected=set(), known=set())))
    monkeypatch.setattr(C, 'accepted_rows', lambda reads, name:
        [dict(instance=dict(word=[1], strands=2))] if name == 'main-ready' else pytest.fail(name))
    import rf_knots.embedding_normalization as normalization
    monkeypatch.setattr(normalization, 'fast_normalize_global_view', lambda w, s: (tuple(w), s))
    if failure:
        with pytest.raises(ValueError, match='raced'): C.refresh_current(tmp_path, 'r', 'h')
    else:
        result = C.refresh_current(tmp_path, 'r', 'h')
        assert ((1,), 2) in result['context']['known']
        assert set(result['boundary']) == {C.REF, C.ROOT_STATE}
        assert C.REF not in result['inputs'] and C.ROOT_STATE not in result['inputs']


@pytest.mark.parametrize('count', [0, 1, 3, 5, 17, True, 4.0])
def test_only_complete_fixed_window_count(context, count):
    ctx, _ = context
    with pytest.raises(ValueError): C.BatchContext(ctx.root, str(ctx.namespace), 'r', 'h', count)


def test_concrete_both_registry_consumers_and_effective_shallow_generator(context, monkeypatch):
    ctx, _ = context
    original_generator = object()
    original_registry = object()
    pipeline = SimpleNamespace(generate=original_generator, protected_registry=original_registry,
                               write_bank=object(), audit_bank=object())
    def effective(out, batch, prior):
        assert shallow.pipeline is pipeline and shallow.FIRST_BATCH == 1605
        assert pipeline.protected_registry()[0] == {(1, 2)}
        assert eligible.protected_registry()[1] == {((1,), 2)}
        roster(out/'supply.json')
        return json.loads((out/'supply.json').read_text())
    shallow = SimpleNamespace(pipeline=object(), FIRST_BATCH=2, prior_rosters=object(),
                              code_pins=object(), generate=effective, write_bank=object())
    original = SimpleNamespace(rosters=object(), pins=object())
    eligible = SimpleNamespace(protected_registry=object(), audit=object())
    modules = dict(collect_connected_learning_v28b=shallow,
                   collect_connected_learning_v30=original,
                   learning_pipeline_v30=pipeline, eligible_positive_bank_v28a=eligible)
    for key, value in modules.items(): monkeypatch.setitem(sys.modules, key, value)
    before = {key: vars(value).copy() for key, value in modules.items()}
    with pytest.raises(RuntimeError, match='caller failure'):
        with C.installed(ctx) as installed:
            assert installed is pipeline and pipeline.audit_bank is eligible.audit
            pipeline.generate(ctx.namespace/'batch-001605', 1605, [])
            raise RuntimeError('caller failure')
    assert all(vars(value) == before[key] for key, value in modules.items())


def test_published_audit_binding_and_all_rows_are_read():
    class Reader:
        def __init__(self): self.visited = []
        def read(self, path, role, expected=None):
            self.visited.append((str(path), expected))
            return {'ready': dict(bank='bank', audit='audit', manifest_sha256='m', audit_sha256='a'),
                    'bank/manifest.json': dict(paths=[dict(file='row.json', sha256='r')]),
                    'audit': dict(status='passed_data_only', manifest_sha256='m'),
                    'bank/row.json': dict(instance=dict(word=[1], strands=2))}[str(path)]
    reads = Reader()
    assert len(C.accepted_rows(reads, 'ready')) == 1
    assert reads.visited == [('ready', None), ('bank/manifest.json', 'm'),
                             ('audit', 'a'), ('bank/row.json', 'r')]


@pytest.mark.parametrize('mutation', [None, 'failed_yield', 'gate7', 'cpu301',
                                    'missing_batch', 'chain_gap', 'audit_changed', 'row_changed',
                                    'yield_rebound', 'parent_wrong'])
def test_actual_window_commit_metadata_and_failure_refusals(context, mutation, monkeypatch):
    ctx, _ = context
    ctx.next_batch = 1609
    window = ctx.namespace/'window-001605-001608'
    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return hashlib.sha256(path.read_bytes()).hexdigest()
    row_sha = save(window/'bank/row.json', dict(instance=dict(word=[1], strands=2)))
    report = dict(batches=[dict(batch=i,solved_views=2,cpu_seconds=50) for i in range(1605, 1609)], passed=True,
                  all_batches_counted=True, conditions=64, reference_labels=0,
                  solved_normalized_views=8, search_cpu_seconds=200)
    if mutation == 'failed_yield': report['passed'] = False
    if mutation == 'gate7': report['solved_normalized_views'] = 7
    if mutation == 'cpu301': report['search_cpu_seconds'] = 8*301
    if mutation == 'missing_batch': report['batches'].pop()
    yield_sha = save(window/'yield-audit.json', report)
    inputs = {str(window/'yield-audit.json'): yield_sha,
              str(window/'contract.json'): save(window/'contract.json', dict(first_batch=1605,batches=4,
                minimum_solved_views=8,maximum_CPU_per_solved_view=300,all_batches_count=True))}
    for i in range(1605, 1609):
        path = ctx.namespace/f'batch-{i:06d}'/'collection.json'
        inputs[str(path)] = save(path, dict(conditions=16,reference_labels=0,
            solved_normalized_views=2,search_cpu_seconds=50))
    parent_ready = 'artifacts/random-TRAIN-stream-v30/READY.json'
    parent_sha = save(Path(parent_ready), dict(bank='old-accepted-bank',audit='old-audit'))
    monkeypatch.setitem(C.INCIDENT_PINS, parent_ready, parent_sha)
    bank_sha = save(window/'bank/manifest.json', dict(parent_bank='wrong' if mutation=='parent_wrong' else 'old-accepted-bank',parent_audit='old-audit',
        paths=[dict(file='row.json', sha256=row_sha)],inputs=inputs))
    audit_sha = save(window/'bank-audit/report.json', dict(status='passed_data_only',manifest_sha256=bank_sha))
    completed = [dict(first_batch=1605, last_batch=1608, bank_sha256=bank_sha)]
    if mutation == 'chain_gap': completed[0]['first_batch'] = 1606
    save(ctx.namespace/'manifest.json', dict(status='ready_for_next_batch', next_batch=1609,
        current_bank=str(window/'bank'), current_audit=str(window/'bank-audit/report.json'),
        completed=completed))
    save(ctx.namespace/'READY.json', dict(bank=str(window/'bank'),
        audit=str(window/'bank-audit/report.json'), manifest_sha256=bank_sha, audit_sha256=audit_sha))
    if mutation == 'audit_changed': save(window/'bank-audit/report.json', {})
    if mutation == 'row_changed': save(window/'bank/row.json', {})
    if mutation == 'yield_rebound': save(window/'yield-audit.json', {**report, 'extra': 'changed'})
    if mutation:
        with pytest.raises(ValueError): ctx.commit_completed_window()
        assert ctx.poisoned and not ctx.committed_windows
    else:
        ctx.commit_completed_window()
        assert ctx.committed_windows == {1605} and not ctx.poisoned
