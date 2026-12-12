import copy
from pathlib import Path

import pytest
import recovery_collection_context_v2 as V


def body():
    return dict(status='DEGRADED_DATAFLOW', round=137, spec='spec.json', pid=1,
        learner_pid=2, latest_main_ready='main/READY.json', latest_random_ready='random/READY.json',
        active_random_bank='random/bank', collector_pid=None, intake_pid=None,
        supply_stopped=True, main_intake_stopped=False, progress=dict(step=100))


@pytest.mark.parametrize('key', V.FIELDS)
def test_missing_projected_field_refuses(key):
    value = body(); del value[key]
    with pytest.raises(ValueError): V.projection(value)


@pytest.mark.parametrize('key,value', [('pid', True), ('round', -1), ('learner_pid', 0),
    ('supply_stopped', 1), ('main_intake_stopped', None), ('spec', '/outside'),
    ('latest_main_ready', '../escape'), ('status', ''), ('active_random_bank', None), ('collector_pid',True)])
def test_malformed_projection_refuses(key, value):
    data = body(); data[key] = value
    with pytest.raises(ValueError): V.projection(data)


def test_unrelated_minute_metrics_are_not_source_identity():
    first = body(); second = copy.deepcopy(first)
    second.update(progress=dict(step=101), pending_random_views=20, timestamp=100)
    assert V.projection(first) == V.projection(second)
    assert V.projection(first)['supply_stopped'] is True


@pytest.fixture
def refresh(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    events = []
    states = [body(), body()]
    states[1]['progress']['step'] = 101
    class Reads:
        def __init__(self, root): self.is_state = False
        def read(self, name, expected=None):
            if name == V.ROOT_STATE:
                self.is_state = True
                events.append('state_sample')
                index = sum(x == 'state_sample' for x in events)-1
                return dict(body=states[index], sha256='state-'+str(index))
            if name == V.REF: return dict(body=dict(spec='spec.json', spec_sha256='s'), sha256='r')
            assert name == 'spec.json'
            return dict(body=dict(version='connected-v30'), sha256='s')
        def pins(self, value):
            assert V.REF not in value and V.ROOT_STATE not in value
            events.append('pins')
        def finish(self): events.append('state_finish' if self.is_state else 'stable_finish')
    class Inventory:
        def __init__(self): self.pins = {'published-main': 'm'}
        def read(self, *args, **kw): pass
        def finish(self): events.append('inventory_finish')
    monkeypatch.setattr(V, 'ReadSet', Reads)
    monkeypatch.setattr(V, 'InventoryReads', Inventory)
    monkeypatch.setattr(V, 'discovery', lambda: {})
    monkeypatch.setattr(V, 'capture', lambda *a: dict(context=dict(groups=set(),protected=set(),known=set()),
                                                  inputs={'spec.json': 's'}))
    monkeypatch.setattr(V.previous, 'accepted_rows', lambda reads, path:
        [dict(instance=dict(word=[1],strands=2))] if path == 'main/READY.json' else pytest.fail(path))
    import rf_knots.embedding_normalization as normalization
    monkeypatch.setattr(normalization, 'fast_normalize_global_view', lambda w, s: (tuple(w),s))
    return tmp_path, states, events, Reads


def test_ordinary_state_replacement_accepts_only_same_source_fields(refresh):
    root, states, events, _ = refresh
    value = V.refresh_current(root, 'registry', 'g')
    assert ((1,),2) in value['context']['known']
    assert value['boundary']['source_before']['sha256'] != value['boundary']['source_after']['sha256']
    assert value['boundary']['runtime_verified'] is False
    assert value['boundary']['collection_authorized'] is False
    assert value['boundary']['source_after']['fields']['supply_stopped'] is True
    assert events.index('stable_finish') < len(events)-2


@pytest.mark.parametrize('key', V.FIELDS)
def test_any_source_field_change_at_boundary_refuses(refresh, key):
    root, states, _, _ = refresh
    value = states[1][key]
    states[1][key] = 100 if value is None else not value if type(value) is bool else value+1 if type(value) is int else value+'-changed'
    with pytest.raises(ValueError, match='boundary changed'): V.refresh_current(root, 'registry', 'g')


def test_state_ref_spec_disagreement_refuses_before_capture(refresh):
    root, states, _, _ = refresh
    states[0]['spec'] = 'old-spec'
    with pytest.raises(ValueError, match='spec differs'): V.refresh_current(root, 'registry', 'g')


def test_stable_pin_failure_not_suppressed(refresh, monkeypatch):
    root, _, _, Reads = refresh
    def refuse(*a): raise ValueError('pin failure')
    monkeypatch.setattr(Reads, 'pins', refuse)
    with pytest.raises(ValueError, match='pin failure'): V.refresh_current(root, 'registry', 'g')


def test_subclass_uses_versioned_refresh_preserves_poison_contract(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ctx = V.BatchContext(tmp_path, 'artifacts/random-TRAIN-recovery-fixture', 'r','g',4)
    def refuse(*args): raise ValueError('source boundary changed')
    monkeypatch.setattr(V, 'refresh_current', refuse)
    with pytest.raises(ValueError, match='source boundary'):
        ctx.generate(lambda *a: pytest.fail('must refuse before generator'), ctx.namespace/'batch-001605',1605,[])
    assert ctx.poisoned and ctx.next_batch == 1605
