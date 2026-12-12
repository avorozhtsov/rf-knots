from pathlib import Path

import pytest
import recovery_source_binding_v1 as B


@pytest.mark.parametrize('windows', [1, 2, 3, 4])
def test_explicit_resource_accounting_no_enforcement_claim(windows):
    result = B.ceilings(windows, 1400*windows+100, 1400*windows+200)
    assert result['nominal_search_CPU_seconds'] == 1280*windows
    assert result['nominal_generation_CPU_seconds'] == 120*windows
    assert not result['hard_limit_enforcement_implemented']


@pytest.mark.parametrize('args', [(0, 2000, 3000), (5, 8000, 9000),
    (True, 2000, 3000), (1, 1399, 2000), (1, 14401, 15000),
    (1, 2000, 1999), (1, 2000, 28801), (1, 2000., 3000), (1, 2000, True)])
def test_invalid_resource_contract(args):
    with pytest.raises(ValueError): B.ceilings(*args)


def test_conflicting_pin_never_overwritten():
    assert B.merge_pins({'a': 'x'}, {'a': 'x', 'b': 'y'}) == {'a': 'x', 'b': 'y'}
    with pytest.raises(ValueError): B.merge_pins({'a': 'x'}, {'a': 'y'})


def test_repository_absolute_aliases_and_outside_refusal(tmp_path):
    assert B.repository_pins(tmp_path, {str(tmp_path/'a'): 'x', 'a': 'x'}) == {'a': 'x'}
    with pytest.raises(ValueError): B.repository_pins(tmp_path, {str(tmp_path/'a'): 'x', 'a': 'y'})
    with pytest.raises(ValueError): B.repository_pins(tmp_path, {'/outside/a': 'x'})
    with pytest.raises(ValueError): B.repository_pins(tmp_path, {'../a': 'x'})


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    events = []
    ref = dict(spec='spec.json', spec_sha256='s')
    monkeypatch.setattr(B, 'discovery', lambda: ({}, 'legacy.json'))
    class Reads:
        def __init__(self, root): events.append('reader')
        def read(self, name, expected=None, **kw):
            if name == B.REF: return dict(body=ref.copy())
            if name == 'spec.json': return dict(body=dict(version='connected-v30'))
            if name == 'artifacts/random-TRAIN-stream-v30/READY.json':
                return dict(body=dict(audit='parent-audit.json', audit_sha256='a'))
            return dict(body=dict(status='window_yield_stop'), sha256='d')
        def absent(self, name): return True
        def pins(self, pins): events.append('pins')
        def finish(self): events.append('finish')
    monkeypatch.setattr(B, 'ReadSet', Reads)
    monkeypatch.setattr(B, 'inspect', lambda *a: dict(metadata_pending_path_ids=0,
        accepted_path_ids=10, active_path_ids=8, windows=[dict(first_batch=1605,last_batch=1608)],
        source_contract=dict(batches=4,minimum_solved_views=8)))
    report = dict(protected_registry_exact_match=True, spec_sha256='s', novelty_rosters=1663,
        held_groups=3, protected_states=2, novelty_keys=10,
        source_recovery_authorized=False, native_launch_authorized=False,
        stop_authorized=False, runtime_verified=False, training_authorized=False)
    monkeypatch.setattr(B, 'capture', lambda *a: dict(inputs={},context={},report=report))
    arguments = dict(namespace='artifacts/new', spec='spec.json', spec_sha='s', ref_sha='r',
        registry='registry.json', registry_sha='g', windows=1, total_cpu=1600,total_wall=2000)
    return tmp_path, arguments, ref, report, events, Reads


def test_binding_is_preparation_only(setup):
    root, args, _, _, events, _ = setup
    result = B.bind(root, **args)['report']
    assert result['per_batch_bank_refresh_required']
    assert result['monotonic_new_roster_append_required']
    assert result['source_cursor'] == 1605 and result['stop_on_first_failed_window']
    for key in ['collection_authorized','source_recovery_authorized','native_launch_authorized',
                'stop_authorized','runtime_verified','witness_replay_verified']:
        assert result[key] is False
    assert events[-2:] == ['pins','finish']
    assert not list(root.iterdir())


def test_parent_audit_remains_in_final_pin_map(setup):
    root, args, _, _, _, _ = setup
    assert B.bind(root, **args)['inputs']['parent-audit.json'] == 'a'


def test_inventory_addition_during_outer_final_rehash(setup, monkeypatch):
    root, args, _, _, _, Reads = setup
    inventory = {}
    monkeypatch.setattr(B, 'discovery', lambda: (inventory.copy(), 'legacy.json'))
    monkeypatch.setattr(Reads, 'finish', lambda *a: inventory.update(new_panel=True))
    with pytest.raises(ValueError, match='final boundary'): B.bind(root, **args)


def test_stale_explicit_spec_refuses_before_helpers(setup, monkeypatch):
    root, args, ref, _, _, _ = setup
    ref['spec_sha256'] = 'changed'
    monkeypatch.setattr(B, 'capture', lambda *a: pytest.fail('stale spec must refuse first'))
    with pytest.raises(ValueError, match='current REF'): B.bind(root, **args)


def test_existing_namespace_refuses_before_helpers(setup, monkeypatch):
    root, args, _, _, _, Reads = setup
    monkeypatch.setattr(Reads, 'absent', lambda *a: False)
    monkeypatch.setattr(B, 'capture', lambda *a: pytest.fail('must not capture'))
    with pytest.raises(ValueError, match='no retry'): B.bind(root, **args)


@pytest.mark.parametrize('field,value', [('protected_registry_exact_match',False),
    ('source_recovery_authorized',True), ('native_launch_authorized',True),
    ('runtime_verified',True), ('spec_sha256','wrong'), ('novelty_rosters',1662)])
def test_unexpected_context_refuses(setup, field, value):
    root, args, _, report, _, _ = setup
    report[field] = value
    with pytest.raises(ValueError): B.bind(root, **args)
