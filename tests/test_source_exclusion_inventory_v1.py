import hashlib
import json
from pathlib import Path

import pytest
import source_exclusion_inventory_v1 as I


def put(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp_path):
    row = tmp_path/'bank'/'row.json'
    rh = put(row, {'path_id': 'fixture'})
    manifest = row.parent/'manifest.json'
    mh = put(manifest, {'paths': [{'file': row.name, 'sha256': rh}]})
    spec = tmp_path/'spec.json'
    sh = put(spec, {k: value for name in ('bank', 'positive_bank', 'random_positive_bank')
                   for k, value in [(name, str(row.parent)), (name+'_sha256', mh)]})
    registry = tmp_path/'registry.json'
    gh = put(registry, {'schema': 'rf-knots-rollout-ownership-v33-v1',
                       'status': 'frozen_protected_registry_v33',
                       'inputs': {str(manifest): mh}})
    inventory = {str(manifest): ('protected_input_or_dependency', mh)}
    return spec, sh, registry, gh, inventory, manifest, row


def test_metadata_only_and_all_rows(tmp_path):
    spec, sh, registry, gh, inventory, manifest, _ = fixture(tmp_path)
    result = I.inspect(str(spec), sh, str(registry), gh,
                       lambda: (inventory.copy(), str(manifest)))
    assert result['metadata_pin_count'] == 4
    assert set(result['bank_rows'].values()) == {1}
    assert result['exact_inventory_rechecked'] is True
    for key in ('normalized_exclusion_sets_verified', 'ownership_verified',
                'geometric_replay_verified', 'runtime_verified',
                'source_recovery_authorized', 'native_launch_authorized',
                'stop_authorized', 'training_authorized'):
        assert result[key] is False


@pytest.mark.parametrize('change', ['add', 'remove', 'hash'])
def test_inventory_boundary_races(tmp_path, change):
    spec, sh, registry, gh, inventory, manifest, _ = fixture(tmp_path)
    calls = []
    def discover():
        value = inventory.copy()
        if calls:
            if change == 'add': value['new-panel.json'] = ('protected_input_or_dependency', None)
            if change == 'remove': value.clear()
            if change == 'hash': value[str(manifest)] = ('protected_input_or_dependency', '0'*64)
        calls.append(True)
        return value, str(manifest)
    with pytest.raises(ValueError, match='inventory changed'):
        I.inspect(str(spec), sh, str(registry), gh, discover)


@pytest.mark.parametrize('which', ['spec', 'registry', 'row'])
def test_tampering_refuses(tmp_path, which):
    spec, sh, registry, gh, inventory, manifest, row = fixture(tmp_path)
    put({'spec': spec, 'registry': registry, 'row': row}[which], {})
    with pytest.raises(ValueError, match='SHA differs'):
        I.inspect(str(spec), sh, str(registry), gh, lambda: (inventory, str(manifest)))


@pytest.mark.parametrize('filename', ['../row.json', '/tmp/row.json', '..', '.'])
def test_row_path_escape(tmp_path, filename):
    manifest = tmp_path/'manifest.json'
    mh = put(manifest, {'paths': [{'file': filename, 'sha256': '0'*64}]})
    with pytest.raises(ValueError, match='single bank row'):
        I.bank(I.InventoryReads(), str(manifest), mh, 'fixture')


@pytest.mark.parametrize('raw', ['{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}'])
def test_strict_json(raw):
    with pytest.raises(ValueError): I.decode(raw)


def test_roster_missing_and_additional_refuse(tmp_path, monkeypatch):
    monkeypatch.setattr(I, 'RANGES', {'source': (2, 4)})
    put(tmp_path/'source/batch-000002/supply.json', {})
    with pytest.raises(ValueError): I.roster_inventory(tmp_path)
    put(tmp_path/'source/batch-000003/supply.json', {})
    assert len(I.roster_inventory(tmp_path)) == 3  # two roots plus feasibility
    put(tmp_path/'source/batch-000004/supply.json', {})
    with pytest.raises(ValueError): I.roster_inventory(tmp_path)


def test_changed_bytes_at_final_boundary(tmp_path):
    p = tmp_path/'input.json'
    put(p, {})
    reads = I.InventoryReads()
    reads.read(p, 'novelty_root_metadata')
    put(p, {'new': 1})
    with pytest.raises(ValueError, match='final boundary'): reads.finish()


def test_registry_missing_protected_pin(tmp_path):
    spec, sh, registry, _, inventory, manifest, _ = fixture(tmp_path)
    gh = put(registry, {'schema': 'rf-knots-rollout-ownership-v33-v1',
                       'status': 'frozen_protected_registry_v33', 'inputs': {}})
    with pytest.raises(ValueError, match='registry input missing'):
        I.inspect(str(spec), sh, str(registry), gh, lambda: (inventory, str(manifest)))


def test_inventory_addition_during_final_hash_pass(tmp_path, monkeypatch):
    spec, sh, registry, gh, inventory, manifest, _ = fixture(tmp_path)
    old_finish = I.InventoryReads.finish
    def finish(reads):
        old_finish(reads)
        inventory['new-panel.json'] = ('protected_input_or_dependency', None)
    monkeypatch.setattr(I.InventoryReads, 'finish', finish)
    with pytest.raises(ValueError, match='final boundary'):
        I.inspect(str(spec), sh, str(registry), gh,
                  lambda: (inventory.copy(), str(manifest)))


@pytest.mark.parametrize('body', [{}, [], {'schema': 'wrong', 'inputs': {}}])
def test_invalid_registry_metadata(tmp_path, body):
    spec, sh, registry, _, inventory, manifest, _ = fixture(tmp_path)
    gh = put(registry, body)
    with pytest.raises(ValueError, match='invalid protected registry'):
        I.inspect(str(spec), sh, str(registry), gh, lambda: (inventory, str(manifest)))


@pytest.mark.parametrize('body', [{}, [], {'rows': [None]}, {'rows': [{}]}])
def test_malformed_novelty_roster(tmp_path, body):
    spec, sh, registry, gh, inventory, manifest, _ = fixture(tmp_path)
    roster = tmp_path/'supply.json'
    put(roster, body)
    inventory[str(roster)] = ('novelty_root_metadata', None)
    with pytest.raises(ValueError, match='invalid novelty roster'):
        I.inspect(str(spec), sh, str(registry), gh, lambda: (inventory, str(manifest)))
