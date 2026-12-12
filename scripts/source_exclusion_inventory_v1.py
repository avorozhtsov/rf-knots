"""Read-only metadata closure, NOT normalized exclusion or recovery proof.

Pins historical novelty rosters separately from heldout inputs and frozen banks.
Never invokes protected_registry(), geometry, a model, or a collector entrypoint.
"""
import argparse
import hashlib
import json
from pathlib import Path

RANGES = {
    'random-TRAIN-stream-v28': (0, 1),
    'random-TRAIN-stream-v28a': (1, 2),
    'random-TRAIN-stream-v28b': (2, 16),
    'random-TRAIN-stream-v29': (16, 61),
    'random-TRAIN-stream-v30': (61, 1605),
    'continuous-random-TRAIN-stream-v1': (0, 4),
    'continuous-random-TRAIN-stream-v2': (0, 53),
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def decode(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate JSON key')
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('nonfinite JSON: '+value)
    result = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)
    # Also rejects overflow such as 1e999, which parse_constant does not see.
    json.dumps(result, allow_nan=False)
    return result


class InventoryReads:
    def __init__(self):
        self.pins = {}
        self.roles = {}

    def read(self, path, role, expected=None, *, json_body=True):
        path = str(path)
        raw = Path(path).read_bytes()
        actual = digest(raw)
        if expected is not None and actual != expected:
            raise ValueError('metadata SHA differs: '+path)
        if path in self.pins and self.pins[path] != actual:
            raise ValueError('metadata raced: '+path)
        self.pins[path] = actual
        self.roles.setdefault(path, set()).add(role)
        return decode(raw) if json_body else None

    def finish(self):
        for path, expected in self.pins.items():
            if digest(Path(path).read_bytes()) != expected:
                raise ValueError('metadata changed at final boundary: '+path)


def roster_inventory(root=Path('artifacts')):
    result = {}
    for namespace, (first, end) in RANGES.items():
        actual = sorted(str(p) for p in (root/namespace).glob('batch-*/supply.json'))
        expected = [str(root/namespace/f'batch-{i:06d}'/'supply.json')
                    for i in range(first, end)]
        if actual != expected:
            raise ValueError('missing or additional incident-era roster: '+namespace)
        result.update({p: 'novelty_root_metadata' for p in actual})
    result[str(root/'random-horizon48-feasibility-v3/supply.json')] = 'novelty_root_metadata'
    return result


def discovery():
    # This helper enumerates code and heldout metadata pins, NOT the normalized
    # registry. Its internally computed hashes are independently read below.
    import rollout_ownership_v33 as ownership
    import screen_legacy_unselected_root_f_v1 as legacy
    result = {p: (role, None) for p, role in roster_inventory().items()}
    for path, expected in ownership.required_input_pins().items():
        result[path] = ('protected_input_or_dependency', expected)
    for path in [Path(__file__), Path('tests/test_source_exclusion_inventory_v1.py'),
                 Path('scripts/collect_connected_learning_v30.py'),
                 Path('scripts/collect_connected_learning_v29.py'),
                 Path('scripts/collect_connected_learning_v28b.py')]:
        result[str(path)] = ('code_dependency', None)
    return result, str(legacy.BANK/'manifest.json')


def bank(reads, manifest_path, expected, role):
    manifest = reads.read(manifest_path, role+'_manifest', expected)
    entries = manifest.get('paths', manifest.get('roots'))
    if not isinstance(entries, list) or not entries:
        raise ValueError('nonempty bank entries required')
    seen = set()
    for entry in entries:
        filename = entry['file']
        if not isinstance(filename, str) or Path(filename).name != filename or filename in ('.', '..'):
            raise ValueError('single bank row filename required')
        if filename in seen:
            raise ValueError('duplicate bank row')
        seen.add(filename)
        reads.read(Path(manifest_path).parent/filename, role+'_row', entry['sha256'])
    return len(entries)


def inspect(spec, spec_sha, registry, registry_sha, discover=discovery):
    initial, legacy_manifest = discover()
    reads = InventoryReads()
    settings = reads.read(spec, 'explicit_frozen_spec', spec_sha)
    protection = reads.read(registry, 'protected_registry_metadata_claims', registry_sha)
    if (not isinstance(protection, dict)
            or protection.get('schema') != 'rf-knots-rollout-ownership-v33-v1'
            or protection.get('status') != 'frozen_protected_registry_v33'
            or not isinstance(protection.get('inputs'), dict)):
        raise ValueError('invalid protected registry metadata')
    for path, (role, expected) in initial.items():
        body = reads.read(path, role, expected, json_body=Path(path).suffix == '.json')
        if role == 'novelty_root_metadata' and (
                not isinstance(body, dict) or not isinstance(body.get('rows'), list)
                or any(not isinstance(row, dict) or not isinstance(row.get('witness'), dict)
                       for row in body['rows'])):
            raise ValueError('invalid novelty roster metadata: '+path)
        if role == 'protected_input_or_dependency' and protection['inputs'].get(path) != reads.pins[path]:
            raise ValueError('protected registry input missing or changed: '+path)
    counts = {}
    for name in ('bank', 'positive_bank', 'random_positive_bank'):
        counts[name] = bank(reads, str(Path(settings[name])/'manifest.json'),
                            settings[name+'_sha256'], 'accepted_'+name)
    counts['legacy_protected_bank'] = bank(reads, legacy_manifest,
        reads.pins[legacy_manifest], 'heldout_legacy_bank')
    # Check both membership and any expected hashes; rehashing known paths alone
    # cannot catch an added panel or a newly appearing historical roster.
    if discover() != (initial, legacy_manifest):
        raise ValueError('exclusion inventory changed during inspection')
    reads.finish()
    if discover() != (initial, legacy_manifest):
        raise ValueError('exclusion inventory changed at final boundary')
    inventory = {p: dict(sha256=h, roles=sorted(reads.roles[p]))
                 for p, h in sorted(reads.pins.items())}
    return dict(status='BOUND_EXCLUSION_METADATA_NOT_NORMALIZED_NOT_RECOVERY',
        metadata_pin_count=len(inventory),
        metadata_inventory_sha256=digest(json.dumps(inventory, sort_keys=True).encode()),
        novelty_rosters=sum(role == 'novelty_root_metadata' for role, _ in initial.values()),
        bank_rows=counts, frozen_spec=spec, frozen_spec_sha256=spec_sha,
        registry_sha256=registry_sha, exact_inventory_rechecked=True,
        normalized_exclusion_sets_verified=False, ownership_verified=False,
        recursive_historical_input_graph_verified=False,
        geometric_replay_verified=False, runtime_verified=False,
        source_recovery_authorized=False, native_launch_authorized=False,
        stop_authorized=False, training_authorized=False, no_files_created=True,
        limitation='Listed metadata/dependency roots only, NOT recursive historical input graphs. TRAIN novelty is NOT heldout. No normalized-set reconstruction/process integration; non-adversarial read_bytes diagnostic, not transaction evidence.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True)
    parser.add_argument('--spec-sha256', required=True)
    parser.add_argument('--registry', required=True)
    parser.add_argument('--registry-sha256', required=True)
    args = parser.parse_args()
    print(json.dumps(inspect(args.spec, args.spec_sha256, args.registry,
                             args.registry_sha256), sort_keys=True, allow_nan=False))
