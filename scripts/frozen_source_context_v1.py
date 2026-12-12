"""Frozen normalized source exclusions; no generator, replay, model or writes.

Reconstructs existing protected-set semantics with explicit immutable bank/spec
inputs instead of learning_pipeline_v30.protected_registry's changing live REF.
Ancestral failed/unsolved TRAIN roots are novelty exclusions, NOT heldout labels.
"""
import argparse
import hashlib
import json
from pathlib import Path

import source_exclusion_inventory_v1 as inventory


def freeze(value):
    return tuple(freeze(x) for x in value) if isinstance(value, (list, tuple)) else value


def state(data):
    if (not isinstance(data, dict) or type(data.get('strands')) is not int
            or data['strands'] < 1 or not isinstance(data.get('word'), (list, tuple))
            or any(type(x) is not int or x == 0 or abs(x) >= data['strands'] for x in data['word'])
            or data.get('cyclic_band_generators', False) is not False):
        raise ValueError('exact Artin raw state metadata required')
    return tuple(data['word']), data['strands']


def witness_states(witness):
    if not isinstance(witness, dict) or not isinstance(witness.get('steps'), list):
        raise ValueError('saved witness state sequence required, not replay proof')
    return [state(witness['start']), *[state(step['after']) for step in witness['steps']]]


def reconstruct(base_groups, held_raw_states, panels, novelty_rosters, bank_rows, normalize):
    """Pure reduction of caller metadata; caller must separately pin the inputs.

    normalize returns only a global-view key; never changes any policy state,
    action coordinate, resource budget, witness, or ownership permission.
    """
    groups = {freeze(x) for x in base_groups}
    protected = {normalize(tuple(word), strands) for word, strands in held_raw_states}
    for panel in panels:
        if not isinstance(panel, dict) or not isinstance(panel.get('rows', []), list):
            raise ValueError('invalid protected panel')
        for row in panel.get('rows', []):
            if 'query_group' in row:
                groups.add(freeze(row['query_group']))
            if 'witness' in row:
                states = witness_states(row['witness'])
                protected.add(normalize(*states[0]))
                for raw in states:
                    key = normalize(*raw)
                    if len(key[0]) >= 20:
                        protected.add(key)
    known = set(protected)
    for roster in novelty_rosters:
        if not isinstance(roster, dict) or not isinstance(roster.get('rows'), list):
            raise ValueError('invalid novelty roster')
        for row in roster['rows']:
            known.add(normalize(*state(row['witness']['start'])))
    for row in bank_rows:
        if 'instance' in row:
            instances = [row['instance']]
        else:
            if not isinstance(row.get('groups'), list):
                raise ValueError('bank row instance coverage missing')
            instances = [group['instance'] for group in row['groups']]
        known.update(normalize(*state(item)) for item in instances)
    return dict(groups=frozenset(groups), protected=frozenset(protected),
                known=frozenset(known))


def set_sha(values):
    return hashlib.sha256(json.dumps(sorted(values), separators=(',', ':')).encode()).hexdigest()


def capture(spec, spec_sha, registry, registry_sha):
    """Return normalized keys and pin map, NOT a launch or source-health proof.

    This read-only function does not call the live-REF registry helper and does
    not verify witnesses or create a new registry/receipt/collector namespace.
    """
    from build_continuous_train_roster_v1 import exclusions
    from export_mcts_root_positives_v1 import external_groups
    from rf_knots.embedding_normalization import fast_normalize_global_view as norm
    initial, legacy_manifest = inventory.discovery()
    reads = inventory.InventoryReads()
    settings = reads.read(spec, 'explicit_frozen_spec', spec_sha)
    registry_body = reads.read(registry, 'protected_registry', registry_sha)
    if (registry_body.get('schema') != 'rf-knots-rollout-ownership-v33-v1'
            or registry_body.get('status') != 'frozen_protected_registry_v33'):
        raise ValueError('invalid registry metadata')
    for path, (role, expected) in initial.items():
        reads.read(path, role, expected, json_body=Path(path).suffix == '.json')
        if (role == 'protected_input_or_dependency'
                and registry_body['inputs'].get(path) != reads.pins[path]):
            raise ValueError('protected dependency mismatch: '+path)
    inventory.bank(reads, legacy_manifest, reads.pins[legacy_manifest], 'legacy_exclusion')
    for path in [Path(__file__), Path('tests/test_frozen_source_context_v1.py')]:
        reads.read(path, 'new_code_dependency', json_body=False)
    # These existing metadata helpers have no live REF dependency. All their
    # declared source bytes/legacy bank rows were pinned before invocation.
    _, held = exclusions()
    base_groups = external_groups()
    panel_names = tuple(str(p) for p in sorted(Path('artifacts').glob('*/panel.json')))
    panels = [reads.read(p, 'protected_panel', reads.pins[p]) for p in panel_names]
    roster_names = [p for p, (role, _) in initial.items() if role == 'novelty_root_metadata']
    rosters = (reads.read(p, 'novelty_roster', reads.pins[p]) for p in roster_names)

    def rows():
        for name in ('bank', 'positive_bank', 'random_positive_bank'):
            directory = Path(settings[name])
            manifest = reads.read(directory/'manifest.json', 'frozen_bank_manifest', settings[name+'_sha256'])
            entries = manifest.get('paths', manifest.get('roots'))
            if not isinstance(entries, list) or not entries:
                raise ValueError('nonempty frozen bank required')
            seen = set()
            for entry in entries:
                filename = entry['file']
                if (not isinstance(filename, str) or Path(filename).name != filename
                        or filename in ('.', '..') or filename in seen):
                    raise ValueError('invalid/duplicate bank row filename')
                seen.add(filename)
                yield reads.read(directory/filename, 'frozen_bank_row', entry['sha256'])

    result = reconstruct(base_groups, held, panels, rosters, rows(), norm)
    if (result['groups'] != frozenset(freeze(x) for x in registry_body['held_groups'])
            or result['protected'] != frozenset(freeze(x) for x in registry_body['held_states'])):
        raise ValueError('reconstructed protected registry coverage differs')
    if inventory.discovery() != (initial, legacy_manifest):
        raise ValueError('input inventory changed')
    reads.finish()
    if (inventory.discovery() != (initial, legacy_manifest)
            or tuple(str(p) for p in sorted(Path('artifacts').glob('*/panel.json'))) != panel_names):
        raise ValueError('input inventory changed at final boundary')
    report = dict(status='VERIFIED_FROZEN_NORMALIZED_KEYS_NOT_SOURCE_RECOVERY',
        spec=spec, spec_sha256=spec_sha, registry_sha256=registry_sha,
        held_groups=len(result['groups']), protected_states=len(result['protected']),
        novelty_keys=len(result['known']), novelty_rosters=len(roster_names),
        normalized_keys_sha256={key: set_sha(value) for key, value in result.items()},
        metadata_pins=len(reads.pins), input_pin_inventory_sha256=set_sha(reads.pins.items()),
        protected_registry_exact_match=True, live_REF_read=False,
        witness_replay_verified=False, recursive_input_graph_verified=False,
        source_recovery_authorized=False, native_launch_authorized=False,
        stop_authorized=False, runtime_verified=False, training_authorized=False,
        no_files_created=True,
        limitation='Frozen historical base only: future accepted banks/new rosters must be rebound before generation. Normalized metadata keys only; inherited non-adversarial reader, not transaction/process/ownership or witness validity proof.')
    return dict(context=result, inputs=dict(reads.pins), report=report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True)
    parser.add_argument('--spec-sha256', required=True)
    parser.add_argument('--registry', required=True)
    parser.add_argument('--registry-sha256', required=True)
    args = parser.parse_args()
    print(json.dumps(capture(args.spec, args.spec_sha256, args.registry,
                             args.registry_sha256)['report'], sort_keys=True, allow_nan=False))
