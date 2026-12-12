"""Read-only INITIAL recovery-source binding, no collection or launch mode.

Composes incident lineage with independently reconstructed normalized keys and
an explicit current REF identity. This is not a supervisor recovery or a runtime
capability. An eventual collector must refresh banks/append its rosters per batch.
"""
import argparse
import hashlib
import json
from pathlib import Path

from frozen_source_context_v1 import capture
from inspect_source_recovery_v1 import inspect, INCIDENT_PINS
from source_exclusion_inventory_v1 import discovery
from v33_phase_evidence_v3 import ReadSet, require

REF = 'artifacts/continuous-r2-current-training.json'
SEARCH = 'verified_reduction_search_v28'
DEPENDENCIES = [
    'scripts/recovery_source_binding_v1.py', 'tests/test_recovery_source_binding_v1.py',
    'scripts/frozen_source_context_v1.py', 'tests/test_frozen_source_context_v1.py',
    'scripts/source_exclusion_inventory_v1.py', 'tests/test_source_exclusion_inventory_v1.py',
    'scripts/inspect_source_recovery_v1.py', 'tests/test_inspect_source_recovery_v1.py',
    'scripts/source_recovery_bridge_v1.py', 'tests/test_source_recovery_bridge_v1.py',
    'scripts/v33_phase_evidence_v3.py', 'tests/test_v33_phase_evidence_v3.py',
    'scripts/v33_handoff_phase_v3.py', 'tests/test_v33_handoff_phase_v3.py',
]


def ceilings(windows, cpu, wall):
    require(type(windows) is int and 1 <= windows <= 4, 'fixed 1..4 windows required')
    require(type(cpu) is int and 1400*windows <= cpu <= 14400,
            'explicit total CPU ceiling must cover nominal work and be <=14400s')
    require(type(wall) is int and cpu <= wall <= 28800,
            'explicit wall ceiling must cover CPU budget and be <=28800s')
    return dict(fixed_windows=windows, nominal_search_CPU_seconds=1280*windows,
                nominal_generation_CPU_seconds=120*windows,
                total_CPU_seconds=cpu, total_wall_seconds=wall,
                overhead_included_in_total=True, launch_free_GiB=16,
                runtime_free_GiB=12, hard_limit_enforcement_implemented=False)


def merge_pins(*maps):
    result = {}
    for pins in maps:
        require(type(pins) is dict, 'pin maps required')
        for path, expected in pins.items():
            require(path not in result or result[path] == expected, 'conflicting bound SHA: '+path)
            result[path] = expected
    return result


def repository_pins(root, pins):
    result = {}
    for name, expected in pins.items():
        path = Path(name)
        if path.is_absolute():
            require(path.is_relative_to(root), 'outside repository input pin')
            path = path.relative_to(root)
        require(path.parts and '..' not in path.parts, 'invalid repository input pin')
        key = str(path)
        require(key not in result or result[key] == expected, 'conflicting relative pin alias')
        result[key] = expected
    return result


def bind(root, *, namespace, spec, spec_sha, ref_sha, registry, registry_sha,
         windows, total_cpu, total_wall):
    """Return initial context/pins/proposal, never create a recovery namespace.

    Canonical search ONLY in this binding version. Prefix-aware search needs
    its own actual tree-prefix integration and prospective review, not a flag.
    Explicit current REF refuses using historical133 as future-complete input.
    """
    limits = ceilings(windows, total_cpu, total_wall)
    root = Path(root)
    require(Path.cwd().resolve() == root, 'explicit repository cwd required')
    initial_inventory = discovery()
    reads = ReadSet(root)
    current = reads.read(REF, ref_sha)['body']
    require(current.get('spec') == spec and current.get('spec_sha256') == spec_sha,
            'frozen spec must match explicitly pinned current REF')
    settings = reads.read(spec, spec_sha)['body']
    require(settings.get('version') == 'connected-v30', 'current accepted V30 spec required')
    require(reads.absent(namespace), 'new recovery namespace required; no retry/resume')
    incident = {p: reads.read(p, h)['body'] for p, h in INCIDENT_PINS.items()}
    ready = incident['artifacts/random-TRAIN-stream-v30/READY.json']
    audit_path, audit_sha = ready['audit'], ready['audit_sha256']
    reads.read(audit_path, audit_sha, limit=64*1024*1024)
    proposal = inspect(namespace, spec, spec_sha, windows, SEARCH)
    frozen = capture(spec, spec_sha, registry, registry_sha)
    report = frozen['report']
    require(report.get('protected_registry_exact_match') is True and
            report.get('spec_sha256') == spec_sha and
            all(report.get(k) is False for k in ['source_recovery_authorized',
                'native_launch_authorized', 'stop_authorized', 'runtime_verified', 'training_authorized']),
            'normalized context is not the expected preparation-only result')
    # Both helpers must agree on the same incident-era roster population.
    require(report['novelty_rosters'] == 1663 and proposal['metadata_pending_path_ids'] == 0,
            'unexpected ancestry or accepted-parent boundary')
    dependency_pins = {}
    for name in DEPENDENCIES:
        dependency_pins[name] = reads.read(name, binary=True)['sha256']
    pins = repository_pins(root, merge_pins(frozen['inputs'], INCIDENT_PINS, dependency_pins,
                      {REF: ref_sha, spec: spec_sha, registry: registry_sha, audit_path: audit_sha}))
    reads.pins(pins)
    # Recheck the incident and current REF bytes as well as every virtual bank
    # row. Reading an advancing live progress counter is intentionally avoided.
    require(reads.read(REF, ref_sha)['body'] == current, 'current REF raced binding')
    require(discovery() == initial_inventory, 'initial exclusion inventory changed')
    reads.finish()
    require(discovery() == initial_inventory, 'exclusion inventory changed at final boundary')
    proof = dict(status='BOUND_INITIAL_RECOVERY_SOURCE_NOT_EXECUTION',
        namespace=namespace, source_cursor=1605, search_version=SEARCH,
        frozen_spec=spec, frozen_spec_sha256=spec_sha, frozen_REF_sha256=ref_sha,
        registry_sha256=registry_sha, windows=proposal['windows'],
        source_contract=proposal['source_contract'], limits=limits,
        source_stop_status=incident['artifacts/random-TRAIN-stream-v30/manifest.json']['status'],
        accepted_path_ids=proposal['accepted_path_ids'], active_path_ids=proposal['active_path_ids'],
        protected_groups=report['held_groups'], protected_states=report['protected_states'],
        known_keys=report['novelty_keys'], input_pin_count=len(pins),
        input_inventory_sha256=hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest(),
        current_REF_checked=True, initial_binding_only=True,
        per_batch_bank_refresh_required=True, monotonic_new_roster_append_required=True,
        stop_on_first_failed_window=True, no_automatic_retry=True,
        collection_authorized=False, source_recovery_authorized=False,
        native_launch_authorized=False, stop_authorized=False, runtime_verified=False,
        no_files_created=True, witness_replay_verified=False,
        limitation='Initial byte/key binding only; no hard resource watchdog, collector integration, ownership/process/healthy-source proof or execution review.')
    return dict(context=frozen['context'], inputs=pins, report=proof)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ['namespace', 'spec', 'spec-sha256', 'ref-sha256', 'registry', 'registry-sha256']:
        parser.add_argument('--'+flag, required=True)
    for flag in ['windows', 'total-cpu-seconds', 'total-wall-seconds']:
        parser.add_argument('--'+flag, required=True, type=int)
    args = parser.parse_args()
    value = bind(Path.cwd().resolve(), namespace=args.namespace, spec=args.spec,
        spec_sha=args.spec_sha256, ref_sha=args.ref_sha256, registry=args.registry,
        registry_sha=args.registry_sha256, windows=args.windows,
        total_cpu=args.total_cpu_seconds, total_wall=args.total_wall_seconds)
    print(json.dumps(value['report'], sort_keys=True, allow_nan=False))
