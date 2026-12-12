"""Read-only incident/parent inventory binding; no recovery or health permission."""
import argparse
import hashlib
import json
from pathlib import Path

from source_recovery_bridge_v1 import plan_recovery

OLD = Path('artifacts/random-TRAIN-stream-v30')
INCIDENT_PINS = {
    str(OLD/'manifest.json'): 'f23300904128f58341f99b3c5ff360d2675823759f5bfc2fdfd514e585bcea5d',
    str(OLD/'READY.json'): 'addcc36790d86856412082a39fcd5ce531ebb44c4efca423fa49f19074f7af8d',
    str(OLD/'window-001601-001604/contract.json'): '69fa4e60bad3f138df53327edc187eb063acb1375618db2364cc4c9e09e10934',
    str(OLD/'window-001601-001604/yield-audit.json'): '23a0cfa782586a144080efa39da7e600cd01acd622cc87e34fbdde620cc1e8af',
}


class Reads:
    def __init__(self):
        self.pins = {}

    def read(self, path, expected=None):
        path = str(path)
        raw = Path(path).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if expected is not None and actual != expected:
            raise ValueError('pinned metadata changed: '+path)
        if path in self.pins and self.pins[path] != actual:
            raise ValueError('metadata raced earlier read: '+path)
        self.pins[path] = actual
        return dict(path=path, sha256=actual, body=json.loads(raw))

    def finish(self):
        for path, expected in self.pins.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                raise ValueError('metadata changed at final boundary: '+path)


def inspect(new_namespace, spec, spec_sha, max_windows, search_version):
    if Path(new_namespace).exists():
        raise ValueError('future recovery namespace already exists; do not reuse')
    reads = Reads()
    old = {name: reads.read(name, expected) for name, expected in INCIDENT_PINS.items()}
    manifest, ready, contract, failed = [old[str(p)] for p in (
        OLD/'manifest.json', OLD/'READY.json', OLD/'window-001601-001604/contract.json',
        OLD/'window-001601-001604/yield-audit.json')]
    parent = reads.read(Path(ready['body']['bank'])/'manifest.json', ready['body']['manifest_sha256'])
    audit = reads.read(ready['body']['audit'], ready['body']['audit_sha256'])
    settings = reads.read(spec, spec_sha)['body']
    if (settings['random_positive_bank'] != ready['body']['bank']
            or settings['random_positive_bank_sha256'] != parent['sha256']):
        raise ValueError('explicit frozen spec is not bound to accepted random parent')
    accepted = []
    for entry in parent['body']['paths']:
        if Path(entry['file']).name != entry['file']:
            raise ValueError('single parent bank filename required')
        row = reads.read(Path(ready['body']['bank'])/entry['file'], entry['sha256'])['body']
        accepted.append(row['path_id'])
    if len(set(accepted)) != len(accepted):
        raise ValueError('duplicate accepted semantic path')
    active = set(settings['fresh_random_ids'])
    if not active <= set(accepted):
        raise ValueError('active accepted IDs missing from parent')
    roster_paths = sorted(OLD.glob('batch-*/supply.json'))
    # This verifies the current source namespace only, not every ancestral
    # source/panel/global exclusion registry. Future coordinator must bind those.
    batch_ids = [int(p.parent.name.split('-')[1]) for p in roster_paths]
    if batch_ids != list(range(61, 1605)):
        raise ValueError('current namespace roster inventory incomplete or changed')
    exclusions = []
    for p in roster_paths:
        envelope = reads.read(p)
        exclusions.append(dict(path=envelope['path'], sha256=envelope['sha256']))
    failed_rosters = [e for e in exclusions if int(Path(e['path']).parent.name.split('-')[1]) >= 1601]
    # READY is exactly the bank already bound by this spec. Rows excluded from
    # fresh_random_ids may be pre-A/quarantined evidence, NOT pending intake.
    pending = []
    proposal = plan_recovery(old_namespace=str(OLD), new_namespace=new_namespace,
        old_manifest=manifest, old_ready=ready, failed_contract=contract,
        failed_audit=failed, parent_manifest=parent, parent_audit=audit,
        failed_rosters=failed_rosters,
        preserved=dict(accepted_path_ids=accepted,
            pending_path_ids=pending, excluded_roster_pins=exclusions,
            source_cursor=1605), max_windows=max_windows, search_version=search_version)
    reads.finish()
    return dict(status='BOUND_INCIDENT_METADATA_NOT_VERIFIED_SOURCE_RECOVERY',
        incident_and_parent_bytes_verified=True, current_namespace_rosters_verified=len(exclusions),
        global_exclusion_inventory_verified=False, witness_replay_verified=False,
        proposed_namespace=new_namespace, frozen_spec=spec, frozen_spec_sha256=spec_sha,
        accepted_path_ids=len(accepted), active_path_ids=len(active),
        metadata_pending_path_ids=0,
        retained_not_active_path_ids=len(set(accepted)-active),
        pending_boundary_note='READY manifest equals frozen spec bank; inactive historical rows are not pending',
        metadata_pin_count=len(reads.pins),
        metadata_pin_inventory_sha256=hashlib.sha256(json.dumps(reads.pins,sort_keys=True).encode()).hexdigest(),
        windows=proposal['windows'], source_contract=proposal['source_contract'],
        maximum_search_CPU_seconds=proposal['maximum_search_CPU_seconds'],
        maximum_generation_CPU_seconds=proposal['maximum_generation_CPU_seconds'],
        no_files_created=True, no_automatic_retry=True,
        stop_on_first_failed_window=proposal['stop_on_first_failed_window'],
        source_recovery_authorized=False,
        stop_authorized=False, native_launch_authorized=False, runtime_verified=False,
        limitation='Metadata binding only; ancestry/exclusion/certificate and real ownership-safe integration remain unverified.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new-namespace', required=True)
    parser.add_argument('--spec', required=True)
    parser.add_argument('--spec-sha256', required=True)
    parser.add_argument('--max-windows', type=int, required=True)
    parser.add_argument('--search-version', choices=['verified_reduction_search_v28','prefix_aware_continuation_v1'], required=True)
    args = parser.parse_args()
    print(json.dumps(inspect(args.new_namespace,args.spec,args.spec_sha256,
                             args.max_windows,args.search_version),sort_keys=True,allow_nan=False),flush=True)


if __name__ == '__main__':
    main()
