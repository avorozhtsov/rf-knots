"""PURE source-recovery proposal validator, NOT independent artifact verification.

All inputs are caller-supplied metadata/SHA CLAIMS. No filesystem, hash reads,
processes, search, writer, recovery or launch. A valid proposal grants NOTHING.
Actual bodies, SHA, complete historical inventory and ownership must later be
independently verified by a separately reviewed concrete coordinator.
"""
import copy
import json
import math
import re
from pathlib import PurePosixPath

DENIED = dict(stop_authorized=False, native_launch_authorized=False,
              runtime_verified=False, transaction_retry_authorized=False,
              source_recovery_authorized=False)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def path(value):
    require(type(value) is str and 0 < len(value) <= 4096, 'invalid path claim')
    parts = value.split('/')
    require(not value.startswith('/') and all(p not in ('', '.', '..') for p in parts),
            'relative canonical path required')
    return PurePosixPath(value)


def sha(value):
    require(type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None,
            'exact SHA256 claim required')
    return value


def finite_tree(value):
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        require(math.isfinite(value), 'nonfinite metadata')
        return
    if type(value) is list:
        for item in value:
            finite_tree(item)
        return
    if type(value) is dict:
        for key, item in value.items():
            require(type(key) is str, 'nonstring metadata key')
            finite_tree(item)
        return
    raise ValueError('non-JSON metadata')


def envelope(value):
    require(type(value) is dict and set(value) == {'path', 'sha256', 'body'},
            'pinned body claim envelope required')
    path(value['path']); sha(value['sha256'])
    require(type(value['body']) is dict, 'body claim required')
    return value['body']


def unique_ids(values):
    require(type(values) is list and all(type(x) is str and x for x in values),
            'explicit preserved ID inventory required')
    require(len(values) == len(set(values)), 'duplicate preserved ID')


def plan_recovery(*, old_namespace, new_namespace, old_manifest, old_ready,
                  failed_contract, failed_audit, parent_manifest, parent_audit,
                  failed_rosters, preserved, max_windows, search_version):
    """Validate claimed lineage and derive a bounded prospective schedule only.

    Search version must be the unchanged canonical adapter OR explicit prefix
    candidate; choosing the latter is NOT its technical acceptance/deployment.
    Budgets exclude model loading, audit and serialization overhead.
    """
    inputs = dict(old_namespace=old_namespace, new_namespace=new_namespace,
                  old_manifest=old_manifest, old_ready=old_ready,
                  failed_contract=failed_contract, failed_audit=failed_audit,
                  parent_manifest=parent_manifest, parent_audit=parent_audit,
                  failed_rosters=failed_rosters, preserved=preserved,
                  max_windows=max_windows, search_version=search_version)
    finite_tree(inputs)
    old, new = path(old_namespace), path(new_namespace)
    require(old.parts[0] == new.parts[0] == 'artifacts', 'explicit artifact namespaces required')
    require(old != new and old not in new.parents and new not in old.parents,
            'new namespace must be separate from frozen old source')
    require(type(max_windows) is int and 1 <= max_windows <= 4, 'bounded 1..4 windows required')
    require(search_version in ('verified_reduction_search_v28', 'prefix_aware_continuation_v1'),
            'explicit reviewed search-version choice required')
    m, ready, contract, failed, bank, audit = [envelope(v) for v in (
        old_manifest, old_ready, failed_contract, failed_audit, parent_manifest, parent_audit)]
    require(path(old_manifest['path']) == old/'manifest.json'
            and path(old_ready['path']) == old/'READY.json', 'old manifest/READY path differs')
    require(m.get('status') == 'window_yield_stop', 'only reviewed yield-stop incident supported')
    require(type(contract.get('first_batch')) is int and contract['first_batch'] == 1601,
            'this bridge is restricted to incident1601..1604')
    require(contract.get('batches') == 4 and contract.get('minimum_solved_views') == 8
            and contract.get('maximum_CPU_per_solved_view') == 300
            and contract.get('all_batches_count') is True, 'original window gate differs')
    first = contract['first_batch']; last = first+3; cursor = last+1
    require(type(m.get('next_batch')) is int and m['next_batch'] == cursor,
            'manifest cursor differs from closed failed range')
    failed_dir = old/f'window-{first:06d}-{last:06d}'
    require(path(failed_contract['path']) == failed_dir/'contract.json'
            and path(failed_audit['path']) == failed_dir/'yield-audit.json', 'failed-window paths differ')
    require(failed.get('passed') is False and failed.get('solved_normalized_views') == 7
            and failed.get('conditions') == 64 and failed.get('reference_labels') == 0
            and failed.get('all_batches_counted') is True, 'failed incident body differs')
    rows = failed.get('batches')
    require(type(rows) is list and len(rows) == 4
            and [r.get('batch') for r in rows] == list(range(first, cursor)), 'failed batch coverage differs')
    require(all(type(r.get('solved_views')) is int and 0 <= r['solved_views'] <= 4
                and type(r.get('cpu_seconds')) in (int, float) and r['cpu_seconds'] >= 0 for r in rows),
            'invalid failed batch metrics')
    require(sum(r['solved_views'] for r in rows) == 7, 'failed yield rows differ')
    cpu = failed.get('search_cpu_seconds')
    require(type(cpu) in (int, float) and 0 <= cpu/7 <= 300
            and abs(sum(r['cpu_seconds'] for r in rows)-cpu) <= 1e-8,
            'not the yield-only incident or CPU rows differ')
    require(ready.get('bank') == m.get('current_bank') and ready.get('audit') == m.get('current_audit'),
            'last accepted parent paths differ')
    require(path(parent_manifest['path']) == path(ready['bank'])/'manifest.json'
            and parent_audit['path'] == ready['audit'], 'parent body paths differ')
    require(parent_manifest['sha256'] == ready.get('manifest_sha256')
            == contract.get('parent_manifest_sha256') == audit.get('manifest_sha256'),
            'accepted parent manifest SHA claims differ')
    require(parent_audit['sha256'] == ready.get('audit_sha256')
            and audit.get('status') == 'passed_data_only', 'passed parent audit SHA/status differs')
    completed = m.get('completed')
    require(type(completed) is list and bool(completed), 'accepted window history required')
    tail = completed[-1]
    require(tail.get('first_batch') == first-4 and tail.get('last_batch') == first-1
            and tail.get('bank_sha256') == parent_manifest['sha256'], 'accepted predecessor differs')
    require(type(failed_rosters) is list and len(failed_rosters) == 4, 'all failed roster pins required')
    expected = {str(old/f'batch-{b:06d}'/'supply.json') for b in range(first, cursor)}
    require({r.get('path') for r in failed_rosters} == expected, 'failed roster coverage differs')
    for roster in failed_rosters:
        require(set(roster) == {'path', 'sha256'}, 'roster path/SHA claim required')
        sha(roster['sha256'])
    require(type(preserved) is dict and set(preserved) == {
        'accepted_path_ids', 'pending_path_ids', 'excluded_roster_pins', 'source_cursor'},
        'complete preserved metadata claim required')
    unique_ids(preserved['accepted_path_ids']); unique_ids(preserved['pending_path_ids'])
    require(preserved['source_cursor'] == cursor, 'preserved source cursor differs')
    exclusions = preserved['excluded_roster_pins']
    require(type(exclusions) is list and all(type(r) is dict and set(r) == {'path', 'sha256'}
                                           for r in exclusions), 'exclusion inventory required')
    require(len({r['path'] for r in exclusions}) == len(exclusions), 'duplicate exclusion path')
    for r in exclusions:
        path(r['path']); sha(r['sha256'])
    require(all(r in exclusions for r in failed_rosters), 'failed rosters missing from exclusions')
    schedule = [dict(first_batch=cursor+4*i, last_batch=cursor+4*i+3,
                     namespace=str(new/f'window-{cursor+4*i:06d}-{cursor+4*i+3:06d}'))
                for i in range(max_windows)]
    result = dict(status='VALIDATED_METADATA_CLAIMS_NOT_VERIFIED_RECOVERY',
                  inputs=copy.deepcopy(inputs), next_batch=cursor, windows=schedule,
                  source_contract=dict(seed=20261023460, batches=4, roots_per_batch=4,
                      conditions_per_window=64, minimum_solved_views=8,
                      maximum_CPU_per_solved_view=300, all_batches_count=True,
                      generation_CPU_per_batch=30, generation_opportunities_per_batch=256,
                      min_depth=4, max_depth=8, min_strands=3, max_strands=6,
                      search_simulations=16, search_CPU_per_condition=20,
                      weights=[10, 1000], seeds=[20261023461, 20261023462],
                      reference_is_training_label=False),
                  maximum_search_CPU_seconds=1280*max_windows,
                  maximum_generation_CPU_seconds=120*max_windows,
                  overhead_not_included=True, no_automatic_retry=True,
                  stop_on_first_failed_window=True,
                  failed_window_salvage_authorized=False, independent_verification_required=True,
                  **DENIED)
    json.dumps(result, allow_nan=False)
    return result
