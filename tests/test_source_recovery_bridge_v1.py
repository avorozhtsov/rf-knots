"""Pure invented metadata fixtures, never actual RF data or control adapters."""
import copy
import pytest
from source_recovery_bridge_v1 import plan_recovery, DENIED


def envelope(path, body, digest='a'*64):
    return dict(path=path, sha256=digest, body=body)


def claims():
    old = 'artifacts/frozen-source'; bank = old+'/window-001597-001600/bank'
    audit = old+'/window-001597-001600/bank-audit/report.json'
    rosters = [dict(path=old+f'/batch-{b:06d}/supply.json', sha256='b'*64)
               for b in range(1601, 1605)]
    return dict(old_namespace=old, new_namespace='artifacts/new-source',
        old_manifest=envelope(old+'/manifest.json', dict(status='window_yield_stop', next_batch=1605,
            current_bank=bank, current_audit=audit,
            completed=[dict(first_batch=1597, last_batch=1600, bank_sha256='a'*64)])),
        old_ready=envelope(old+'/READY.json', dict(bank=bank, audit=audit,
            manifest_sha256='a'*64, audit_sha256='a'*64)),
        failed_contract=envelope(old+'/window-001601-001604/contract.json', dict(
            first_batch=1601, batches=4, minimum_solved_views=8,
            maximum_CPU_per_solved_view=300, all_batches_count=True,
            parent_manifest_sha256='a'*64)),
        failed_audit=envelope(old+'/window-001601-001604/yield-audit.json', dict(
            passed=False, solved_normalized_views=7, conditions=64, reference_labels=0,
            all_batches_counted=True, search_cpu_seconds=400.,
            batches=[dict(batch=b, solved_views=1 if b == 1601 else 2, cpu_seconds=100.)
                     for b in range(1601, 1605)])),
        parent_manifest=envelope(bank+'/manifest.json', dict(paths=[])),
        parent_audit=envelope(audit, dict(status='passed_data_only', manifest_sha256='a'*64)),
        failed_rosters=rosters,
        preserved=dict(accepted_path_ids=['accepted-a'], pending_path_ids=['pending-a'],
                       excluded_roster_pins=copy.deepcopy(rosters), source_cursor=1605),
        max_windows=2, search_version='verified_reduction_search_v28')


def test_deterministic_schedule_permissions_copy_and_budgets():
    source = claims(); before = copy.deepcopy(source)
    result = plan_recovery(**source)
    assert source == before
    assert result == plan_recovery(**source)
    assert [(w['first_batch'], w['last_batch']) for w in result['windows']] == [(1605,1608),(1609,1612)]
    assert result['maximum_search_CPU_seconds'] == 2560
    assert result['maximum_generation_CPU_seconds'] == 240
    assert result['no_automatic_retry'] and result['independent_verification_required']
    assert result['stop_on_first_failed_window'] is True
    assert result['source_contract']['min_strands'] == 3
    assert all(result[k] is False for k in DENIED)
    assert result['status'] == 'VALIDATED_METADATA_CLAIMS_NOT_VERIFIED_RECOVERY'
    result['inputs']['preserved']['accepted_path_ids'].append('independent')
    assert source == before


@pytest.mark.parametrize('version', ['verified_reduction_search_v28', 'prefix_aware_continuation_v1'])
def test_explicit_search_choices_neither_authorizes_execution(version):
    source = claims(); source['search_version'] = version; source['max_windows'] = 4
    result = plan_recovery(**source)
    assert result['windows'][-1]['last_batch'] == 1620
    assert result['maximum_search_CPU_seconds'] == 5120
    assert result['maximum_generation_CPU_seconds'] == 480
    assert result['source_contract']['minimum_solved_views'] == 8
    assert not result['source_recovery_authorized']


@pytest.mark.parametrize('mutation', [
    lambda s: s.update(new_namespace=s['old_namespace']),
    lambda s: s.update(new_namespace=s['old_namespace']+'/new'),
    lambda s: s.update(new_namespace='artifacts/../new'),
    lambda s: s.update(max_windows=5),
    lambda s: s.update(max_windows=0),
    lambda s: s.update(max_windows=True),
    lambda s: s.update(search_version='new-unreviewed-search'),
    lambda s: s['old_manifest']['body'].update(status='ready_for_next_batch'),
    lambda s: s['old_manifest']['body'].update(next_batch=1601),
    lambda s: s['failed_contract']['body'].update(first_batch=1600),
    lambda s: s['failed_contract']['body'].update(batches=5),
    lambda s: s['failed_contract']['body'].update(minimum_solved_views=7),
    lambda s: s['failed_contract']['body'].update(maximum_CPU_per_solved_view=301),
    lambda s: s['failed_contract']['body'].update(all_batches_count=False),
    lambda s: s['failed_audit']['body'].update(passed=True),
    lambda s: s['failed_audit']['body'].update(search_cpu_seconds=float('nan')),
    lambda s: s['failed_audit']['body'].update(search_cpu_seconds=4000),
    lambda s: s['failed_audit']['body']['batches'].pop(),
    lambda s: s['old_ready']['body'].update(bank='artifacts/wrong-bank'),
    lambda s: s['parent_audit']['body'].update(status='failed'),
    lambda s: s['parent_manifest'].update(sha256='c'*64),
    lambda s: s['parent_manifest'].update(sha256='not-SHA'),
    lambda s: s['old_manifest']['body']['completed'][-1].update(last_batch=1604),
    lambda s: s['failed_rosters'].pop(),
    lambda s: s['preserved']['excluded_roster_pins'].pop(),
    lambda s: s['preserved'].update(source_cursor=1600),
    lambda s: s['preserved']['accepted_path_ids'].append('accepted-a'),
    lambda s: s['preserved']['excluded_roster_pins'].append(
        copy.deepcopy(s['preserved']['excluded_roster_pins'][0])),
])
def test_refuses_invalid_claims_without_actions(mutation):
    source = claims(); mutation(source)
    with pytest.raises(ValueError): plan_recovery(**source)


def test_no_completeness_or_actual_sha_proof_is_claimed():
    # These are invented SHA claims and deliberately empty parent paths; accepted
    # metadata syntax must NEVER imply actual artifact/ID completeness validation.
    result = plan_recovery(**claims())
    assert result['independent_verification_required'] is True
    assert not result['runtime_verified'] and not result['source_recovery_authorized']
