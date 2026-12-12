import copy
import hashlib
import json
from pathlib import Path

import pytest

import verify_recovery_collection_v1 as v


def bodies():
    plan = dict(arguments=dict(namespace=v.SOURCE, windows=4, total_cpu=7200,
                               total_wall=14400), worker_cpu=6900, controller_cpu=296)
    worker = dict(status='COMPLETED_FIXED_COLLECTION_NOT_SOURCE_HEALTH', fixed_windows=4,
                  next_batch=1621, namespace=v.SOURCE, native_launch_authorized=False,
                  source_recovery_authorized=False, no_automatic_retry=True)
    parent = dict(status='COMPLETED_BOUNDED_COLLECTION_NOT_LIVE_RECOVERY', exit_code=0,
                  worker_completed=worker, native_launch_authorized=False,
                  source_recovery_authorized=False, no_automatic_retry=True)
    return plan, parent, worker


def test_completion():
    v.completed(*bodies())


@pytest.mark.parametrize('field,value', [('fixed_windows', 3), ('next_batch', 1620),
    ('source_recovery_authorized', True), ('native_launch_authorized', True),
    ('no_automatic_retry', False)])
def test_no_partial_or_live_permission(field, value):
    p, c, w = copy.deepcopy(bodies())
    w[field] = value
    c['worker_completed'] = w
    with pytest.raises(Exception):
        v.completed(p, c, w)


@pytest.mark.parametrize('code', [True, None, 1, -9])
def test_actual_reap_required(code):
    p, c, w = bodies()
    c['exit_code'] = code
    with pytest.raises(Exception):
        v.completed(p, c, w)


def metrics():
    return (dict(conditions=16, reference_labels=0, solved_normalized_views=2,
                 search_cpu_seconds=16, independently_replayed_episodes=16),
            [dict(result=dict(cpu_seconds=1, episodes=[{}])) for _ in range(16)])


def test_metrics():
    v.batch_metrics(*metrics())


@pytest.mark.parametrize('change', ['missing', 'cpu', 'nan', 'episodes', 'reference'])
def test_metrics_reject(change):
    c, s = metrics()
    if change == 'missing': s.pop()
    elif change == 'cpu': s[0]['result']['cpu_seconds'] = 2
    elif change == 'nan': s[0]['result']['cpu_seconds'] = float('nan')
    elif change == 'episodes': s[0]['result']['episodes'] = []
    else: c['reference_labels'] = 1
    with pytest.raises(Exception): v.batch_metrics(c, s)


def test_actual_file_chain_and_tamper(tmp_path):
    def put(path, body):
        data = json.dumps(body).encode()
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()
    previous = put(tmp_path/'STARTED.json', dict(transaction_id='x'))
    for i in range(1, 4):
        previous = put(tmp_path/f'event-{i:06d}.json',
            dict(transaction_id='x', sequence=i, previous_sha256=previous, event='test'))
    assert len(v.chain(v.InventoryReads(), tmp_path, 'x')) == 3
    (tmp_path/'event-000002.json').unlink()
    with pytest.raises(Exception): v.chain(v.InventoryReads(), tmp_path, 'x')


@pytest.fixture
def schedule(tmp_path, monkeypatch):
    """Synthetic JSON/content only: no RF import, model, search or replay."""
    monkeypatch.chdir(tmp_path)
    def put(path, body):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(body, sort_keys=True).encode()
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()
    plan, parent, worker = bodies()
    plan['reviewed_inputs'] = {'scripts/synthetic-review.json':
        put('scripts/synthetic-review.json', {'fixture_only': True})}
    monkeypatch.setattr(v, 'PROTOCOL_SHA', put(v.PROTOCOL, plan))
    monkeypatch.setattr(v, 'INCIDENT_PINS', {})
    actual = dict(plan, parent_pid=123, deadline=100)
    request_sha = put(v.CONTROL+'/PLAN.json', actual)
    put(v.CONTROL+'/BOOTSTRAP.json', dict(request_sha256=request_sha,
        parent_pid=123, pid=456, cpu=[6900,6900], deadline=100))
    wp_sha = put(v.WORKER+'/WORKER_PLAN.json', dict(arguments=plan['arguments'],
        CPU_limit=dict(pid=456,parent_pid=123), immutable_inputs={}))
    inputs = {v.WORKER+'/WORKER_PLAN.json': wp_sha}
    def row(folder, number):
        name = f'path-{number}.json'
        return dict(file=name, sha256=put(folder+'/'+name, dict(path_id=str(number))))
    previous_bank = 'artifacts/old-bank'
    paths = [row(previous_bank, 0)]
    old_manifest_sha = put(previous_bank+'/manifest.json',
        dict(paths=paths, quarantined_path_ids=[]))
    previous_audit = 'artifacts/old-audit.json'
    old_audit_sha = put(previous_audit, dict(status='passed_data_only',
        manifest_sha256=old_manifest_sha))
    put('artifacts/random-TRAIN-stream-v30/READY.json', dict(bank=previous_bank,
        audit=previous_audit, manifest_sha256=old_manifest_sha, audit_sha256=old_audit_sha))
    entries = []; events = []
    for offset, first in enumerate(range(1605,1621,4)):
        window = v.SOURCE+f'/window-{first:06d}-{first+3:06d}'
        details = dict(first_batch=first,last_batch=first+3)
        events.append(('WINDOW_BEGIN', details))
        required = {}
        for batch in range(first,first+4):
            d = v.SOURCE+f'/batch-{batch:06d}'
            context_sha = put(v.WORKER+f'/context-{batch:06d}.json',
                dict(batch=batch, inputs=inputs))
            events.append(('BATCH_CONTEXT_BOUND', dict(batch=batch,context_sha256=context_sha)))
            put(d+'/contract.json', dict(batch=batch,seed=20261023460,opportunities=256,
                supply_CPU=30,requested_views=4,minimum_groups=4,min_depth=4,max_depth=8,
                max_strands=6,first_generator_index=batch*256,reference_is_training_label=False,
                inputs=inputs))
            put(d+'/supply.json', dict(status='completed',rows=[{}]*4,training_labels=0))
            actor_file = d+'/actor-payload.json'
            actor = dict(file=actor_file,sha256=put(actor_file, {'synthetic':True}))
            put(d+'/actor.json', actor)
            for r in range(4):
                for weight in (10,1000):
                    for seed in (20261023461,20261023462):
                        put(d+f'/search-{r}-{weight}-{seed}.json', dict(root=r,weight=weight,
                            seed=seed,actor=actor,result=dict(cpu_seconds=1,episodes=[])))
            name = d+'/collection.json'
            required[name] = put(name, dict(conditions=16,reference_labels=0,
                solved_normalized_views=2,search_cpu_seconds=16,independently_replayed_episodes=0))
        for path, body in [(window+'/yield-audit.json', dict(passed=True,conditions=64,
            all_batches_counted=True,reference_labels=0,solved_normalized_views=8,
            search_cpu_seconds=64,batches=[dict(batch=i) for i in range(first,first+4)])),
            (window+'/contract.json',dict(first_batch=first,batches=4,minimum_solved_views=8,
                maximum_CPU_per_solved_view=300,all_batches_count=True))]:
            required[path] = put(path,body)
        bank = window+'/bank'
        for index in range(offset+1): row(bank,index)
        paths = paths+[row(bank,offset+1)]
        bank_sha = put(bank+'/manifest.json',dict(parent_bank=previous_bank,
            parent_audit=previous_audit,paths=paths,quarantined_path_ids=[],
            new_path_ids=[str(offset+1)],inputs=dict(required,**inputs)))
        audit = window+'/bank-audit/report.json'
        audit_sha = put(audit,dict(status='passed_data_only',manifest_sha256=bank_sha,
            full_paths_replayed=len(paths),new_paths=1))
        entries.append(dict(first_batch=first,last_batch=first+3,bank_sha256=bank_sha))
        events.append(('WINDOW_COMMITTED',details))
        previous_bank, previous_audit = bank,audit
    put(v.SOURCE+'/manifest.json',dict(status='ready_for_next_batch',next_batch=1621,
        completed=entries,current_bank=bank,current_audit=audit))
    put(v.SOURCE+'/READY.json',dict(bank=bank,audit=audit,manifest_sha256=bank_sha,
        audit_sha256=audit_sha))
    put(v.WORKER+'/WORKER_COMPLETED.json',worker)
    put(v.CONTROL+'/COMPLETED.json',parent)
    def journal(folder, transaction, items):
        previous = put(folder+'/STARTED.json',dict(transaction_id=transaction))
        for index,(event,details) in enumerate(items,1):
            previous = put(folder+f'/event-{index:06d}.json', dict(transaction_id=transaction,
                previous_sha256=previous,sequence=index,event=event,details=details))
    journal(v.WORKER,'bounded-random-recovery-worker-v1',
        events+[('WORKER_PAYLOAD_COMPLETED',worker)])
    journal(v.CONTROL,'bounded-recovery-controller-v1', [('WORKER_LAUNCHED',{}),
        ('BOOTSTRAP_VERIFIED',{}),('WORKER_REAPED_AND_COMPLETED',parent)])
    return tmp_path, put


def test_full_synthetic_schedule(schedule):
    root, _ = schedule
    report = v.verify(root)
    assert report['new_semantic_paths'] == 4
    assert len(report['windows']) == 4 and report['conditions'] == 256
    assert report['source_installation_authorized'] is False


@pytest.mark.parametrize('target', ['failure','context','shard','row','journal','ready'])
def test_full_schedule_tamper(schedule, target):
    root, put = schedule
    if target == 'failure': put(v.CONTROL+'/FAILED.json', {})
    elif target == 'context': put(v.WORKER+'/context-001605.json', {})
    elif target == 'shard': put(v.SOURCE+'/batch-001605/search-0-10-20261023461.json', {})
    elif target == 'row': put(v.SOURCE+'/window-001605-001608/bank/path-0.json', {})
    elif target == 'journal': put(v.WORKER+'/event-000002.json', {})
    else: put(v.SOURCE+'/READY.json', {})
    with pytest.raises(Exception): v.verify(root)
