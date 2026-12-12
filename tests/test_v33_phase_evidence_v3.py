"""Disposable filesystem/catalogue tests ONLY. No real worker control."""
import json
import os
from pathlib import Path
import pytest
import v33_phase_evidence_v3 as module


@pytest.fixture
def scene(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setattr(module.time, 'time', lambda: 10000.)
    def put(name, body, stamp=9500):
        p = root/name;p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body if isinstance(body, bytes) else json.dumps(body).encode())
        os.utime(p, (stamp, stamp))
        return module.digest(p)
    base = 'artifacts/connected-learning-live-v30'
    old_path = 'artifacts/continuous-r2-start-spec-connected-v30-108.json'
    next_path = 'artifacts/continuous-r2-start-spec-connected-v30-109.json'
    out = 'artifacts/continuous-r2-connected-v30-108'
    parent = out+'/step-100.pt'
    parent_sha = put(parent, b'fake FULL bytes; not a model update')
    put(out+'/manifest.json', dict(status='checkpointed', stop_reason='user_stop_request',
        optimizer_steps=100, checkpoints=[dict(file='step-100.pt', step=100, sha256=parent_sha)]))
    old_sha = put(old_path, dict(version='connected-v30', out=out))
    put(out+'/STOP_REQUEST', dict(reason=module.HOURLY_REASON), 9000)
    put(base+'/state.json', dict(status='VERIFIED_ACTIVE', supply_stopped=False,
                                main_intake_stopped=False))
    put('artifacts/continuous-train-mcts-v2/manifest.json', dict(status='collecting'))
    put('artifacts/random-TRAIN-stream-v30/manifest.json', dict(status='ready_for_next_batch'))
    put('artifacts/continuous-r2-current-training.json', dict(spec=old_path, spec_sha256=old_sha))
    code_sha = put('scripts/pinned.py', b'pinned code')
    banks = {}
    for label in ['main', 'random']:
        bank = 'artifacts/'+label+'/bank'
        manifest_sha = put(bank+'/manifest.json', dict(inputs={'scripts/pinned.py': code_sha}))
        audit = 'artifacts/'+label+'/audit.json'
        audit_sha = put(audit, dict(status='passed_data_only', manifest_sha256=manifest_sha))
        body = dict(bank=bank, manifest_sha256=manifest_sha, audit=audit, audit_sha256=audit_sha)
        ready_path = f'{base}/round-109-{label}-READY.json'
        put(ready_path, body);banks[label] = body
    rows = [dict(identity_verified=True, pid=42, ppid=1, started=8000,
                 command_sha256='f'*64, script='scripts/resume_after_transport_review_v31a.py',
                 argv=['python','scripts/resume_after_transport_review_v31a.py'], role='owner'),
            dict(identity_verified=True, pid=43, ppid=42, started=9950,
                 command_sha256='e'*64, script='scripts/train_connected_learning_live_v30.py',
                 argv=['python','scripts/train_connected_learning_live_v30.py','--spec',next_path,
                       '--stop-after','2'], role='phase')]
    monkeypatch.setattr(module, 'processes', lambda root: rows.copy())
    cpu_name = base+'/round-109-CPU/report.json'
    body = dict(status='passed_balanced_CPU_v29', updates=6, AdamW_states=71,
        source_sha256=parent_sha, positive_bank_sha256=banks['main']['manifest_sha256'],
        random_positive_bank_sha256=banks['random']['manifest_sha256'],
        weights_saved=False, active_clock_modified=False, inputs={'scripts/pinned.py':code_sha},
        results=[dict(offset=n, target_share=w, actual_share=w, F_norm=1., MCTS_norm=1.,
                      source='retained' if i%2==0 else 'random') for i,(n,w) in enumerate(
                          zip([0,1,2000,2001,4000,4001],[.2,.2,.35,.35,.5,.5]))])
    cpu_sha = put(cpu_name, body, 9700)
    spec = dict(version='connected-v30', out='artifacts/continuous-r2-connected-v30-109',
        parent=parent, parent_sha256=parent_sha, parent_step=100, cpu_report=cpu_name,
        cpu_report_sha256=cpu_sha, positive_bank=banks['main']['bank'],
        random_positive_bank=banks['random']['bank'],
        positive_bank_sha256=banks['main']['manifest_sha256'],
        random_positive_bank_sha256=banks['random']['manifest_sha256'], commissioning_updates=2)
    next_sha = put(next_path, spec)
    return dict(root=root, put=put, old_path=old_path, old_sha=old_sha, rows=rows, base=base,
                next_path=next_path, next_sha=next_sha, spec=spec, cpu_name=cpu_name, out=out)


def collect(scene):
    result = module.collect(scene['root'], scene['old_path'], scene['old_sha'])
    for key in ['stop_authorized','native_launch_authorized','runtime_verified','transaction_retry_authorized']:
        assert result[key] is False
    return result


def test_owned_commission_with_older_marker(scene):
    result = collect(scene)
    assert result['status'] == 'PENDING_PHASE_ONLY', result
    assert result['phase'] == 'COMMISSION'


def test_CPU_with_not_yet_existing_output_directory(scene):
    # Remove ONLY disposable temp fixture files, never actual artifacts.
    (scene['root']/scene['next_path']).unlink()
    (scene['root']/scene['cpu_name']).unlink()
    (scene['root']/scene['cpu_name']).parent.rmdir()
    scene['rows'][1].update(script='scripts/smoke_balanced_new_mcts_f_v30.py', started=9100,
        argv=['python','scripts/smoke_balanced_new_mcts_f_v30.py','--main-ready',
              scene['base']+'/round-109-main-READY.json','--random-ready',
              scene['base']+'/round-109-random-READY.json','--out',scene['base']+'/round-109-CPU'])
    assert collect(scene)['phase'] == 'CPU'


def test_prepare_without_worker_or_next_spec(scene):
    (scene['root']/scene['next_path']).unlink();scene['rows'].pop()
    assert collect(scene)['phase'] == 'PREPARE'


def startup(scene):
    s = scene['spec']
    c = dict(file='step-102.pt', sha256=scene['put'](s['out']+'/step-102.pt', b'native bytes'), step=102)
    metrics = dict.fromkeys(['F_loss','positive_loss','F_raw_full_norm','MCTS_raw_full_norm',
        'F_effective_full_norm','MCTS_effective_full_norm','combined_grad_norm','balance_ema_f'], 1.)
    metrics.update(actual_MCTS_norm_share=.5, target_MCTS_norm_share=.5, aux_loss=0,
                   rehearsal_encoder_grad_norm=0, real_AdamW_steps_this_update=1)
    audit = dict(status='passed_native_MPS_balanced_fresh_MCTS_F', updates=2, AdamW_states=71,
        parent_sha256=s['parent_sha256'], spec_sha256=scene['next_sha'], checkpoint=c,
        consumption=dict(retained=1, random=1, new_retained=1, new_random=1), metrics=metrics)
    scene['put'](s['out']+'/commissioning-audit.json', audit)
    scene['put']('artifacts/continuous-r2-current-training.json',
                 dict(spec=scene['next_path'], spec_sha256=scene['next_sha'], registered_step=102))
    scene['rows'][1]['argv'] = ['python','scripts/train_connected_learning_live_v30.py',
                                '--spec',scene['next_path'],'--resume']
    return audit


def test_startup_is_pending_not_runtime(scene):
    startup(scene)
    assert collect(scene)['phase'] == 'STARTUP'


@pytest.mark.parametrize('change', ['sha','parent','step','aux','consumption','checkpoint'])
def test_invalid_native_audit_never_pending(scene, change):
    audit = startup(scene)
    if change == 'sha':audit['spec_sha256'] = '0'*64
    if change == 'parent':audit['parent_sha256'] = '0'*64
    if change == 'step':audit['checkpoint']['step'] = 103
    if change == 'aux':audit['metrics']['aux_loss'] = 1
    if change == 'consumption':audit['consumption']['new_random'] = 0
    if change == 'checkpoint':audit['checkpoint']['sha256'] = '0'*64
    scene['put'](scene['spec']['out']+'/commissioning-audit.json', audit)
    assert collect(scene)['status'] == 'REQUIRES_REVIEW'


@pytest.mark.parametrize('change', ['CPUsha','CPUinput','CPUbody','READY','bank','anchor','REF','source','root','duplicate','parent','deadline','worker'])
def test_refuse_changed_evidence(scene, change):
    put = scene['put']
    if change == 'CPUsha':put(scene['cpu_name'], json.loads((scene['root']/scene['cpu_name']).read_text()), 9701)
    if change == 'CPUsha':
        p=scene['root']/scene['cpu_name'];p.write_bytes(p.read_bytes()+b'\n')
    if change == 'CPUinput':put('scripts/pinned.py', b'changed')
    if change == 'CPUbody':put(scene['cpu_name'], dict(status='passed_balanced_CPU_v29'))
    if change == 'READY':put('artifacts/main/audit.json', dict(status='passed_data_only'))
    if change == 'bank':put('artifacts/main/bank/manifest.json', {})
    if change == 'anchor':scene['old_sha'] = '0'*64
    if change == 'REF':put('artifacts/continuous-r2-current-training.json', dict(spec='unrelated',spec_sha256='0'*64))
    if change == 'source':put('artifacts/random-TRAIN-stream-v30/manifest.json', dict(status='failed'))
    if change == 'root':put(scene['base']+'/STOP_REQUEST', {})
    if change == 'duplicate':scene['rows'].append(scene['rows'][1].copy())
    if change == 'parent':put(scene['out']+'/step-100.pt', b'changed')
    if change == 'deadline':scene['rows'][1]['started'] = 9001
    if change == 'worker':scene['rows'][1]['ppid'] = 999
    assert collect(scene)['status'] == 'REQUIRES_REVIEW'


def test_catalogue_changes_at_boundary(scene, monkeypatch):
    count = 0
    def catalogue(root):
        nonlocal count
        count += 1
        return scene['rows'] if count == 1 else []
    monkeypatch.setattr(module, 'processes', catalogue)
    assert collect(scene)['status'] == 'REQUIRES_REVIEW'


@pytest.mark.parametrize('kind', ['REF','transaction','CPU','marker'])
def test_concurrent_publication_refuses(scene, monkeypatch, kind):
    original = module.ReadSet.finish
    def finish(reads):
        if kind == 'REF':scene['put']('artifacts/continuous-r2-current-training.json', {})
        if kind == 'transaction':(scene['root']/'artifacts/v33-cutover-v1').mkdir()
        if kind == 'CPU':scene['put'](scene['cpu_name'], {})
        if kind == 'marker':scene['put'](scene['out']+'/STOP_REQUEST', {})
        original(reads)
    monkeypatch.setattr(module.ReadSet, 'finish', finish)
    assert collect(scene)['status'] == 'REQUIRES_REVIEW'


@pytest.mark.parametrize('data', [b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e999}'])
def test_strict_JSON(data):
    with pytest.raises(ValueError):module.strict_json(data)


@pytest.mark.parametrize('kind', ['symlink','hardlink','FIFO','directory','traversal'])
def test_readset_refuses_unsafe_entries(tmp_path, kind):
    root = tmp_path.resolve();p = root/'file';p.write_bytes(b'{}')
    name = 'file'
    if kind == 'symlink':(root/'link').symlink_to(p);name='link'
    if kind == 'hardlink':os.link(p, root/'link')
    if kind == 'FIFO':os.mkfifo(root/'fifo');name='fifo'
    if kind == 'directory':(root/'directory').mkdir();name='directory'
    if kind == 'traversal':name='../file'
    with pytest.raises((ValueError,OSError)):module.ReadSet(root).read(name)


def test_readset_explicit_bounds(tmp_path):
    root=tmp_path.resolve();(root/'file').write_bytes(b'{"value":"123456789"}')
    with pytest.raises(ValueError):module.ReadSet(root).read('file', limit=5)
    assert module.ReadSet(root).read('file', limit=64)['body']['value'] == '123456789'
    for limit in [0, -1, 64*1024*1024+1, float('inf')]:
        with pytest.raises(ValueError):module.ReadSet(root).read('file', limit=limit)
