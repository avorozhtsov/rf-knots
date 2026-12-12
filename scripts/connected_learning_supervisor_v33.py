"""Immutable V33 integration of the pinned V30 source/handoff state machine.

Old code stays byte-identical. Only trainer, CPU gate, immutable spec creation
and native commissioning are replaced. No action occurs on module import.
"""
import sys
import time
from pathlib import Path
import torch
import connected_learning_supervisor_v30 as loop
from v33_cutover_artifacts_v1 import MetadataDirectory
from v33_release_contract_v1 import validate

ROOT = Path('artifacts/connected-learning-live-v33')
PROTOCOL = Path('artifacts/connected-learning-live-v33-protocol.json')
TRAINER = 'scripts/train_connected_learning_live_v33a.py'
ORIGINAL_CONFIGURE = loop.configure
CUTOVER_FIELDS = None


def publish(path, body):
    with MetadataDirectory(path.parent.resolve()) as directory:
        return directory.publish_once(path.name, body)


def configure(main_ready, random_ready):
    if CUTOVER_FIELDS is None:
        raise ValueError('immutable cutover fields not installed')
    s = ORIGINAL_CONFIGURE(main_ready, random_ready)
    s.update(CUTOVER_FIELDS)
    s['version'] = 'connected-v33'
    return s


def cpu_check(main_ready, random_ready, out):
    # Isolated six ordinary CURRENT-PHASE CPU updates, actual F schedule and
    # preserved AdamW/EMA. Never reuse the fixed-F warmup v30 smoke as V33 proof.
    s = configure(main_ready, random_ready)
    settings = ROOT / (out.name+'-settings.json')
    publish(settings, s)
    process = loop.spawn(['scripts/smoke_connected_v33_round_v1.py',
        '--settings', settings, '--out', out], ROOT/(out.name+'.log'))
    code = process.wait(timeout=1800)
    if code != 0:
        raise ValueError(('V33 CPU bank handoff failed; no retry', code))
    return out/'report.json'


def prepare(round_number, main_ready, random_ready, cpu_report):
    import positive_sampler_v28 as sampler
    import balanced_rollout_preferences_v33 as balanced
    loop.disk_guard()
    s = configure(main_ready, random_ready)
    cpu = loop.read(cpu_report)
    if cpu['status'] != 'passed_v33_round_CPU_technical' or cpu['source_sha256'] != s['parent_sha256']:
        raise ValueError('CPU proof does not match actual latest parent')
    s.update(cpu_report=str(cpu_report), cpu_report_sha256=loop.sha(cpu_report))
    balanced.initialize(s)
    sampler.select(s['parent_step']+1)
    spec = Path(f'artifacts/continuous-r2-start-spec-connected-v33-{round_number:03d}.json')
    out = Path(f'artifacts/continuous-r2-connected-v33-{round_number:03d}')
    if spec.exists() or out.exists():
        raise ValueError('immutable V33 round already exists')
    s.update(out=str(out), commissioning_updates=2,
             commissioning_path_id=sampler.LAST['path_id'])
    validate(s)
    publish(spec, s)
    return spec


def commission(spec):
    from balanced_rollout_preferences_v33 import numerical_gate
    s = loop.read(spec);validate(s)
    out = Path(s['out'])
    parent = torch.load(s['parent'], map_location='cpu', weights_only=False)
    process = loop.spawn([TRAINER, '--spec', spec, '--stop-after', '2'],
                         ROOT/f'{out.name}-commission.log')
    code = process.wait(timeout=1800)
    if code != 0:
        raise ValueError(('native V33 commissioning failed', code))
    m = loop.read(out/'manifest.json');e = m['checkpoints'][-1]
    if (m['status'] != 'checkpointed' or m['stop_reason'] != 'smoke_complete'
            or e['step'] != s['parent_step']+2 or loop.sha(out/e['file']) != e['sha256']):
        raise ValueError('native V33 commissioning checkpoint differs')
    saved = torch.load(out/e['file'], map_location='cpu', weights_only=False)
    loop.finite(saved)
    if len(saved['optimizer']['state']) != 71 or any(k not in saved for k in ['rng', 'torch_rng', 'mps_rng']):
        raise ValueError('native full-state proof absent')
    for key, value in parent['optimizer']['state'].items():
        delta = float(saved['optimizer']['state'][key]['step'])-float(value['step'])
        if not 0 <= delta <= 2:
            raise ValueError('native optimizer history reset/lost')
    metrics = saved['metrics'];numerical_gate(metrics)
    c = metrics['connected_consumption']
    if (c['retained'] != c['new_retained'] or c['random'] != c['new_random']
            or c['retained'] != 1 or c['random'] != 1
            or metrics['positive_admitted_path_id'] != s['commissioning_path_id']):
        raise ValueError('native two ordinary fresh-source updates not proved')
    for key in ['rollout_teacher_sha256', 'rollout_ownership_registry_sha256']:
        if metrics[key] != s[key]:
            raise ValueError('native teacher/ownership drift')
    origin = loop.read(Path(s['D_origin']))
    if m['contract']['inputs'].get(s['D_origin']) != s['D_origin_sha256']:
        raise ValueError('D origin not bound before native updates')
    audit = dict(status='passed_native_V33_commissioning', checkpoint=e, updates=2,
        parent_sha256=s['parent_sha256'], spec_sha256=loop.sha(spec),
        startup_bitwise_restore='enforced before updates by pinned native core',
        AdamW_states=71, accepted_native_updates_preserved=True, metrics=metrics,
        D_origin_sha256=s['D_origin_sha256'], cutover_parent=origin['parent'])
    publish(out/'commissioning-audit.json', audit)
    # Only after every native proof: publish authoritative current teacher REF.
    loop.atomic(loop.REF, dict(out=str(out), spec=str(spec), spec_sha256=loop.sha(spec),
        registered_step=e['step'], bank_manifest_sha256=s['bank_sha256']))
    return loop.spawn([TRAINER, '--spec', spec, '--resume'], out/'runtime.log'), e['step']


def install(fields):
    global CUTOVER_FIELDS
    CUTOVER_FIELDS = dict(fields)
    loop.ROOT = ROOT;loop.TRAINER = TRAINER
    loop.configure = configure;loop.cpu_check = cpu_check
    loop.prepare = prepare;loop.commission = commission


def main():
    prepared = loop.read(ROOT/'prepared.json')
    initial = loop.read(Path(prepared['spec']))
    validate(initial)
    fields = {k: initial[k] for k in ['rollout_teacher', 'rollout_teacher_sha256',
        'rollout_ownership_registry', 'rollout_ownership_registry_sha256',
        'D_origin', 'D_origin_sha256', 'rollout_release', 'rollout_release_sha256']}
    install(fields)
    if '--start' in sys.argv:
        # Only the exact independently verified cutover marker can be preserved
        # and cleared, AFTER native spec/release validation. Never arbitrary STOP.
        stream = Path('artifacts/continuous-train-mcts-v2')
        marker = stream/'STOP_REQUEST'
        if loop.read(marker).get('reason') != 'authorized v33 cutover preserve frozen MAIN cursor':
            raise ValueError('actual source cutover marker differs')
        origin = loop.read(Path(initial['D_origin']))
        if loop.sha(stream/'manifest.json') != origin['source_manifest_sha256']:
            raise ValueError('stopped MAIN boundary changed before restart')
        marker.rename(stream/f'STOP_REQUEST.v33-preserved-{time.time_ns()}')
    loop.main()


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        if ROOT.exists():
            loop.atomic(ROOT/'failure.json', dict(error=repr(exc), time=time.time(), no_automatic_retry=True))
        raise
