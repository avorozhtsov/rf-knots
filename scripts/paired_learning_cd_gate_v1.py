"""C->D accounting ONLY. No initialization, model copy, stop, search or scores.

No-flags is read-only, including before the actual v33 cutover. The coordinator
must call capture_origin ONLY after the old owned processes have stopped cleanly
and persist its returned snapshot once. This module never writes that snapshot.
"""
import argparse
import math
from pathlib import Path
from cutover_safety_v33 import first_post_switch_MAIN_batch

OUT=Path('artifacts/paired-learning-C-D-48h200k-v1')
ORIGIN=OUT/'origin.json'
C=Path('artifacts/paired-learning-B-C-48h200k-v1')
AB=Path('artifacts/paired-learning-48h100k-v3')
REF=Path('artifacts/continuous-r2-current-training.json')
C_SHA='b821851d7111b6af26083131f7c093413eb4da1ba28716da872dd1517b7be7ac'
C_ANALYSIS_SHA='941a9f95ff6a6d518a8184df1bd3c78de714df8276d120a48ec07b7dec8c4132'


def thresholds(active,episodes):
    if not math.isfinite(active) or active<0 or type(episodes) is not int or episodes<0:
        raise ValueError('D counter regression or invalid durable counter')
    return active>=172800 and episodes>=200000


def source_boundary(start,ordered_audits,next_task,frozen_batches):
    batches=[e['batch'] for e in ordered_audits]
    if type(start) is not int or start<0 or batches!=list(range(start,start+len(batches))):
        raise ValueError('MAIN audit prefix gap or duplicate')
    boundary=first_post_switch_MAIN_batch(next_task,frozen_batches)
    completed_end=start+len(batches)
    if not completed_end<=boundary<=completed_end+1:
        raise ValueError('MAIN frozen cursor does not match committed source prefix')
    return dict(committed_MAIN_prefix=list(ordered_audits),first_new_MAIN_batch=boundary,
                first_new_MAIN_task=boundary*32,
                excluded_prestarted_MAIN_batches=list(range(completed_end,boundary)))


def retained_prefix(origin,current,start):
    expected=origin['committed_MAIN_prefix']
    if current[:len(expected)]!=expected:
        raise ValueError('immutable cutover MAIN prefix changed or regressed')
    batches=[e['batch'] for e in current]
    if batches!=list(range(start,start+len(batches))):
        raise ValueError('MAIN audit gap or duplicate')
    return [e for e in current if e['batch']>=origin['first_new_MAIN_batch']]


def checked_sources():
    # Reuse the CLOSED study's read-only independent replay ledger, never its
    # evaluator/initialize/freeze commands. It verifies actors/source/report/
    # FULL32-shard SHAs, actual episodes and uniqueness, including archived paths.
    from run_continuous_train_mcts_v1 import read
    from paired_learning_comparison_bc_v1 import episode_ledger
    a=read(AB/'baseline.json')
    if a['step']!=1628687 or a['first_counted_task']!=39168:
        raise ValueError('original A/source counting boundary changed')
    stream=Path(a['main_search']);manifest=read(stream/'manifest.json')
    start=(a['first_new_task']+31)//32
    entries=sorted((e for e in manifest['audits'] if e['batch']>=start),key=lambda e:e['batch'])
    # The worker may append another FULL batch during verification. Count ONLY
    # this initial immutable prefix, which the legacy ledger returns explicitly
    # and verifies. Never count a later manifest entry not covered by that read.
    ledger=episode_ledger(a,len(entries)*32)
    if ledger['prefix']!=entries:raise ValueError('MAIN source prefix changed during verification')
    return a,ledger,manifest,start,entries


def bind_native_origin(settings,manifest,origin,origin_sha,release):
    """A mutable free-standing origin file can never change the native clock."""
    if (settings.get('version')!='connected-v33' or settings.get('D_origin')!=str(ORIGIN)
            or settings.get('D_origin_sha256')!=origin_sha
            or manifest['contract']['inputs'].get(str(ORIGIN))!=origin_sha
            or release.get('status')!='passed_v33_cutover_preflight'
            or release.get('D_origin')!=str(ORIGIN)
            or release.get('D_origin_sha256')!=origin_sha
            or origin['original_balance_origin']!=1645639):
        raise ValueError('D origin is not pinned to released native v33')
    for key,expected in [('rollout_teacher',origin['parent']['checkpoint']),
                         ('rollout_teacher_sha256',origin['parent']['checkpoint_sha256'])]:
        if settings.get(key)!=expected or release.get(key)!=expected:
            raise ValueError('D teacher must be the latest actual cutover parent, not B/C')


def check_C():
    from build_mcts_training_supervision import sha
    from run_continuous_train_mcts_v1 import read
    candidate=read(C/'candidate-C.json')
    if (candidate['step']!=2753566 or candidate['checkpoint_sha256']!=C_SHA
            or sha(Path(candidate['checkpoint']))!=C_SHA
            or sha(C/'evaluation/analysis.json')!=C_ANALYSIS_SHA):
        raise ValueError('immutable C or its closed analysis changed')
    return candidate


def capture_origin():
    """Validate and RETURN final cutover metadata; never write/reset an origin.

    Not a callable cutover command and not permission to stop any worker. A
    future coordinator must preserve this exact returned metadata once, then
    pin it in the native spec/release before the first v33 optimizer update.
    """
    from build_mcts_training_supervision import sha
    from run_continuous_train_mcts_v1 import read
    from connected_learning_supervisor_v30 import has_process,validate_parent
    from paired_learning_comparison_v3 import training_delta
    if ORIGIN.exists():raise ValueError('D origin already exists; never initialize again')
    for fragment in ['scripts/train_connected_learning_live_',
                     'scripts/resume_after_transport_review_v31a.py',
                     'scripts/connected_learning_supervisor_',
                     'scripts/collect_connected_learning_v30.py',
                     'scripts/intake_fresh_main_v29a.py',
                     'scripts/run_continuous_train_mcts_v2.py']:
        if has_process(fragment):raise ValueError('owned process still running: '+fragment)
    state=read(Path('artifacts/connected-learning-live-v30/state.json'))
    if (state['status']!='STOPPED_LEARNER' or state.get('exit_code')!=0
            or state.get('supply_stopped') or state.get('main_intake_stopped')
            or Path('artifacts/connected-learning-live-v30/failure.json').exists()):
        raise ValueError('cutover is not a clean reviewed stop')
    s,parent,m,e,saved=validate_parent()
    if s['version']!='connected-v30' or m['stop_reason']!='user_stop_request':
        raise ValueError('origin must follow the explicitly authorized v30 cutover')
    candidate=check_C()
    a,ledger,source,start,entries=checked_sources()
    marker=Path(a['main_search'])/'STOP_REQUEST'
    if (source['status']!='requested_or_storage_stop' or not marker.exists()
            or read(marker).get('reason')!='authorized v33 cutover preserve frozen MAIN cursor'):
        raise ValueError('source lacks the exact authorized cutover stop evidence')
    boundary=source_boundary(start,entries,source['next_task'],[int(b) for b in source['batches']])
    active=training_delta(a,parent)
    result=dict(schema='rf-knots-C-D-cutover-origin-v1',status='captured_cutover_NOT_NATIVE_RELEASE',
        baseline_C=dict(checkpoint=candidate['checkpoint'],checkpoint_sha256=C_SHA,step=2753566),
        parent=dict(checkpoint=str(parent/e['file']),checkpoint_sha256=e['sha256'],
                    step=e['step'],contract_sha256=m['contract_sha256']),
        active_origin_since_A=active,MAIN_episodes_committed_at_origin=ledger['before_episodes'],
        source_manifest_sha256=sha(Path(a['main_search'])/'manifest.json'),
        original_balance_origin=saved['metrics']['balance_origin_step'],
        balance_ema_f=saved['metrics']['balance_ema_f'],**boundary)
    return result


def gate():
    from build_mcts_training_supervision import sha
    from run_continuous_train_mcts_v1 import read
    from paired_learning_comparison_v3 import training_delta
    from paired_learning_comparison_bc_v1 import pins_ok
    if not ORIGIN.exists():
        return dict(status='awaiting_verified_cutover_origin',ready=False,
                    D_origin_initialized=False,remaining_active_seconds=None,
                    remaining_MAIN_episodes=None,evaluation_authorized=False)
    origin=read(ORIGIN)
    if origin['schema']!='rf-knots-C-D-cutover-origin-v1':raise ValueError('invalid D origin schema')
    check_C()
    pins_ok(read(AB/'study.json')['inputs']);pins_ok(read(C/'study.json')['inputs'])
    for name in ['runtime-pins.json','runtime-v31a-pins.json']:
        pins_ok(read(Path('artifacts/compact-storage-v31')/name)['files'])
    ref=read(REF);mp=Path(ref['out'])/'manifest.json';before=sha(mp);m=read(mp)
    if sha(Path(ref['spec']))!=ref['spec_sha256']:raise ValueError('current spec SHA differs')
    settings=read(Path(ref['spec']));releasepath=Path(settings['rollout_release'])
    if sha(releasepath)!=settings['rollout_release_sha256']:raise ValueError('native release SHA changed')
    release=read(releasepath)
    bind_native_origin(settings,m,origin,sha(ORIGIN),release)
    pins_ok(release['inputs'])
    a,_,_,start,entries=checked_sources()
    active=training_delta(a,Path(ref['out']))-origin['active_origin_since_A']
    counted=retained_prefix(origin,entries,start)
    episodes=sum(read(Path(e['report']))['episodes_replayed'] for e in counted)
    if read(REF)!=ref or sha(mp)!=before:raise ValueError('concurrent handoff; retry read-only later')
    e=m['checkpoints'][-1]
    if e['step']<origin['parent']['step']:raise ValueError('optimizer history regressed')
    return dict(status='D_accounting_only',ready=thresholds(active,episodes),
        new_checkpointed_active_seconds=active,new_audited_MAIN_episodes=episodes,
        remaining_active_seconds=max(0.,172800-active),remaining_MAIN_episodes=max(0,200000-episodes),
        optimizer_steps_since_switch=e['step']-origin['parent']['step'],
        first_new_MAIN_batch=origin['first_new_MAIN_batch'],D_origin_initialized=True,
        evaluation_authorized=False,
        note='Read-only accounting, not a D freeze/search command or native release.')


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    import json
    print(json.dumps(gate(),sort_keys=True))
