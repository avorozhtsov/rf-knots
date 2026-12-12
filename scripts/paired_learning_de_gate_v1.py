"""D->E read-only accounting. No model copy/control/search/evaluation."""
import argparse
import json
import math
from pathlib import Path
D=Path('artifacts/paired-learning-A-B-C-D-v1/candidate-D.json')
D_SHA='b0af69c1d8e24899ff17fdcd995ed5d3580c8721bc20b3a6582d5841a98c073c'
OUT=Path('artifacts/paired-learning-D-E-48h200k-v1')
ORIGIN=OUT/'origin.json'

def thresholds(seconds,episodes):
    if type(seconds) not in (int,float) or not math.isfinite(seconds) or seconds<0 or type(episodes) is not int or episodes<0:
        raise ValueError('E invalid or regressed counter')
    return seconds>=172800 and episodes>=200000

def source_boundary(actors,dstep):
    ordered=sorted((int(k),v['step']) for k,v in actors.items())
    later=[b for b,step in ordered if step>dstep]
    if not later:return None
    first=later[0]
    if any(step<=dstep for b,step in ordered if b>=first):raise ValueError('MAIN actor lineage regressed across E boundary')
    return first

def delta(active,baseline,episodes):
    seconds=active-baseline
    return dict(ready=thresholds(seconds,episodes),new_checkpointed_active_seconds=seconds,new_audited_MAIN_episodes=episodes,
        remaining_active_seconds=max(0.,172800-seconds),remaining_MAIN_episodes=max(0,200000-episodes))

def fixed_D():
    from build_mcts_training_supervision import sha
    from run_continuous_train_mcts_v1 import read
    d=read(D)
    if sha(D)!=D_SHA or d['step']!=3907511 or sha(Path(d['checkpoint']))!=d['checkpoint_sha256']:
        raise ValueError('immutable frozen D changed')
    if not d['gates']['ready']:raise ValueError('original D gates not satisfied')
    return d

def record_origin():
    from run_continuous_train_mcts_v1 import read
    from build_mcts_training_supervision import sha
    from v33_cutover_artifacts_v1 import MetadataDirectory
    if OUT.exists():raise ValueError('E namespace exists; never recapture origin')
    d=fixed_D();stream=Path('artifacts/continuous-train-mcts-v2');m=read(stream/'manifest.json')
    first=source_boundary(m['batches'],d['step'])
    if first is None:raise ValueError('no unequivocally post-D frozen MAIN actor yet')
    actor=m['batches'][str(first)];entry=next((e for e in m['audits'] if e['batch']==first),None)
    if entry is None:raise ValueError('post-D boundary batch not FULL audited yet')
    batch=read(stream/f'batch-{first:06d}'/'manifest.json');report=read(Path(entry['report']))
    if batch['actor']!=actor or report['actor']!=actor or sha(Path(entry['report']))!=entry['sha256'] or report['partial'] or report['conditions']!=32:
        raise ValueError('E MAIN boundary identity/full audit differs')
    body=dict(schema='rf-knots-D-E-accounting-origin-v1',baseline_D_receipt=str(D),baseline_D_receipt_sha256=D_SHA,
        baseline_D_step=d['step'],baseline_D_checkpoint_sha256=d['checkpoint_sha256'],
        durable_origin_since_D_switch=d['gates']['new_checkpointed_active_seconds'],
        first_new_MAIN_batch=first,boundary_MAIN_actor=actor,boundary_MAIN_audit=entry,
        source_boundary_rule='conservative first frozen MAIN actor step strictly greater than frozen D; all earlier batches excluded, even if some finished after D',
        original_D_origin_sha256=d['D_origin_sha256'],active_seconds_required=172800,MAIN_episodes_required=200000,
        no_training_change=True,no_search=True,evaluation_authorized=False,
        inputs={str(Path(__file__).relative_to(Path.cwd())):sha(Path(__file__))})
    OUT.mkdir(mode=0o700)
    with MetadataDirectory(OUT.resolve()) as directory:directory.publish_once('origin.json',body)
    return dict(status='E_ORIGIN_RECORDED_ONCE',origin_sha256=sha(ORIGIN),first_new_MAIN_batch=first)

def gate(expected):
    from build_mcts_training_supervision import sha
    from run_continuous_train_mcts_v1 import read
    import paired_learning_cd_gate_v1 as cd
    if not expected or sha(ORIGIN)!=expected:raise ValueError('external immutable E origin SHA required')
    o=read(ORIGIN);d=fixed_D()
    if (o['schema']!='rf-knots-D-E-accounting-origin-v1' or o['baseline_D_receipt_sha256']!=D_SHA
        or o['baseline_D_step']!=d['step'] or o['durable_origin_since_D_switch']!=d['gates']['new_checkpointed_active_seconds']
        or o['original_D_origin_sha256']!=d['D_origin_sha256'] or (o['active_seconds_required'],o['MAIN_episodes_required'])!=(172800,200000)):
        raise ValueError('E accounting origin differs')
    for path,digest in o['inputs'].items():
        if sha(Path(path))!=digest:raise ValueError('E code pin changed')
    # Reuse only existing read-only accounting/independent persisted-audit ledger.
    current=cd.gate()
    _,_,manifest,_,entries=cd.checked_sources()
    first=o['first_new_MAIN_batch']
    if manifest['batches'].get(str(first))!=o['boundary_MAIN_actor'] or next((e for e in entries if e['batch']==first),None)!=o['boundary_MAIN_audit']:
        raise ValueError('immutable E MAIN boundary changed')
    if source_boundary(manifest['batches'],d['step'])!=first:raise ValueError('E MAIN boundary regressed')
    episodes=sum(read(Path(e['report']))['episodes_replayed'] for e in entries if e['batch']>=first)
    result=delta(current['new_checkpointed_active_seconds'],o['durable_origin_since_D_switch'],episodes)
    return dict(status='E_ACCOUNTING_ONLY',origin_sha256=expected,baseline_D_step=d['step'],first_new_MAIN_batch=first,
        optimizer_steps_since_D=current['optimizer_steps_since_switch']+read(cd.ORIGIN)['parent']['step']-d['step'],
        evaluation_authorized=False,note='Both thresholds required; no freeze/search/model/control action',**result)

def main():
    p=argparse.ArgumentParser();p.add_argument('--record-origin',action='store_true');p.add_argument('--origin-sha256');a=p.parse_args()
    print(json.dumps(record_origin() if a.record_origin else gate(a.origin_sha256),sort_keys=True))
if __name__=='__main__':main()
