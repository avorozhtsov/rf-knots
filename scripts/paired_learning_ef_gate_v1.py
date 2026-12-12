"""Read-only F accounting anchored to the immutable actual frozen E receipt."""
import argparse,json,math
from pathlib import Path
E=Path('artifacts/paired-learning-D-E-comparison-v1/candidate-E.json')

def select_boundary(actors,step,cursor):
    if type(step) is not int or type(cursor) is not int or cursor<0:raise ValueError('invalid frozen boundary')
    floor=(cursor+31)//32
    ordered=sorted((int(k),v['step']) for k,v in actors.items() if int(k)>=floor)
    later=[b for b,s in ordered if s>step]
    if not later:return None
    first=later[0]
    if any(s<=step for b,s in ordered if b>=first):raise ValueError('post-E actor regression')
    return first

def delta(active,baseline,episodes):
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in (active,baseline)) or active<baseline or type(episodes) is not int or episodes<0:raise ValueError('invalid or regressed counters')
    seconds=active-baseline
    return dict(ready=seconds>=172800 and episodes>=200000,new_checkpointed_active_seconds=seconds,new_audited_MAIN_episodes=episodes,remaining_active_seconds=max(0.,172800-seconds),remaining_MAIN_episodes=max(0,200000-episodes))

def gate(expected):
    from compare_de_v1 import read,sha
    import paired_learning_cd_gate_v1 as cd
    if sha(E)!=expected:raise ValueError('external frozen E receipt SHA required')
    e=read(E)
    if not e['gates']['ready'] or sha(e['checkpoint'])!=e['checkpoint_sha256']:raise ValueError('frozen E differs')
    out=E.parent
    if sha(out/'source-native-manifest.json')!=e['source_manifest_snapshot_sha256'] or sha(out/'source-MAIN-manifest.json')!=e['MAIN_manifest_snapshot_sha256']:raise ValueError('frozen snapshots differ')
    current=cd.gate();_,_,m,_,entries=cd.checked_sources()
    first=select_boundary(m['batches'],e['step'],e['MAIN_next_task_at_freeze'])
    episodes=sum(read(x['report'])['episodes_replayed'] for x in entries if first is not None and x['batch']>=first)
    return dict(status='F_ACCOUNTING_ONLY',baseline_E_step=e['step'],baseline_E_receipt_sha256=expected,first_new_MAIN_batch=first,next_comparison='F-E',**delta(current['new_checkpointed_active_seconds'],e['F_durable_origin_since_original_switch'],episodes))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--E-receipt-sha256',required=True);a=p.parse_args();print(json.dumps(gate(a.E_receipt_sha256)),flush=True)
