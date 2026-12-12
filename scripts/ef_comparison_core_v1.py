"""Pure fixed two-arm schedule and descriptive root-cluster analysis."""
import math
from itertools import combinations

ARMS=('E','F')
WEIGHTS=(10,1000)
SEEDS=(20291023,20291024)
CELL_COUNT=256

def require(ok,message):
    if not ok:raise ValueError(message)

def schedule():
    for root in range(32):
        for wi,weight in enumerate(WEIGHTS):
            for si,seed in enumerate(SEEDS):
                offset=(root+2*wi+si)%2
                for pos in range(2):
                    yield root,weight,seed,ARMS[(pos+offset)%2]

def name(key):
    root,weight,seed,arm=key
    require(type(root) is int and 0<=root<32 and weight in WEIGHTS and seed in SEEDS and arm in ARMS,'unexpected cell key')
    return f'{root:03d}-{weight}-{seed}-{arm}.json'

def validate_result(result,instance=None,replay=False):
    require(type(result['solved']) is bool,'solved must be boolean')
    for k in ('cpu_seconds','wall_seconds'):
        require(type(result[k]) in (int,float) and math.isfinite(result[k]) and result[k]>=0,'invalid cell resource')
    require(result['cpu_seconds']<=32,'cell CPU overshoot exceeds fixed2second engineering allowance')
    require(type(result['actual_simulations']) is int and 0<=result['actual_simulations']<=4096,'simulation budget differs')
    require(result['stop_reason'] in ('CPU_budget','simulation_ceiling','tree_finished'),'unexpected search stop')
    require(type(result['cpu_censored']) is bool and result['cpu_censored']==(result['stop_reason']=='CPU_budget'),'CPU censoring differs')
    require(type(result['episodes']) is list,'episodes missing')
    if result['solved']:
        require(type(result['CC']) is int and type(result['moves']) is int and min(result['CC'],result['moves'])>=0 and result['witness'] is not None,'invalid solved cost')
        if instance is not None:
            require(result['moves']<=instance.cap_moves and result['CC']<=instance.cap_crossing_changes,'witness exceeds caps')
    else:
        require(all(result[k] is None for k in ('witness','CC','moves')),'unsolved must remain censored')
    if replay:
        from audit_cost_mcts_continuations import audit_episode
        from rf_knots.evidence import UnknotWitness
        require(instance is not None,'replay needs exact instance')
        for episode in result['episodes']:audit_episode(instance,episode,dict(horizon=instance.cap_moves,insertion_candidates=4))
        if result['solved']:
            w=UnknotWitness.from_dict(result['witness']);w.verify()
            require((w.start.word,w.start.strands)==(instance.word,instance.strands),'incumbent root differs')
            require((w.max_len,w.max_strands,w.cyclic_band_generators)==(instance.spec.max_len,instance.spec.max_strands,instance.spec.cyclic_band_generators),'incumbent ActionSpec differs')
            require(w.crossing_changes==result['CC'] and w.moves==result['moves'],'incumbent cost differs')
            require(all(len(s.word)<=instance.spec.max_len and s.strands<=instance.spec.max_strands for s in [w.start,*[x.after for x in w.steps]]),'incumbent intermediate caps differ')
    return result

def cell_key(cell):
    return cell['root'],cell['weight'],cell['seed'],cell['arm']

def validate_cell(cell,key,actors,panel_sha,protocol_sha):
    require(cell_key(cell)==key,'cell identity differs')
    require(cell['panel_sha256']==panel_sha and cell['protocol_sha256']==protocol_sha,'cell protocol/panel differs')
    require(cell['actor_sha256']==actors[key[3]]['checkpoint_sha256'],'cell actor differs')
    return validate_result(cell['result'])

def summarize(cells):
    import numpy as np
    from analyze_learning_comparison_v3 import bootstrap
    expected=set(schedule());table={}
    for cell in cells:
        key=cell_key(cell);require(key in expected and key not in table,'duplicate/unexpected cell')
        table[key]=validate_result(cell['result'])
    require(set(table)==expected and len(table)==CELL_COUNT,'incomplete two-arm coverage')
    by_arm={};pairs={}
    for arm in ARMS:
        by_arm[arm]={}
        for weight in WEIGHTS:
            rs=[table[root,weight,seed,arm] for root in range(32) for seed in SEEDS]
            by_arm[arm][str(weight)]=dict(solved=sum(r['solved'] for r in rs),conditions=64,
                success_rate=sum(r['solved'] for r in rs)/64,
                cpu_seconds=sum(r['cpu_seconds'] for r in rs),wall_seconds=sum(r['wall_seconds'] for r in rs),
                actual_simulations=sum(r['actual_simulations'] for r in rs),
                neural_evaluations=sum(r.get('neural_evaluations',0) for r in rs),
                CPU_censored=sum(r['cpu_censored'] for r in rs),
                simulation_ceiling=sum(r['stop_reason']=='simulation_ceiling' for r in rs),
                tree_finished=sum(r['stop_reason']=='tree_finished' for r in rs))
    for old,new in combinations(ARMS,2):
        metrics={}
        for weight in WEIGHTS:
            deltas=[];joint=[];wins=ties=losses=0
            for root in range(32):
                differences=[]
                for seed in SEEDS:
                    a,b=table[root,weight,seed,old],table[root,weight,seed,new]
                    differences.append(int(b['solved'])-int(a['solved']))
                    rank=lambda r:(not r['solved'],r['CC'] if r['solved'] else 0,r['moves'] if r['solved'] else 0)
                    wins+=rank(b)<rank(a);ties+=rank(b)==rank(a);losses+=rank(b)>rank(a)
                    if a['solved'] and b['solved']:
                        joint.append(dict(CC=b['CC']-a['CC'],moves=b['moves']-a['moves'],
                            L10=10*(b['CC']-a['CC'])+b['moves']-a['moves'],
                            L1000=1000*(b['CC']-a['CC'])+b['moves']-a['moves']))
                deltas.append(sum(differences)/2)
            metrics[str(weight)]=dict(success_difference=bootstrap(deltas),
                paired_lexicographic=dict(wins=int(wins),ties=int(ties),losses=int(losses)),
                by_length_band=[float(np.mean(deltas[i*8:(i+1)*8])) for i in range(4)],
                joint_success_pairs=len(joint),conditional_mean_differences={k:float(np.mean([r[k] for r in joint])) if joint else None for k in ('CC','moves','L10','L1000')})
        pairs[f'{new}-{old}']=metrics
    return dict(by_arm=by_arm,pairs=pairs,primary=pairs['F-E']['1000']['success_difference'],
        primary_endpoint='F minus E success fraction at L1000',
        inference='Descriptive root-cluster95% intervals,10000replicates/seed20291023448; secondary pairs/weights not multiplicity-adjusted.',
        limitation='Same already inspected protected synthetic panel; sequential descriptive tracking, not independent confirmation, universal superiority, promotion or checkpoint selection.')

def markdown(report):
    out=['# E/F matched CPU comparison','',report['limitation'],'',
         '| Model | Step | L10 solved /64 | L1000 solved /64 |','|---|---:|---:|---:|']
    for arm in ARMS:
        out.append(f"| {arm} | {report['actors'][arm]['step']} | {report['by_arm'][arm]['10']['solved']} | {report['by_arm'][arm]['1000']['solved']} |")
    out+=['','Primary: F minus E at L1000. Positive means higher success fraction.','',
          '| Pair | Weight | Difference (pp) | Descriptive95% CI (pp) |','|---|---:|---:|---:|']
    for pair,weights in report['pairs'].items():
        for weight,m in weights.items():
            v=m['success_difference'];lo,hi=v['CI95']
            out.append(f"| {pair} | {weight} | {v['delta']*100:.3f} | [{lo*100:.3f}, {hi*100:.3f}] |")
    out+=['',report['inference'],'','Unsolved costs remain censored; joint-success cost differences are conditional.','Training paused at F by direct human instruction; no automatic G resume or adoption/rollback is authorized by this report.','']
    return '\n'.join(out)
