"""Prospective TRAIN-only 2x2 experiment from immutable F, never live training."""
import argparse,copy,dataclasses,hashlib,json,math,os,random,resource,signal,time
from pathlib import Path
if __name__=="__main__" and "--prepare" in __import__("sys").argv:
    resource.setrlimit(resource.RLIMIT_CPU,(600,600));signal.signal(signal.SIGALRM,signal.SIG_DFL);signal.setitimer(signal.ITIMER_REAL,1200)
import torch
import balanced_rollout_no_kl_v1 as learner
import train_additive_root_only_r2_v3 as prior
import train_continuous_additive_r2_v11 as generic
from train_continuous_hourly_r2_v15 import exact_tree
from compare_ef_v2 import read,sha,publish,BASE
OUT=Path('artifacts/F-KL-aux-effects-v1')
F=Path('artifacts/paired-learning-E-F-comparison-v1/candidate-F.json')
F_SHA='44a20c5e86c61b875e0da874ce8a4e2f5ed11f48b2ac6b2f39e7c3b44202eb35'
ARMS=[('KL_aux',.1,.1),('noKL_aux',0.,.1),('KL_noaux',.1,0.),('noKL_noaux',0.,0.)]
UPDATES=128
HORIZONS=(32,128)

def guard():
    if __import__('shutil').disk_usage(BASE).free<12*1024**3:raise ValueError('12GiB disk floor')
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if rss>8*1024**3:raise ValueError('8GiB sampled RSS ceiling')

def protected():
    p=read('artifacts/F-human-freeze-20261120-v1/PAUSED.json')
    assert read('artifacts/continuous-r2-current-training.json')==p['ref']
    assert sha(Path(p['ref']['out'])/'manifest.json')==p['native_manifest_sha256']
    assert sha('artifacts/continuous-train-mcts-v2/manifest.json')==p['MAIN_manifest_sha256']
    assert sha(F)==F_SHA

def settings():
    protected();f=read(F);assert sha(f['checkpoint'])==f['checkpoint_sha256']
    s={**read(f['source_ref']['spec']),'parent_step':f['step']}
    for k in ['bank','positive_bank','random_positive_bank']:
        expected=s['bank_sha256'] if k=='bank' else s[k+'_sha256']
        assert sha(Path(s[k])/'manifest.json')==expected
    learner.initialize(s)
    learner.rollout.ownership.get_registry(s)
    generic.SETTINGS=s;prior.BANK=Path(s['bank']);prior.START_STEP=s['sampler_origin_step']
    order=generic.initialize_order()
    return f,s,order

def draws(order,step):
    out=[]
    for n in range(UPDATES):
        row,i=learner.sampler.select(step+n);r,g,gi=generic.selected_group(order,step+n)
        out.append(dict(step=step+n,path_id=row['path_id'],source=learner.sampler.LAST['source'],weight=i.cc_weight,query_group=row['query_group'],F_root=r['root_index'],F_group=gi))
    return out

def cohort(s,planned):
    excluded={tuple(d['query_group']) for d in planned};contexts=[]
    for source in ('retained','random'):
        groups=set();rows=[row for _,vs in learner.sampler.SOURCES[source] for _,rs in vs for row in rs]
        rows.sort(key=lambda row:hashlib.sha256(('F-KL-aux-v1:'+source+row['path_id']).encode()).hexdigest())
        for row in rows:
            q=tuple(row['query_group'])
            if q in excluded or q in groups:continue
            i=learner.M.Instance(**{**row['instance'],'word':tuple(row['instance']['word']),'cc_weight':1000})
            ds=learner.rollout.permitted_decisions(row,i,s)
            if not ds:continue
            state,actions,action=ds[0]
            for weight in (10,1000):
                inst=dataclasses.replace(i,cc_weight=weight)
                root=learner.M.SearchState(inst.word,inst.strands,0,0)
                a=learner.SemanticAction(**row['root_action']).to_flat(inst.spec)
                pool=tuple(sorted(set(learner.base.proposal_candidates(inst,root,4))|{a}))
                for label,st,acts,act in [('root',root,pool,a),('intermediate',state,actions,action)]:
                    contexts.append(dict(source=source,path_id=row['path_id'],query_group=row['query_group'],weight=weight,kind=label,instance=dataclasses.asdict(inst),state=dataclasses.asdict(st),actions=list(acts),action=act))
            groups.add(q)
            if len(groups)==8:break
        assert len(groups)==8,'insufficient disjoint TRAIN groups'
        excluded.update(groups)
    return json.loads(json.dumps(contexts))

def prepare():
    assert not OUT.exists(),'immutable new namespace required'
    assert __import__('shutil').disk_usage(BASE).free>=16*1024**3,'16GiB launch floor'
    f,s,order=settings();planned=draws(order,f['step']);contexts=cohort(s,planned)
    parent=read('artifacts/paired-learning-E-F-comparison-v1/PROTOCOL-v2.json')
    pins=dict(parent['inputs'])
    for p in ['scripts/balanced_rollout_no_kl_v1.py','scripts/kl_aux_effects_v1.py','scripts/kl_aux_effects_supervisor_v1.py','tests/test_no_kl_effects_v1.py','research/569-no-KL-factorial-effects-protocol.md',str(F),f['source_ref']['spec']]:pins[p]=sha(p)
    for path,digest in pins.items():assert sha(path)==digest,path
    plan=dict(schema='F-KL-aux-effects-v1',parent=f,parent_receipt_sha256=F_SHA,arms=ARMS,updates_per_arm=UPDATES,horizons=HORIZONS,draws=planned,contexts=contexts,inputs=pins,CPU_seconds=7200,wall_seconds=14400,created=time.time(),limitation='TRAIN-only MCTS-draw-group-disjoint probes, one start/stream; single witnessed-action NLL is not solved count, unseen validation or causal universal proof; no adoption/weekly run/G resume',training_controls='same full F/71AdamW/RNG/EMA/absolute clocks, fixed source bank snapshots, full-norm50:50; noKL omits teacher forward, noaux skips auxiliary graph; normalization and AdamW-mediated changes are part of intervention')
    OUT.mkdir(mode=0o700);publish(OUT/'PLAN-v2.json',plan);return dict(status='PREPARED',plan_sha256=sha(OUT/'PLAN-v2.json'))

def score(net,contexts):
    old=net.training;net.eval();values=[]
    with torch.no_grad():
        for c in contexts:
            inst=learner.M.Instance(**{**c['instance'],'word':tuple(c['instance']['word'])});st=learner.M.SearchState(**{**c['state'],'word':tuple(c['state']['word'])})
            logs=learner.base.policy_log_probabilities(net,[(inst,st,tuple(c['actions']))])[0,:len(c['actions'])];index=c['actions'].index(c['action'])
            values.append(dict(nll=float(-logs[index]),probability=float(logs[index].exp()),rank=1+int((logs>logs[index]).sum())))
    net.train(old);return values

def effects(plan,results):
    out={}
    for horizon in HORIZONS:
        for source in ('retained','random'):
            for weight in (10,1000):
                for kind in ('root','intermediate'):
                    ids=[n for n,c in enumerate(plan['contexts']) if (c['source'],c['weight'],c['kind'])==(source,weight,kind)]
                    means={arm:sum(results[arm]['horizons'][str(horizon)][n]['nll']-results[arm]['before'][n]['nll'] for n in ids)/len(ids) for arm,_,_ in ARMS}
                    out[f'{horizon}/{source}/L{weight}/{kind}']=dict(n=len(ids),parent_relative_mean_NLL=means,remove_KL_with_aux=means['noKL_aux']-means['KL_aux'],remove_KL_without_aux=means['noKL_noaux']-means['KL_noaux'],remove_aux_with_KL=means['KL_noaux']-means['KL_aux'],remove_aux_without_KL=means['noKL_noaux']-means['noKL_aux'],interaction=means['noKL_noaux']-means['KL_noaux']-means['noKL_aux']+means['KL_aux'])
    return out

def run(expected):
    assert sha(OUT/'PLAN-v2.json')==expected
    plan=read(OUT/'PLAN-v2.json');assert plan['arms']==[list(a) for a in ARMS] and plan['updates_per_arm']==UPDATES and plan['horizons']==list(HORIZONS)
    assert not (OUT/'STARTED.json').exists(),'consumed; no retry'
    for p,h in plan['inputs'].items():assert sha(p)==h,p
    publish(OUT/'STARTED.json',dict(pid=os.getpid(),time=time.time(),plan_sha256=expected,no_retry=True))
    try:
        guard();f,s,order=settings();assert draws(order,f['step'])==plan['draws'];assert cohort(s,plan['draws'])==plan['contexts']
        saved=torch.load(f['checkpoint'],map_location='cpu',weights_only=False)
        from connected_learning_supervisor_v30 import finite
        finite(saved);torch.set_num_threads(1);torch.set_num_interop_threads(1);prior.setup_training();base=learner.base;results={}
        for arm,kl,aux in ARMS:
            guard();net,obj=base.load_actor();net.encoder.graph_rounds=2;head=base.AuxiliaryCostHead()
            for k,model in [('model',net),('objective',obj),('auxiliary_head',head)]:model.load_state_dict(saved[k]);assert exact_tree(saved[k],model.state_dict())
            params=[*net.parameters(),*obj.parameters(),*head.parameters()];opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=.01);opt.load_state_dict(copy.deepcopy(saved['optimizer']));assert len(opt.state)==71 and exact_tree(saved['optimizer'],opt.state_dict())
            learner.configure(kl_weight=kl,aux_weight=aux);learner.initialize(s,copy.deepcopy(saved));assert learner.EMA_F==saved['metrics']['balance_ema_f']
            torch.set_rng_state(saved['torch_rng']);random.setstate(saved['rng'])
            before=score(net,plan['contexts'])
            if results:assert before==results['KL_aux']['before'],'baseline state differs'
            result=dict(before=before,horizons={},updates=[])
            for n,d in enumerate(plan['draws']):
                guard();r,g,gi=generic.selected_group(order,d['step']);metrics=learner.train_step(net,obj,head,opt,g,d['step']);learner.numerical_gate(metrics)
                assert (metrics['positive_admitted_path_id'],metrics['positive_sampling_source'],r['root_index'],gi)==(d['path_id'],d['source'],d['F_root'],d['F_group'])
                assert metrics['KL_weight']==kl and metrics['auxiliary_cost_weight']==aux
                if not kl:assert metrics['rollout_retention_KL']==0 and not metrics['teacher_forward_enabled']
                result['updates'].append({k:v for k,v in metrics.items() if k!='connected_consumption'})
                if n+1 in HORIZONS:result['horizons'][str(n+1)]=score(net,plan['contexts'])
                if (n+1)%16==0:
                    publish(OUT/f'{arm}-progress-{n+1:03d}.json',dict(arm=arm,updates=n+1,CPU_seconds=time.process_time(),time=time.time()))
                    print(json.dumps(dict(arm=arm,updates=n+1)),flush=True)
            finite([net.state_dict(),obj.state_dict(),head.state_dict(),opt.state_dict()]);results[arm]=result;publish(OUT/f'{arm}-COMPLETED.json',result)
            del net,obj,head,opt,params
        protected()
        for p,h in plan['inputs'].items():assert sha(p)==h,p
        report=dict(status='COMPLETED_TRAIN_ONLY_FACTORIAL_NOT_SEARCH_OR_ADOPTION',plan_sha256=expected,results=results,effects=effects(plan,results),CPU_seconds=time.process_time(),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limitation=plan['limitation'])
        publish(OUT/'report.json',report);publish(OUT/'COMPLETED.json',dict(report_sha256=sha(OUT/'report.json'),plan_sha256=expected,CPU_seconds=time.process_time(),time=time.time()));print(json.dumps(dict(status=report['status'],CPU_seconds=report['CPU_seconds'])),flush=True)
    except BaseException as e:
        publish(OUT/'FAILED.json',dict(error=repr(e),time=time.time(),no_retry=True));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--plan-sha256');a=p.parse_args();os.chdir(BASE)
    if a.prepare:print(json.dumps(prepare()),flush=True)
    else:assert a.run and a.plan_sha256;run(a.plan_sha256)
