"""Independent read-only completed-schedule checker, NOT source installation.

Uses the explicit common v31a reader for virtual rows. Verifies persisted audit
evidence and content/lineage; does NOT rerun geometric replay/search/model calls.
No writes, signals, observer, retry, native or recovery authority.
"""
import hashlib
import json
import math
from pathlib import Path

from source_exclusion_inventory_v1 import InventoryReads
from recovery_source_binding_v1 import repository_pins, merge_pins, REF
from inspect_source_recovery_v1 import INCIDENT_PINS
from v33_phase_evidence_v3 import ReadSet, require

SOURCE='artifacts/random-TRAIN-recovery-v1-staged'
CONTROL='artifacts/random-TRAIN-recovery-controller-v1'
WORKER='artifacts/random-TRAIN-recovery-control-controller-v1'
PROTOCOL='artifacts/random-TRAIN-recovery-protocol-v1/PLAN.json'
PROTOCOL_SHA='7fcf8e749a0486c95eac19616bf341cdd68a049ab18ebeaefd36a86ba8711a41'
STATE='artifacts/connected-learning-live-v30/state.json'


def completed(plan, parent, worker):
    require(plan['arguments']['namespace']==SOURCE and plan['arguments']['windows']==4
            and plan['arguments']['total_cpu']==7200 and plan['arguments']['total_wall']==14400
            and plan['worker_cpu']==6900 and plan['controller_cpu']==296,
            'exact prospective schedule/resources required')
    require(parent.get('status')=='COMPLETED_BOUNDED_COLLECTION_NOT_LIVE_RECOVERY'
            and type(parent.get('exit_code')) is int and parent['exit_code']==0
            and parent.get('worker_completed')==worker,'actual successful controller reap required')
    require(worker.get('status')=='COMPLETED_FIXED_COLLECTION_NOT_SOURCE_HEALTH'
            and worker.get('fixed_windows')==4 and worker.get('next_batch')==1621
            and worker.get('namespace')==SOURCE,'all four windows required')
    for body in (parent,worker):
        require(body.get('native_launch_authorized') is False
                and body.get('source_recovery_authorized') is False
                and body.get('no_automatic_retry') is True,'completion must not grant live permission')


def chain(reads, folder, transaction):
    path=Path(folder)
    started=reads.read(path/'STARTED.json','journal_start')
    previous=reads.pins[str(path/'STARTED.json')]
    require(started['transaction_id']==transaction,'journal transaction differs')
    paths=tuple(sorted(path.glob('event-*.json')))
    events=[]
    for index,name in enumerate(paths,1):
        body=reads.read(name,'journal_event')
        require(name.name==f'event-{index:06d}.json' and body['sequence']==index
                and body['transaction_id']==transaction and body['previous_sha256']==previous,
                'journal gap/identity/hash-chain mismatch')
        previous=reads.pins[str(name)];events.append(body)
    require(tuple(sorted(path.glob('event-*.json')))==paths,'journal membership changed')
    return events


def batch_metrics(collection, shards):
    require(collection.get('conditions')==16 and collection.get('reference_labels')==0
            and type(collection.get('solved_normalized_views')) is int
            and 0<=collection['solved_normalized_views']<=4,'complete original batch required')
    cpu=collection.get('search_cpu_seconds')
    require(type(cpu) in (int,float) and math.isfinite(cpu) and cpu>=0,'finite batch CPU required')
    require(all(type(x['result']['cpu_seconds']) in (int,float)
                and math.isfinite(x['result']['cpu_seconds']) and x['result']['cpu_seconds']>=0 for x in shards),
                'finite nonnegative condition CPU required')
    require(len(shards)==16 and math.isclose(sum(x['result']['cpu_seconds'] for x in shards),cpu,
            rel_tol=1e-12,abs_tol=1e-7),'all16 condition CPU sums differ')
    require(sum(len(x['result']['episodes']) for x in shards)==collection['independently_replayed_episodes'],
            'persisted episode count differs; not a new geometric replay')


def verify(root):
    root=Path(root);physical=ReadSet(root);reads=InventoryReads()
    plan=physical.read(PROTOCOL,PROTOCOL_SHA)['body']
    physical.pins(repository_pins(root,plan['reviewed_inputs']))
    for name in [CONTROL+'/FAILED.json',WORKER+'/WORKER_FAILED.json',SOURCE+'/STOP_REQUEST']:
        require(physical.absent(name),'failed/partial/stopped source refused')
    parent=physical.read(CONTROL+'/COMPLETED.json')['body']
    worker=physical.read(WORKER+'/WORKER_COMPLETED.json')['body']
    completed(plan,parent,worker)
    actual=physical.read(CONTROL+'/PLAN.json')
    require(all(actual['body'].get(k)==v for k,v in plan.items()),'runtime/prospective plan differs')
    bootstrap=physical.read(CONTROL+'/BOOTSTRAP.json')['body']
    wp=reads.read(WORKER+'/WORKER_PLAN.json','worker_plan')
    require(bootstrap['request_sha256']==actual['sha256'] and bootstrap['parent_pid']==actual['body']['parent_pid']
            and bootstrap['cpu']==[6900,6900] and bootstrap['deadline']==actual['body']['deadline'],
            'kernel limit/identity handshake differs')
    require(wp['arguments']==plan['arguments'] and wp['CPU_limit']['pid']==bootstrap['pid']
            and wp['CPU_limit']['parent_pid']==bootstrap['parent_pid'],'worker identity/argument binding differs')
    require(REF not in wp['immutable_inputs'] and STATE not in wp['immutable_inputs'],
            'mutable boundary cannot be a persistent dependency')
    ce=chain(reads,CONTROL,'bounded-recovery-controller-v1')
    we=chain(reads,WORKER,'bounded-random-recovery-worker-v1')
    require([e['event'] for e in ce]==['WORKER_LAUNCHED','BOOTSTRAP_VERIFIED','WORKER_REAPED_AND_COMPLETED']
            and ce[-1]['details']==parent,'controller completion journal differs')
    expected=[]
    for first in range(1605,1621,4):
        expected += ['WINDOW_BEGIN']+['BATCH_CONTEXT_BOUND']*4+['WINDOW_COMMITTED']
    require([e['event'] for e in we]==expected+['WORKER_PAYLOAD_COMPLETED']
            and we[-1]['details']==worker,'exact full worker schedule journal required')
    for p,h in INCIDENT_PINS.items():reads.read(p,'original_incident',h)
    old=reads.read('artifacts/random-TRAIN-stream-v30/READY.json','accepted_old_parent')
    old_audit=reads.read(old['audit'],'accepted_old_audit',old['audit_sha256'])
    require(old_audit['status']=='passed_data_only' and old_audit['manifest_sha256']==old['manifest_sha256'],
            'original accepted parent audit differs')
    previous_bank=old['bank'];previous_audit=old['audit']
    previous=reads.read(Path(previous_bank)/'manifest.json','old_parent_manifest',old['manifest_sha256'])
    manifest=reads.read(SOURCE+'/manifest.json','completed_source')
    require(manifest['status']=='ready_for_next_batch' and manifest['next_batch']==1621
            and len(manifest['completed'])==4,'full terminal source manifest required')
    require(sorted(p.name for p in Path(SOURCE).glob('batch-*'))==[f'batch-{i:06d}' for i in range(1605,1621)],
            'exact16 batch inventory required')
    summaries=[];all_pins={};initial_ids=set();final_ids=set()
    for offset,entry in enumerate(manifest['completed']):
        first=1605+4*offset;window=Path(SOURCE)/f'window-{first:06d}-{first+3:06d}'
        require(we[6*offset]['details']==dict(first_batch=first,last_batch=first+3)
                and we[6*offset+5]['details']==dict(first_batch=first,last_batch=first+3),
                'window journal ranges differ')
        require(entry['first_batch']==first and entry['last_batch']==first+3,'window gap/duplicate')
        bank=reads.read(window/'bank/manifest.json','completed_bank',entry['bank_sha256'])
        audit=reads.read(window/'bank-audit/report.json','completed_audit')
        require(bank['parent_bank']==previous_bank and bank['parent_audit']==previous_audit
                and bank['paths'][:len(previous['paths'])]==previous['paths']
                and bank['quarantined_path_ids']==previous['quarantined_path_ids'],
                'additive ancestry/old evidence/quarantine differs')
        require(audit['status']=='passed_data_only' and audit['manifest_sha256']==entry['bank_sha256']
                and audit['full_paths_replayed']==len(bank['paths'])
                and audit['new_paths']==len(bank['new_path_ids']),'persisted bank audit binding differs')
        ids=[];names=set()
        for row in bank['paths']:
            name=row['file'];require(Path(name).name==name and name not in ('.','..')
                and name not in names,'duplicate/unsafe row')
            names.add(name)
            body=reads.read(window/'bank'/name,'bank_row',row['sha256']);ids.append(body['path_id'])
        require(len(ids)==len(set(ids)),'duplicate semantic bank path')
        if offset==0:initial_ids=set(ids[:len(previous['paths'])])
        final_ids=set(ids)
        yield_report=reads.read(window/'yield-audit.json','window_yield')
        solved=yield_report['solved_normalized_views'];cpu=yield_report['search_cpu_seconds']
        require(yield_report['passed'] is True and yield_report['conditions']==64
                and yield_report['all_batches_counted'] is True and yield_report['reference_labels']==0
                and type(solved) is int and 8<=solved<=16 and type(cpu) in (int,float)
                and math.isfinite(cpu) and cpu>=0 and cpu/solved<=300,'original yield gate failed')
        contract=reads.read(window/'contract.json','window_contract')
        require(contract['first_batch']==first and contract['batches']==4
                and contract['minimum_solved_views']==8 and contract['maximum_CPU_per_solved_view']==300
                and contract['all_batches_count'] is True,'original window contract differs')
        required=[window/'yield-audit.json',window/'contract.json']
        batches=[]
        for index in range(first,first+4):
            d=Path(SOURCE)/f'batch-{index:06d}'
            context=reads.read(Path(WORKER)/f'context-{index:06d}.json','durable_context')
            event=we[offset*6+1+(index-first)]
            require(event['details']['batch']==index and event['details']['context_sha256']==
                    reads.pins[str(Path(WORKER)/f'context-{index:06d}.json')],'context journal binding differs')
            require(context['batch']==index and context['inputs'].get(WORKER+'/WORKER_PLAN.json')==
                    reads.pins[WORKER+'/WORKER_PLAN.json'] and REF not in context['inputs']
                    and STATE not in context['inputs'],'context/plan/mutable-input binding differs')
            bc=reads.read(d/'contract.json','batch_contract');supply=reads.read(d/'supply.json','supply')
            require(bc['batch']==index and bc['seed']==20261023460 and bc['opportunities']==256
                    and bc['supply_CPU']==30 and bc['requested_views']==4 and bc['minimum_groups']==4
                    and bc['min_depth']==4 and bc['max_depth']==8 and bc['max_strands']==6
                    and bc['first_generator_index']==index*256 and bc['reference_is_training_label'] is False,
                    'original generation contract differs')
            require(supply['status']=='completed' and len(supply['rows'])==4 and supply['training_labels']==0,
                    'full novel roster required; references not labels')
            require(all(bc['inputs'].get(k)==v for k,v in context['inputs'].items()),'batch dropped context input')
            actor=reads.read(d/'actor.json','actor');reads.read(actor['file'],'actor_checkpoint',actor['sha256'],json_body=False)
            shards=[]
            for r in range(4):
                for weight in (10,1000):
                    for seed in (20261023461,20261023462):
                        value=reads.read(d/f'search-{r}-{weight}-{seed}.json','completed_condition')
                        require(value['root']==r and value['weight']==weight and value['seed']==seed
                                and value['actor']==actor,'exact condition/actor coverage differs')
                        shards.append(value)
            collection=reads.read(d/'collection.json','batch_collection');batch_metrics(collection,shards)
            batches.append(collection);required.append(d/'collection.json')
            all_pins=merge_pins(all_pins,context['inputs'],bc['inputs'])
        require([b['batch'] for b in yield_report['batches']]==list(range(first,first+4))
                and sum(b['solved_normalized_views'] for b in batches)==solved
                and math.isclose(sum(b['search_cpu_seconds'] for b in batches),cpu,rel_tol=1e-12,abs_tol=1e-7),
                'per-batch/window totals differ')
        for name in required:
            require(bank['inputs'].get(str(name))==reads.pins[str(name)],'bank dropped exact window evidence')
        all_pins=merge_pins(all_pins,bank['inputs'])
        summaries.append(dict(first=first,last=first+3,solved=solved,search_CPU=cpu,new_paths=len(bank['new_path_ids'])))
        previous=bank;previous_bank=str(window/'bank');previous_audit=str(window/'bank-audit/report.json')
    ready=reads.read(SOURCE+'/READY.json','terminal_READY')
    require(ready['bank']==previous_bank==manifest['current_bank'] and ready['audit']==previous_audit==manifest['current_audit']
            and ready['manifest_sha256']==manifest['completed'][-1]['bank_sha256']
            and ready['audit_sha256']==reads.pins[previous_audit],'terminal READY differs')
    physical.pins(repository_pins(root,all_pins));reads.finish();physical.finish()
    return dict(status='VERIFIED_COMPLETED_COLLECTION_NOT_INSTALLED',windows=summaries,
        conditions=256,novel_roots=64,new_semantic_paths=len(final_ids-initial_ids),
        final_bank=previous_bank,final_bank_sha256=manifest['completed'][-1]['bank_sha256'],
        source_cursor=1621,metadata_pins=len(reads.pins),inputs_verified=len(all_pins),
        source_installation_authorized=False,native_launch_authorized=False,runtime_verified=False,
        fresh_geometric_replay=False,limitation='Persisted audit/content/lineage verification, not process ownership or live source recovery.')


if __name__=='__main__':
    print(json.dumps(verify(Path.cwd().resolve()),sort_keys=True,allow_nan=False))
