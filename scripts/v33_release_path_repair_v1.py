"""Continuation-only path repair. Never repeats old stop/origin/source/CPU6.

All old failed files stay immutable. Repository-local absolute aliases are
canonicalized with conflict refusal; no SHA or semantic validation is skipped.
"""
from pathlib import Path
import time
import psutil
from recovery_source_binding_v1 import repository_pins,merge_pins
from v33_phase_evidence_v3 import ReadSet,require
from v33_source_cutover_adapter_v1 import Adapter as BaseAdapter,native_publication_ready,ROOT,BINDING,discover
import v33_cutover_adapter_v1 as original

REPAIR='artifacts/v33-release-path-repair-v1'
SOURCE_REVIEW='artifacts/v33-source-cutover-review-v2/report.json'
SOURCE_REVIEW_SHA='7f22bdbe2be2fa0f3b48e0d560ddde274763398ac77ce5e1157be2c20f49b687'
FAILED='artifacts/v33-cutover-v1/event-000003.json'
FAILED_SHA='5549e852ab3497942de1229ef356da459825133175c453d33a0588ef7298132e'
CPU=ROOT+'/round-000-CPU/report.json'
CPU_SHA='88571d1eed4e1c8555ea5fd8eb2237f823b60d0bf4e95729f315807cd8eb35ca'
SETTINGS=ROOT+'/round-000-CPU-settings.json'
SETTINGS_SHA='4dfe5fea2e16ca811936be0c8973981d057ac7b6d9fbdf4c2019c9e0bbc88edf'
ORIGIN='artifacts/paired-learning-C-D-48h200k-v1/origin.json'
ORIGIN_SHA='0103330c1b42c2350741c05b29e2f114b982286f1817493fe44e007fc35591b3'
PARENT='artifacts/continuous-r2-connected-v30-141/step-3615523.pt'
PARENT_SHA='fb753eb6b912590dd9981363a2fe14ca644d88955579b603c911cf2658308d76'
FILES={'scripts/v33_release_path_repair_v1.py','scripts/execute_v33_release_path_repair_v1.py',
       'tests/test_v33_release_path_repair_v1.py'}

def canonical_inputs(root,*maps):
    # Normalize EACH map first, so an absolute/relative disagreement cannot be
    # hidden by update order. Every distinct original target remains required.
    return merge_pins(*(repository_pins(Path(root),m) for m in maps))

def validate_cpu(cpu,settings):
    from balanced_rollout_preferences_v33 import numerical_gate
    require(cpu.get('status')=='passed_v33_round_CPU_technical' and cpu.get('updates')==6
        and cpu.get('AdamW_states')==71 and cpu.get('exact_CPU_restore') is True
        and cpu.get('weights_saved') is False and cpu.get('active_clock_modified') is False
        and cpu.get('teacher_frozen') is True and cpu.get('teacher_RNG_neutral') is True,
        'existing CPU6 technical proof differs')
    require(cpu['source_sha256']==settings['parent_sha256']==PARENT_SHA
        and settings['parent']==PARENT and settings['parent_step']==3615523,
        'existing CPU6 actual FINAL parent differs')
    for prefix in ('positive','random_positive'):
        require(cpu[prefix+'_bank_sha256']==settings[prefix+'_bank_sha256'], 'CPU bank differs')
    require(len(cpu['results'])==6 and sorted(m['positive_sampling_source'] for m in cpu['results'])
        ==['random']*3+['retained']*3,'CPU6 both sources differ')
    for metrics in cpu['results']:
        numerical_gate(metrics)
        require(metrics['rollout_teacher_sha256']==PARENT_SHA
            and metrics['consumed_positive_bank_sha256']==settings['positive_bank_sha256']
            and metrics['consumed_random_bank_sha256']==settings['random_positive_bank_sha256'],
            'CPU6 teacher/consumption drift')
    require(cpu['results'][-1]['connected_consumption']['retained']==3
        and cpu['results'][-1]['connected_consumption']['random']==3, 'CPU6 count differs')

def validate_failure_stage(failed,clean,source,origin,settings):
    require(failed.get('sequence')==3 and failed.get('event')=='FAILED_PRESERVE_REVIEW'
        and failed.get('details')==dict(error="EvidenceRefused('invalid input path')",stop_requested=True),
        'only exact pre-release path failure is repairable')
    p=clean.get('details',{})
    require(clean.get('sequence')==2 and clean.get('event')=='old_clean_full_stop'
        and p.get('step')==3615523 and p.get('checkpoint')==PARENT and p.get('checkpoint_sha256')==PARENT_SHA
        and p.get('learner_exit_code')==p.get('supervisor_exit_code')==0
        and p.get('finite_AdamW_states')==71 and p.get('all_old_owned_workers_absent') is True
        and p.get('RNG_EMA_origins_preserved') is True and p.get('source_integrity_verified') is True,
        'actual clean FINAL proof differs')
    require(source.get('status')=='ready_for_next_batch' and source.get('next_batch')==1621
        and source.get('completed')==[], 'initialized source advanced/failed')
    require(origin.get('status')=='captured_cutover_NOT_NATIVE_RELEASE'
        and origin['parent']['checkpoint']==PARENT and origin['parent']['step']==3615523
        and origin['parent']['checkpoint_sha256']==PARENT_SHA
        and origin['source_transition']['actual_exit_codes']==dict(owner=0,learner=0,MAIN=0),
        'existing origin/actual exit proof differs')
    require(settings['D_origin']==ORIGIN and settings['D_origin_sha256']==ORIGIN_SHA
        and settings['rollout_teacher']==PARENT and settings['rollout_teacher_sha256']==PARENT_SHA,
        'existing CPU settings origin/teacher differs')

class Adapter(BaseAdapter):
    def validate_stopped_stage(self,plan):
        from v33_source_cutover_adapter_v1 import discover
        from connected_learning_supervisor_v30 import validate_parent,checked_ready
        require(plan.get('schema')=='v33-release-path-repair-plan-v1'
            and FILES<=plan['code_inputs'].keys(), 'exact external repair closure required')
        reads=ReadSet(original.REPO)
        reads.pins(plan['code_inputs']);reads.pins(plan['phase_pins'])
        require(plan['phase_pins'].get(FAILED)==FAILED_SHA and plan['phase_pins'].get(CPU)==CPU_SHA
            and plan['phase_pins'].get(ORIGIN)==ORIGIN_SHA
            and plan['phase_pins'].get(SETTINGS)==SETTINGS_SHA,'exact failed stage pins required')
        for path in (REPAIR,original.TRANSACTION/'release.json',Path(ROOT)/'prepared.json',
                     Path(ROOT)/'state.json',Path(ROOT)/'failure.json',
                     'artifacts/continuous-r2-start-spec-connected-v33-000.json',
                     'artifacts/continuous-r2-connected-v33-000'):
            require(reads.absent(str(path)), 'repair/native publication already attempted: '+str(path))
        require(not any(discover().values()), 'old/new RF workers remain')
        events=tuple(sorted(original.TRANSACTION.glob('event-*.json')))
        require([p.name for p in events]==['event-000001.json','event-000002.json','event-000003.json'],
            'original failure journal changed')
        previous=original.sha(original.TRANSACTION/'STARTED.json')
        for i,path in enumerate(events,1):
            event=original.read(path)
            require(event['sequence']==i and event['previous_sha256']==previous,'old journal chain differs')
            previous=original.sha(path)
        cpu=reads.read(CPU,CPU_SHA)['body'];settings=reads.read(SETTINGS,SETTINGS_SHA)['body']
        origin=reads.read(ORIGIN,ORIGIN_SHA)['body']
        stopped_main=reads.read(str(original.SOURCE/'manifest.json'),origin['source_manifest_sha256'],
            limit=64*1024*1024)['body']
        require(stopped_main['status']=='requested_or_storage_stop','actual MAIN stopped boundary differs')
        source=reads.read('artifacts/random-TRAIN-stream-v33/manifest.json')['body']
        clean=reads.read(str(events[1]))['body'];failed=reads.read(FAILED,FAILED_SHA)['body']
        validate_failure_stage(failed,clean,source,origin,settings);validate_cpu(cpu,settings)
        reads.pins(canonical_inputs(original.REPO,cpu['inputs']))
        require(original.sha(BINDING)==self.source_binding_sha==source['source_binding_sha256'],
            'initialized source binding differs')
        require(original.read('artifacts/random-TRAIN-stream-v33/READY.json')==self.recovery_ready_body(),
            'initialized source READY differs from preserved recovery')
        old=original.read(original.OLD/'state.json')
        require(old['status']=='STOPPED_LEARNER' and old['exit_code']==0
            and old['supply_stopped'] is True and old['main_intake_stopped'] is False,
            'honest old stopped source state differs')
        for path in (original.OLD/'STOP_REQUEST',Path(PARENT).parent/'STOP_REQUEST',original.SOURCE/'STOP_REQUEST'):
            require(original.read(path)==dict(reason=original.REASON),'exact cutover STOP differs')
        saved_settings,folder,manifest,entry,saved=validate_parent()
        require(str(folder/entry['file'])==PARENT and entry['step']==saved['step']==3615523
            and entry['sha256']==PARENT_SHA and manifest['stop_reason']=='user_stop_request',
            'actual FINAL parent changed')
        self.parent_checkpoint=PARENT;self.ref=reads.read(str(original.REF),plan['phase_pins'][str(original.REF)])['body']
        require(self.ref['spec']==str(original.OLD.parent/'continuous-r2-start-spec-connected-v30-141.json')
            and self.ref['out']==str(Path(PARENT).parent) and self.ref['registered_step']==3589731
            and original.sha(self.ref['spec'])==self.ref['spec_sha256'],
            'authoritative old REF changed')
        self.frozen_main_ready=original.read(original.OLD/'state.json')['latest_main_ready']
        ready=checked_ready(Path(self.frozen_main_ready))
        require(ready['bank']==settings['positive_bank'] and ready['manifest_sha256']==cpu['positive_bank_sha256'],
            'frozen MAIN bank differs from passed CPU')
        random=checked_ready(Path('artifacts/random-TRAIN-stream-v33/READY.json'))
        require(random['bank']==settings['random_positive_bank'] and random['manifest_sha256']==cpu['random_positive_bank_sha256'],
            'frozen random bank differs from passed CPU')
        self.frozen_main_ready_sha=original.sha(self.frozen_main_ready)
        require(not any(discover().values()),'RF worker appeared during stopped proof')
        reads.finish()
        return dict(parent=clean['details'],origin=origin,settings=settings,cpu=cpu)

    def recovery_ready_body(self):
        from v33_source_binding_v1 import RECOVERY,RECOVERY_READY_SHA
        reads=ReadSet(original.REPO);body=reads.read(RECOVERY+'/READY.json',RECOVERY_READY_SHA)['body']
        reads.finish();return body

    def publish_existing_release(self,state,extra_inputs):
        from v33_release_contract_v1 import accepted_risk,RISK_SHA
        from paired_learning_cd_gate_v1 import C_ANALYSIS_SHA
        import connected_learning_supervisor_v33_source_v1 as wrapper
        parent=state['parent']
        fields=dict(rollout_teacher=PARENT,rollout_teacher_sha256=PARENT_SHA,
            D_origin=ORIGIN,D_origin_sha256=ORIGIN_SHA,**self.preflight['registry_settings'])
        inputs=canonical_inputs(original.REPO,self.preflight['inputs'],accepted_risk()[1],
            self.source_review['inputs'],self.source_binding['inputs'],extra_inputs,{
                ORIGIN:ORIGIN_SHA,PARENT:PARENT_SHA,CPU:CPU_SHA,SETTINGS:original.sha(SETTINGS),
                self.preflight_path:self.preflight_sha,BINDING:self.source_binding_sha,
                self.source_review_path:self.source_review_sha,self.frozen_main_ready:self.frozen_main_ready_sha,
                self.source_review['test_log']:self.source_review['test_log_sha256'],
                self.source_review['independent_review']:self.source_review['independent_review_sha256']})
        verification=ReadSet(original.REPO);verification.pins(inputs);verification.finish()
        release=dict(status='passed_v33_cutover_preflight',**fields,inputs=inputs,
            human_risk_receipt_sha256=RISK_SHA,historical_retention_canary_passed=False,
            accepted_preference_regression_risk=True,technical_preflight_passed=True,
            immutable_C_analysis_sha256=C_ANALYSIS_SHA,source_route='direct_degraded_v30_to_v33',
            source_binding=BINDING,source_binding_sha256=self.source_binding_sha,
            source_review=self.source_review_path,source_review_sha256=self.source_review_sha,
            path_repair=dict(original_failure=FAILED,original_failure_sha256=FAILED_SHA,
                existing_CPU_sha256=CPU_SHA,existing_origin_sha256=ORIGIN_SHA))
        path=Path(REPAIR)/'release.json';digest=original.publish(path,release)
        fields.update(rollout_release=str(path),rollout_release_sha256=digest)
        native=wrapper.install(fields);self.source_native=native
        spec=native.prepare(0,Path(self.frozen_main_ready),Path('artifacts/random-TRAIN-stream-v33/READY.json'),Path(CPU))
        original.publish(Path(ROOT)/'prepared.json',dict(spec=str(spec),main_ready=self.frozen_main_ready,
            random_ready='artifacts/random-TRAIN-stream-v33/READY.json',source_binding_sha256=self.source_binding_sha))
        return dict(spec=str(spec),release=str(path),parent_sha256=PARENT_SHA)

    def native_commission_once(self, release):
            original.launch_headroom()
            spawned_at = time.monotonic()
            self.native = self.source_native.loop.spawn([
                'scripts/connected_learning_supervisor_v33_source_v1.py', '--start'], Path(ROOT)/'supervisor.log')
            self.native_owned = original.OwnedProcess(self.native.pid, cwd=original.REPO,
                command=psutil.Process(self.native.pid).cmdline())
            settings = original.read(release['spec'])
            from v33_release_contract_v1 import validate
            validate(settings)
            out = Path(settings['out'])
            expected_ref = dict(out=str(out), spec=release['spec'], spec_sha256=original.sha(release['spec']),
                registered_step=settings['parent_step']+2, bank_manifest_sha256=settings['bank_sha256'])
            deadline = spawned_at+1800
            prestate_deadline = spawned_at+180
            while time.monotonic() < deadline:
                self.native_owned.verify()
                require(self.native.poll() is None and not (Path(ROOT)/'failure.json').exists(),
                        'source-bound native supervisor failed; no retry')
                # Atomic REF is published ONLY AFTER audit file+directory fsync.
                # Never read an O_EXCL audit merely because a partial file exists.
                current_ref = original.read(original.REF)
                listing = discover()
                state_path = Path(ROOT)/'state.json'
                require(not state_path.is_symlink(), 'native state symlink refused')
                # Recheck absence AFTER the actual catalogue. If state appeared
                # before a child was spawned, take the real published-state branch.
                if not state_path.exists():
                    require(current_ref == self.ref and time.monotonic() < prestate_deadline,
                            'native pre-state deadline/REF differs')
                    require(all(not listing[k] for k in ('owner','learner','MAIN','collector','intake'))
                            and len(listing['replacement']) == 1
                            and listing['replacement'][0].identity() == self.native_owned.identity(),
                            'native pre-state owner/child catalogue differs')
                    prepared = original.read(Path(ROOT)/'prepared.json')
                    require(prepared['spec'] == release['spec']
                            and prepared['source_binding_sha256'] == self.source_binding_sha
                            and original.sha(BINDING) == self.source_binding_sha
                            and original.sha(release['spec']) == expected_ref['spec_sha256'],
                            'native pre-state immutable preparation changed')
                    validate(settings)  # Original release/origin/input checks, never fake runtime.
                    time.sleep(2)
                    continue
                state = original.read(state_path)
                ready = native_publication_ready(state,current_ref,expected_ref,self.ref,
                                                 listing,self.native_owned.identity())
                if current_ref == expected_ref:
                    path = out/'commissioning-audit.json'
                    proof = original.read(path)
                    require(proof['status'] == 'passed_native_V33_commissioning'
                            and proof['parent_sha256'] == release['parent_sha256']
                            and proof['spec_sha256'] == expected_ref['spec_sha256']
                            and proof['updates'] == 2 and proof['AdamW_states'] == 71
                            and proof['accepted_native_updates_preserved'] is True,
                            'source-bound native commission proof differs')
                    from balanced_rollout_preferences_v33 import numerical_gate
                    numerical_gate(proof['metrics'])
                    metrics = proof['metrics']; counts = metrics['connected_consumption']
                    require(all(counts[k] == 1 for k in ('retained','random','new_retained','new_random'))
                            and metrics['rollout_teacher_sha256'] == settings['rollout_teacher_sha256']
                            and metrics['rollout_ownership_registry_sha256'] == settings['rollout_ownership_registry_sha256']
                            and proof['D_origin_sha256'] == settings['D_origin_sha256'],
                            'native commission source/history metrics differ')
                    checkpoint = proof['checkpoint']; name = checkpoint['file']
                    require(Path(name).name == name and name not in ('.','..')
                            and checkpoint['step'] == settings['parent_step']+2
                            and original.sha(out/name) == checkpoint['sha256'], 'native checkpoint bytes differ')
                    require(original.read(original.REF) == expected_ref, 'native REF changed after proof')
                    if ready:
                        # The pinned native writer atomically replaces the manifest
                        # once on --resume startup. Sample its coherent content only
                        # AFTER the actual owned continuous process is published;
                        # this sample is NOT runtime/immutable-input verification.
                        # No long-lived ReadSet spans checkpointed -> training.
                        initial = original.read(out/'manifest.json')
                        require(checkpoint in initial['checkpoints'] and
                                initial['contract']['inputs'].get(release['spec']) == expected_ref['spec_sha256'],
                                'native startup checkpoint/spec contract differs')
                        if initial.get('status') == 'checkpointed':
                            require(initial.get('stop_reason') == 'smoke_complete'
                                    and initial.get('optimizer_steps') == settings['parent_step']+2,
                                    'not the exact native checkpointed startup')
                            require(time.monotonic() < deadline, 'native initialization exceeded original deadline')
                            time.sleep(2)
                            continue
                        require(initial.get('status') == 'training', 'unknown native manifest publication state')
                        reads = ReadSet(original.REPO)
                        manifest = reads.read(str(out/'manifest.json'))['body']
                        require(manifest.get('status') == 'training' and checkpoint in manifest['checkpoints']
                                and manifest['contract']['inputs'].get(release['spec']) == expected_ref['spec_sha256'],
                                'native training checkpoint/spec contract differs')
                        reads.pins(canonical_inputs(original.REPO,manifest['contract']['inputs'])); reads.finish()
                        require(original.read(original.REF) == expected_ref, 'native REF changed after final proof')
                        require(time.monotonic() < deadline, 'native publication exceeded original deadline')
                        return dict(passed=True, from_parent_sha256=proof['parent_sha256'],
                                    accepted_native_updates_preserved=True)
                time.sleep(2)
            raise TimeoutError('source-bound native commission timed out; preserve/no retry')

