"""One future four-batch window in the separate V33 source namespace.

Launch only from the source-bound supervisor with an immutable reviewed binding.
No initialization/resume/retry of the completed recovery attempt is supported.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time


def forbid_descendants(event,arguments):
    if event in ('subprocess.Popen','os.fork','os.forkpty','os.posix_spawn',
                 'os.spawn','os.exec','os.system'):
        raise RuntimeError('source worker descendants forbidden')


def main():
    # Limits were armed before site/archive imports by the -S bootstrap.
    # NEVER replace/reset its absolute deadline or raise an inherited CPU cap.
    deadline=float(os.environ['RF_V33_SOURCE_DEADLINE'])
    if (not time.monotonic()<deadline or deadline-time.monotonic()>3600
            or int(os.environ['RF_V33_SOURCE_PARENT']) != os.getppid()):
        raise ValueError('retained parent/absolute deadline required')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    parser.add_argument('--parent-ready',required=True)
    parser.add_argument('--batches',type=int,required=True)
    parser.add_argument('--binding',required=True)
    parser.add_argument('--binding-sha256',required=True)
    args=parser.parse_args()
    run(args)


def run(args):
    from v33_phase_evidence_v3 import ReadSet, require
    from v33_cutover_artifacts_v1 import MetadataDirectory,OneShotJournal
    from recovery_source_binding_v1 import merge_pins,repository_pins
    import v33_source_binding_v1 as binding
    root=Path.cwd().resolve()
    require(args.out == binding.STREAM and args.parent_ready == binding.STREAM+'/READY.json'
            and args.batches == 4,'exact separate V33 source/window required')
    stable=ReadSet(root)
    contract=stable.read(args.binding,args.binding_sha256)['body']
    binding.validate_source_contract(contract)
    require(contract.get('status') == 'reviewed_v33_replacement_source_binding'
            and contract.get('namespace') == binding.STREAM
            and contract.get('first_batch') == binding.FIRST
            and contract.get('recovery_ready_sha256') == binding.RECOVERY_READY_SHA,
            'reviewed immutable source contract required')
    required=binding.IMPLEMENTATION_FILES
    require(required <= contract['inputs'].keys(),'externally reviewed collector closure required')
    binding.require_external_closure(contract['inputs'])
    stable.pins(contract['inputs'])
    require(resource.getrlimit(resource.RLIMIT_CPU) == (1725,1725)
            and signal.getsignal(signal.SIGALRM) == signal.SIG_DFL
            and 0 < signal.getitimer(signal.ITIMER_REAL)[0] <=
                float(os.environ['RF_V33_SOURCE_DEADLINE'])-time.monotonic()+0.1
            and signal.SIGALRM not in signal.pthread_sigmask(signal.SIG_BLOCK,set())
            and Path(sys.argv[0]).name == 'collect_connected_learning_v33_source_v1.py',
            'actual dedicated child/kernel cap readback required')
    manifest=stable.read(binding.STREAM+'/manifest.json')['body']
    require(manifest['status'] == 'ready_for_next_batch','partial/failed source cannot restart')
    first=manifest['next_batch']
    binding.complete_cursor(binding.FIRST,first,manifest['completed'])
    bootstrap=root/binding.STREAM/f'bootstrap-{first:06d}'
    require(os.environ.get('RF_V33_SOURCE_BOOTSTRAP') == str(bootstrap)
            and (bootstrap/'BOOTSTRAP_STARTED').is_file(),
            'permanent preimport source bootstrap receipt required')
    stable.finish()
    control=Path(binding.STREAM)/f'control-{first:06d}'
    # Permanent separate attempt, even if failure occurs before window creation.
    control.mkdir(exist_ok=False)
    with MetadataDirectory(control.resolve()) as directory:
        journal=OneShotJournal(directory,f'v33-source-window-{first}')
        try:
            import learning_pipeline_v30 as pipeline
            import collect_connected_learning_v28b as shallow
            import collect_connected_learning_v30 as original
            import eligible_positive_bank_v28a as eligible
            from recovery_collection_context_v1 import installed
            parent=binding.STREAM+'/READY.json'
            ready=pipeline.read(Path(parent))
            require(ready['bank'] == manifest['current_bank']
                    and ready['audit'] == manifest['current_audit'],'source parent differs')
            class Context:
                def __init__(self):
                    self.next_batch=first;self.pins={};self.context=None;self.poisoned=False
                def registry_values(self):
                    require(self.context is not None,'generation context missing')
                    return (set(self.context['groups']),set(self.context['protected']),
                            set(self.context['known']),dict(self.pins))
                def generate(self,generator,out,batch,prior):
                    require(not self.poisoned and batch == self.next_batch
                            and first <= batch < first+4,'one-shot fixed batch cursor required')
                    self.poisoned=True
                    fresh=binding.refresh_generation(batch)
                    if self.context is not None:
                        require(fresh['context']['groups'] == self.context['groups']
                                and fresh['context']['protected'] == self.context['protected'],
                                'protection changed inside window')
                        fresh['context']['known'].update(self.context['known'])
                    self.context=fresh['context']
                    self.pins=merge_pins(self.pins,fresh['inputs'],contract['inputs'],
                        {args.binding:args.binding_sha256})
                    receipt=dict(batch=batch,inputs=self.pins,boundary=fresh['boundary'],
                                 no_automatic_retry=True)
                    digest=directory.publish_once(f'context-{batch:06d}.json',receipt)
                    journal.event('BATCH_CONTEXT_BOUND',dict(batch=batch,context_sha256=digest))
                    result=generator(out,batch,prior)
                    require(result['status'] == 'completed','partial supply; no retry')
                    self.next_batch+=1;self.poisoned=False
                    return result
            context=Context()
            # Same installed shallow generator, quarantine writer and eligible
            # auditor. The new context substitutes only the source/novelty bind.
            with installed(context):
                shallow.FIRST_BATCH=binding.FIRST
                shallow.prior_rosters=lambda:sorted(set(original.rosters())
                    | set(Path(binding.RECOVERY).glob('batch-*/supply.json'))
                    | set(Path(binding.STREAM).glob('batch-*/supply.json')))
                journal.event('WINDOW_BEGIN',dict(first_batch=first,last_batch=first+3))
                pipeline.collect(Path(binding.STREAM),Path(ready['bank']),Path(ready['audit']),4)
            final=pipeline.read(Path(binding.STREAM)/'manifest.json')
            require(final['status'] == 'ready_for_next_batch' and context.next_batch == first+4
                    and not context.poisoned,'window failed; preserve without retry')
            binding.complete_cursor(binding.FIRST,final['next_batch'],final['completed'])
            report=pipeline.read(Path(binding.STREAM)/f'window-{first:06d}-{first+3:06d}/yield-audit.json')
            require(report['passed'] is True,'yield gate failed')
            journal.event('WINDOW_COMMITTED',dict(first_batch=first,last_batch=first+3))
            directory.publish_once('COMPLETED.json',dict(status='COMPLETED_V33_SOURCE_WINDOW',
                first_batch=first,last_batch=first+3,no_automatic_retry=True))
        except BaseException as error:
            try:
                directory.publish_once('FAILED.json',dict(error=repr(error)[:2048],
                    status='FAILED_V33_SOURCE_WINDOW_REVIEW_REQUIRED',no_automatic_retry=True))
            except BaseException:
                pass
            raise


if __name__ == '__main__':
    main()
