"""One reviewed continuation of exact pre-release failure, not cutover retry."""
import argparse
import json
import os
from pathlib import Path

def continue_once(adapter,plan,plan_path,plan_sha,review,review_sha,commit=False):
    from v33_phase_evidence_v3 import ReadSet,require
    from v33_release_path_repair_v1 import REPAIR,FAILED_SHA,ORIGIN_SHA,CPU_SHA,PARENT_SHA,discover
    from v33_cutover_artifacts_v1 import MetadataDirectory,OneShotJournal
    import v33_cutover_adapter_v1 as original
    adapter.verify_source_review()
    reads=ReadSet(original.REPO);reads.read(plan_path,plan_sha)
    reads.read(review,review_sha,binary=True);reads.pins(plan['code_inputs']);reads.finish()
    state=adapter.validate_stopped_stage(plan)
    if not commit:
        return dict(status='VERIFIED_EXISTING_STOPPED_STAGE_NOT_NATIVE',stop_requested=False,
            existing_CPU_preserved=True,existing_origin_preserved=True)
    original.launch_headroom()
    directory_path=Path(REPAIR);directory_path.mkdir(exist_ok=False)
    with MetadataDirectory(directory_path.resolve()) as directory:
        journal=OneShotJournal(directory,'v33-release-path-repair-continuation-v1')
        try:
            journal.event('existing_stopped_stage_verified',dict(original_failure_sha256=FAILED_SHA,
                FINAL_parent_sha256=PARENT_SHA,origin_sha256=ORIGIN_SHA,CPU_sha256=CPU_SHA,
                plan_sha256=plan_sha,independent_review_sha256=review_sha))
            # No stop/capture/initialize/CPU-check function is called here.
            extras={**plan['code_inputs'],plan_path:plan_sha,review:review_sha,
                str(directory_path/'STARTED.json'):original.sha(directory_path/'STARTED.json'),
                str(directory_path/'event-000001.json'):original.sha(directory_path/'event-000001.json')}
            release=adapter.publish_existing_release(state,extras)
            require(not any(discover().values()),'RF worker appeared before first native launch')
            require(original.read(original.REF)==adapter.ref,'old REF changed before first native launch')
            journal.event('technical_release_prepared',release)
            proof=adapter.native_commission_once(release)
            require(proof.get('passed') is True and proof.get('from_parent_sha256')==PARENT_SHA
                and proof.get('accepted_native_updates_preserved') is True,'native repair proof differs')
            active=adapter.start_continuous_and_verify_advance(proof)
            require(active.get('verified_advancing') is True,'advancing proof absent')
            journal.event('verified_v33_active',active)
            body=dict(status='VERIFIED_V33_ACTIVE',parent_sha256=PARENT_SHA,
                existing_CPU_reused=True,existing_origin_preserved=True,active=active)
            directory.publish_once('COMPLETED.json',body)
            return body
        except BaseException as error:
            journal.event('FAILED_PRESERVE_REVIEW',dict(error=repr(error)))
            raise

def main():
    from execute_v33_source_cutover_v1 import writer_environment,no_other_driver
    from v33_release_path_repair_v1 import Adapter,SOURCE_REVIEW,SOURCE_REVIEW_SHA
    from v33_source_binding_v1 import PREFLIGHT,PREFLIGHT_SHA
    from v33_phase_evidence_v3 import ReadSet
    import psutil
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',required=True);p.add_argument('--plan-sha256',required=True)
    p.add_argument('--review',required=True);p.add_argument('--review-sha256',required=True)
    p.add_argument('--execute',action='store_true');a=p.parse_args()
    if a.execute:writer_environment(Path.cwd().resolve(),os.environ)
    no_other_driver([(p.pid,p.info['cmdline'] or []) for p in psutil.process_iter(['cmdline'])],os.getpid())
    reads=ReadSet(Path.cwd().resolve());plan=reads.read(a.plan,a.plan_sha256)['body'];reads.finish()
    adapter=Adapter(PREFLIGHT,PREFLIGHT_SHA,SOURCE_REVIEW,SOURCE_REVIEW_SHA)
    print(json.dumps(continue_once(adapter,plan,a.plan,a.plan_sha256,a.review,a.review_sha256,a.execute),
        sort_keys=True,allow_nan=False),flush=True)

if __name__=='__main__':main()
