"""One exclusive metadata/test source review; no live controls or model calls.

Requires an independently supplied exact input map and review document. Does
not rerun the historical preflight or collect/search/train any RF data.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

TESTS = [
 'tests/test_check_v30_historical_source_cutover_v1.py',
 'tests/test_v33_source_binding_v1.py',
 'tests/test_collect_connected_learning_v33_source_v1.py',
 'tests/test_v33_source_bootstrap_v1.py',
 'tests/test_connected_learning_supervisor_v33_source_v1.py',
 'tests/test_v33_replacement_cutover_guards_v1.py',
 'tests/test_v33_replacement_cutover_guards_v2.py',
 'tests/test_v33_source_cutover_adapter_v1.py',
 'tests/test_v33_source_cutover_origin_v1.py',
 'tests/test_execute_v33_source_cutover_v1.py',
 'tests/test_prepare_v33_source_cutover_v1.py',
 'tests/test_prepare_v33_source_cutover_v2.py',
 'tests/test_v33_cutover_transaction_v1.py',
 'tests/test_v33_cutover_adapter_v1.py',
 'tests/test_v33_integration_v1.py',
 'tests/test_cutover_safety_v33.py',
 'tests/test_paired_learning_cd_gate_v1.py',
 'tests/test_verify_recovery_collection_v1.py',
]

def review_payload(inputs,proof,review,review_sha,log,log_sha):
    from v33_source_binding_v1 import (FIRST,STREAM,RECOVERY_READY_SHA,RESOURCES,SOURCE_CONTRACT)
    from v33_source_cutover_adapter_v1 import canonical_sha
    from v33_source_binding_v1 import PREFLIGHT_SHA
    if proof.get('status')!='VERIFIED_COMPLETED_COLLECTION_NOT_INSTALLED' or proof.get('source_cursor')!=FIRST:
        raise ValueError('independently complete replacement required')
    binding=dict(status='reviewed_v33_replacement_source_binding',route='direct_degraded_v30_to_v33',
        namespace=STREAM,first_batch=FIRST,recovery_ready_sha256=RECOVERY_READY_SHA,
        old_source_failure_preserved=True,resources=RESOURCES,source_contract=SOURCE_CONTRACT,inputs=inputs)
    return dict(status='passed_v33_source_bound_cutover_review_NOT_NATIVE',route=binding['route'],
        preflight_sha256=PREFLIGHT_SHA,tests_exit_code=0,native_launch_authorized=False,formula_changed=False,
        test_log=log,test_log_sha256=log_sha,test_log_json=False,independent_review=review,
        independent_review_sha256=review_sha,inputs=inputs,source_binding=binding,
        source_binding_sha256=canonical_sha(binding),recovery_verification=proof,
        policy='human-authorized-v2-owned-barrier-no-age-ceiling-no-pending32')

# Fixture workers must not inherit the archive reader's ROOT/env enforcement:
# they intentionally build their own disposable roots. Strip opt-in BEFORE
# site imports in a separate -S interpreter; production transport is untouched.
TEST_BOOTSTRAP = "import os,sys;[os.environ.pop(k,None) for k in ('RF_KNOTS_COMPACT_V31','RF_KNOTS_COMPACT_ROOT','RF_KNOTS_COMPACT_WRITE')];import site;site.main();import pytest;raise SystemExit(pytest.main(sys.argv[1:]))"

def fixture_command():
    return [sys.executable,'-S','-c',TEST_BOOTSTRAP,'-q','-p','no:cacheprovider',*TESTS]

def main():
    from v33_phase_evidence_v3 import ReadSet,require
    from v33_cutover_artifacts_v1 import MetadataDirectory
    from v33_source_binding_v1 import require_external_closure,bind_recovery
    from recovery_source_binding_v1 import repository_pins
    from v33_source_cutover_adapter_v1 import FILES
    from v33_source_binding_v1 import PREFLIGHT,PREFLIGHT_SHA
    from v33_cutover_adapter_v1 import pin_checks
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--inputs',required=True);p.add_argument('--inputs-sha256',required=True)
    p.add_argument('--review',required=True);p.add_argument('--review-sha256',required=True)
    a=p.parse_args();root=Path.cwd().resolve();reads=ReadSet(root)
    inputs=reads.read(a.inputs,a.inputs_sha256)['body']
    require(FILES<=inputs.keys(),'entire adapter/test closure required')
    require(set(TESTS)<=inputs.keys(),'every executed test must be externally pinned')
    require_external_closure(inputs)
    reads.read(a.review,a.review_sha256,binary=True)
    old=reads.read(PREFLIGHT,PREFLIGHT_SHA)['body']
    require(old['status']=='passed_v33_integration_preflight_NOT_NATIVE' and len(old['inputs'])==143,
        'unchanged original preflight required')
    reads.pins(repository_pins(root,old['inputs']));reads.pins(inputs);reads.finish();pin_checks()
    a.out.mkdir(exist_ok=False)
    with MetadataDirectory(a.out.resolve()) as directory:
        directory.publish_once('STARTED.json',dict(schema='v33-source-cutover-review-v2-isolated-fixtures',
            inputs=a.inputs,inputs_sha256=a.inputs_sha256,independent_review_sha256=a.review_sha256,
            no_live_controls=True,no_automatic_retry=True))
        try:
            log=a.out/'tests.log'
            with log.open('x') as stream:
                result=subprocess.run(fixture_command(),
                    stdout=stream,stderr=subprocess.STDOUT,timeout=300)
            log_sha=hashlib.sha256(log.read_bytes()).hexdigest()
            directory.publish_once('tests.json',dict(exit_code=result.returncode,log_sha256=log_sha,tests=TESTS))
            require(result.returncode==0,'source-bound tests failed; preserve/no retry')
            proof=bind_recovery()['proof']
            final=ReadSet(root);final.pins(inputs);final.read(a.inputs,a.inputs_sha256)
            final.read(a.review,a.review_sha256,binary=True);final.read(PREFLIGHT,PREFLIGHT_SHA);final.finish()
            body=review_payload(inputs,proof,a.review,a.review_sha256,str(log),log_sha)
            digest=directory.publish_once('report.json',body)
            print(json.dumps(dict(status=body['status'],report=str(a.out/'report.json'),sha256=digest)),flush=True)
        except BaseException as error:
            directory.publish_once('FAILED.json',dict(error=repr(error),no_automatic_retry=True))
            raise

if __name__=='__main__':main()

