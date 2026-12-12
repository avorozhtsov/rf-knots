"""Explicit metadata-only protocol freeze; NEVER launch/collect/replay/train.

Human2026-11-03 requested repair and launch. Fixed four future windows, original
search/generator/gates,7200 total CPU/14400 wall, stop first failure. Preparing
this record is not live source installation or V33 commissioning permission.
"""
import hashlib
import json
from pathlib import Path

CONTROLLER = {
 'scripts/recovery_collector_controller_v1.py':'98353ba1d1779b2a90e7d888c4d5044b9ce66b3be31032777d0a3d3fc4cf706a',
 'tests/test_recovery_collector_controller_v1.py':'b008cedcabadc32612199403b6a015f1aa11c4f2d99da1c37de9810ca9f74bf4',
}


def prepare(root, *, ref_sha, spec, spec_sha, own_sha, own_test_sha):
    from recovery_collector_controller_v1 import FIXED, check_review, limits, ATTEMPT
    from recovery_collector_worker_v1 import DEPENDENCIES
    from recovery_source_binding_v1 import DEPENDENCIES as BINDING_FILES, repository_pins
    from v33_phase_evidence_v3 import ReadSet, require
    from v33_cutover_artifacts_v1 import MetadataDirectory
    root=Path(root)
    reads=ReadSet(root)
    own='scripts/prepare_recovery_collector_protocol_v1.py'
    reads.read(own,own_sha,binary=True)
    own_test='tests/test_prepare_recovery_collector_protocol_v1.py'
    reads.read(own_test,own_test_sha,binary=True)
    ref=reads.read('artifacts/continuous-r2-current-training.json',ref_sha)['body']
    require(ref['spec']==spec and ref['spec_sha256']==spec_sha,'explicit current REF/spec differs')
    reads.read(spec,spec_sha)
    require(reads.absent(ATTEMPT) and reads.absent('artifacts/random-TRAIN-recovery-v1-staged')
            and reads.absent('artifacts/random-TRAIN-recovery-control-controller-v1'), 'no existing attempt/source/control allowed')
    preflight=reads.read('artifacts/v33-integration-preflight-v1/report.json',
        '6e20ba28832ccf8fd18c31d47477ba5d68121ffada87be663ba7b66db6ab7b26')['body']
    require(len(preflight['inputs'])==143,'original preflight coverage differs')
    # Historical report contains absolute/relative aliases for the same bytes.
    # Canonicalization must merge equal aliases, not pretend143 unique paths.
    old=repository_pins(root,preflight['inputs'])
    reads.pins(old)
    pins={**old,**FIXED,**DEPENDENCIES,**CONTROLLER,own:own_sha,own_test:own_test_sha}
    for name in [*BINDING_FILES,'scripts/recovery_collection_context_v1.py',
        'tests/test_recovery_collection_context_v1.py','scripts/v33_owned_process_v1.py',
        'tests/test_v33_owned_process_v1.py']:
        actual=reads.read(name,binary=True)['sha256']
        require(name not in pins or pins[name]==actual,'conflicting reviewed source bytes')
        pins[name]=actual
    for envelope in ['artifacts/compact-storage-v31/runtime-pins.json',
                     'artifacts/compact-storage-v31/runtime-v31a-pins.json']:
        value=reads.read(envelope);body=value['body'];pins[envelope]=value['sha256']
        for name,digest in body['files'].items():
            require(name not in pins or pins[name]==digest,'reader code pin conflict')
            pins[name]=digest
    pins=repository_pins(root,pins)
    reads.pins(pins)
    args=dict(namespace='artifacts/random-TRAIN-recovery-v1-staged',spec=spec,spec_sha=spec_sha,
        ref_sha=ref_sha,registry='artifacts/rollout-ownership-v33-staged-001/registry.json',
        registry_sha='d551d402386f261332f03f07cd11094d8b0ad101d7f45eae1c05b3262652bfbd',
        windows=4,total_cpu=7200,total_wall=14400)
    plan=dict(schema='bounded-recovery-controller-protocol-v1',arguments=args,
        controller_cpu=296,worker_cpu=6900,max_worker_rss_bytes=8*2**30,
        reviewed_inputs=pins,no_automatic_retry=True,
        human_authority='2026-11-03: fix failures immediately; fix everything and launch corrected version',
        source_installation_authorized=False,native_launch_authorized=False,
        search_version='verified_reduction_search_v28',prefix_aware_enabled=False,
        first_failure_stop=True,failed_1601_1604_salvage=False)
    limits(plan);check_review(root,plan);reads.finish()
    destination=root/'artifacts/random-TRAIN-recovery-protocol-v1'
    destination.mkdir(mode=0o700)
    with MetadataDirectory(destination) as d:
        digest=d.publish_once('PLAN.json',plan)
    return dict(status='PREPARED_ONE_SHOT_COLLECTION_NOT_LIVE_RECOVERY',
                plan=str(destination/'PLAN.json'),sha256=digest,reviewed_input_count=len(pins))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('ref-sha','spec','spec-sha','own-sha','own-test-sha'):p.add_argument('--'+flag,required=True)
    a=p.parse_args()
    print(json.dumps(prepare(Path.cwd().resolve(),ref_sha=a.ref_sha,spec=a.spec,spec_sha=a.spec_sha,
                            own_sha=a.own_sha,own_test_sha=a.own_test_sha)))
