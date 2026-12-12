"""One prospective offline integration proof; no live stop/launch/REF/origin."""
import argparse
from pathlib import Path
import subprocess
import sys


TESTS = ['tests/test_v33_integration_v1.py', 'tests/test_v33_cutover_adapter_v1.py',
    'tests/test_v33_cutover_artifacts_v1.py', 'tests/test_v33_cutover_transaction_v1.py',
    'tests/test_cutover_safety_v33.py', 'tests/test_paired_learning_cd_gate_v1.py',
    'tests/test_rollout_preferences_v33.py', 'tests/test_rollout_ownership_v33.py']
NEW_FILES = ['scripts/v33_owned_process_v1.py', 'tests/test_v33_owned_process_v1.py',
    'scripts/v33_release_contract_v1.py', 'scripts/train_connected_learning_live_v33a.py',
    'scripts/smoke_connected_v33_round_v1.py', 'scripts/connected_learning_supervisor_v33.py',
    'scripts/check_connected_runtime_v33.py', 'scripts/v33_cutover_adapter_v1.py',
    'scripts/execute_v33_cutover_v1.py', 'scripts/prepare_v33_integration_v1.py',
    'scripts/v33_cutover_transaction_v1.py', 'scripts/v33_cutover_artifacts_v1.py',
    'scripts/v33_risk_acceptance_v1.py', 'artifacts/connected-learning-live-v33-protocol.json']


def main():
    from v33_cutover_artifacts_v1 import MetadataDirectory
    from v33_cutover_adapter_v1 import sha, read, REF, pin_checks
    from v33_release_contract_v1 import accepted_risk
    from v33_cutover_transaction_v1 import REQUIRED_COMPONENTS
    from smoke_connected_v33_round_v1 import run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    pin_checks()
    args.out.mkdir(parents=True, exist_ok=False)
    with MetadataDirectory(args.out.resolve()) as directory:
        directory.publish_once('STARTED.json', dict(schema='v33-integration-preflight-v1',
            no_live_writes=True, no_automatic_retry=True))
        for label, paths in [('tests', TESTS), ('process-tests', ['tests/test_v33_owned_process_v1.py'])]:
            command = [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', *paths]
            with (args.out/(label+'.log')).open('x') as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=300)
            directory.publish_once(label+'.json', dict(command=command, exit_code=result.returncode,
                output_sha256=sha(args.out/(label+'.log'))))
            if result.returncode != 0:
                raise ValueError('integration tests failed; preserve, no stop')
        # Snapshot selected by current authoritative durable pointer, never by
        # NLL/search scores. Not the eventual native cutover parent or teacher.
        ref = read(REF);s = read(ref['spec']);out = Path(ref['out'])
        if sha(ref['spec']) != ref['spec_sha256']:
            raise ValueError('authoritative source spec changed')
        manifest = read(out/'manifest.json');entry = manifest['checkpoints'][-1]
        checkpoint = out/entry['file']
        registry = dict(rollout_ownership_registry='artifacts/rollout-ownership-v33-staged-001/registry.json',
            rollout_ownership_registry_sha256='d551d402386f261332f03f07cd11094d8b0ad101d7f45eae1c05b3262652bfbd')
        s.update(parent=str(checkpoint), parent_sha256=entry['sha256'], parent_step=entry['step'],
                 rollout_teacher=str(checkpoint), rollout_teacher_sha256=entry['sha256'], **registry)
        directory.publish_once('CPU-settings.json', s)
        report = run(s)
        directory.publish_once('CPU-report.json', report)
        files = [*NEW_FILES, *TESTS, 'scripts/connected_learning_supervisor_v30.py',
                 'scripts/train_connected_learning_live_v33.py',
                 str(args.out/'CPU-report.json'), str(args.out/'CPU-settings.json'),
                 str(args.out/'tests.json'), str(args.out/'process-tests.json')]
        inputs = {path: sha(path) for path in files}
        inputs.update(report['inputs']);inputs.update(accepted_risk()[1])
        directory.publish_once('report.json', dict(status='passed_v33_integration_preflight_NOT_NATIVE',
            tests_exit_code=0, process_tests_exit_code=0, components=sorted(REQUIRED_COMPONENTS),
            CPU_technical_status=report['status'], registry_settings=registry, inputs=inputs,
            formula_changed=False, weights_exported=False, native_launched=False,
            live_STOP_written=False, D_origin_initialized=False))
        print(dict(status='passed_v33_integration_preflight_NOT_NATIVE',
                   report=str(args.out/'report.json'), sha256=sha(args.out/'report.json')))


if __name__ == '__main__':
    main()
