"""File-backed V33 technical release validation; separate accepted risk evidence."""
from pathlib import Path
import v33_risk_acceptance_v1 as risk

RISK = Path('artifacts/v33-human-risk-acceptance-v1/receipt.json')
RISK_SHA = '20f209e52a70ffb66f25fd886500f7e2dfa7ae3d1c92049c77c8a6efad12e793'
CPU = Path('artifacts/rollout-preferences-v33-staged-cpu-004/report.json')
LONG = Path('artifacts/assessment-v33-long-cpu-v1/report.json')


def accepted_risk():
    from build_mcts_training_supervision import sha
    from run_continuous_train_mcts_v1 import read
    expected = {str(RISK): RISK_SHA, str(CPU): risk.CPU004_SHA,
                str(LONG): risk.LONG_SHA, risk.AUTHORITY_PATH: risk.AUTHORITY_SHA,
                **risk.FORMULA_PINS}
    for path, digest in expected.items():
        if sha(Path(path)) != digest:
            raise ValueError('risk/formula evidence changed: '+path)
    return risk.validate(read(RISK), read(CPU), expected), expected


def validate(settings):
    from build_mcts_training_supervision import sha
    from run_continuous_train_mcts_v1 import read
    from paired_learning_cd_gate_v1 import ORIGIN, C_SHA, C_ANALYSIS_SHA
    if settings.get('version') != 'connected-v33':
        raise ValueError('released connected-v33 settings required')
    _, expected = accepted_risk()
    release_path = Path(settings['rollout_release'])
    if sha(release_path) != settings['rollout_release_sha256']:
        raise ValueError('technical release SHA changed')
    release = read(release_path)
    if (release.get('status') != 'passed_v33_cutover_preflight'
            or release.get('human_risk_receipt_sha256') != RISK_SHA
            or release.get('historical_retention_canary_passed') is not False
            or release.get('accepted_preference_regression_risk') is not True
            or release.get('technical_preflight_passed') is not True):
        raise ValueError('technical approval and accepted retention risk are distinct')
    for path, digest in expected.items():
        if release['inputs'].get(path) != digest:
            raise ValueError('release missing exact authority/formula evidence: '+path)
    for path, digest in release['inputs'].items():
        if sha(Path(path)) != digest:
            raise ValueError('release input changed: '+path)
    for key in ['rollout_teacher', 'rollout_teacher_sha256', 'D_origin',
                'D_origin_sha256', 'rollout_ownership_registry',
                'rollout_ownership_registry_sha256']:
        if release[key] != settings[key]:
            raise ValueError('released origin/teacher/registry differs')
    if settings['D_origin'] != str(ORIGIN) or sha(ORIGIN) != settings['D_origin_sha256']:
        raise ValueError('actual D origin absent/changed')
    origin = read(ORIGIN)
    parent = origin['parent']
    if (origin['schema'] != 'rf-knots-C-D-cutover-origin-v1'
            or origin['original_balance_origin'] != 1645639
            or settings['balance_origin_step'] != 1645639
            or settings['sampler_origin_step'] != 351232
            or parent['checkpoint'] != settings['rollout_teacher']
            or parent['checkpoint_sha256'] != settings['rollout_teacher_sha256']
            or sha(Path(parent['checkpoint'])) != parent['checkpoint_sha256']
            or settings['parent_step'] < parent['step']):
        raise ValueError('teacher rollback or history/origin reset')
    if (origin['baseline_C']['checkpoint_sha256'] != C_SHA
            or release['immutable_C_analysis_sha256'] != C_ANALYSIS_SHA):
        raise ValueError('immutable C comparator changed')
    # Every round has its OWN passed technical CPU proof from its actual parent
    # and the same concrete banks. Historical CPU004 is NOT this new proof.
    cpu_path = Path(settings['cpu_report'])
    if sha(cpu_path) != settings['cpu_report_sha256']:
        raise ValueError('round CPU report changed')
    cpu = read(cpu_path)
    if (cpu.get('status') != 'passed_v33_round_CPU_technical'
            or cpu.get('updates') != 6 or cpu.get('AdamW_states') != 71
            or cpu.get('source_sha256') != settings['parent_sha256']
            or cpu.get('positive_bank_sha256') != settings['positive_bank_sha256']
            or cpu.get('random_positive_bank_sha256') != settings['random_positive_bank_sha256']
            or cpu.get('weights_saved') is not False
            or cpu.get('active_clock_modified') is not False):
        raise ValueError('missing actual-parent/bank CPU technical proof')
    for path, digest in cpu['inputs'].items():
        if sha(Path(path)) != digest:
            raise ValueError('round CPU input changed: '+path)
    if len(cpu['results']) != 6:
        raise ValueError('incomplete CPU proof')
    from balanced_rollout_preferences_v33 import numerical_gate
    for metrics in cpu['results']:
        numerical_gate(metrics)
    if sorted(m['positive_sampling_source'] for m in cpu['results']) != ['random']*3+['retained']*3:
        raise ValueError('CPU proof lacks both balanced sources')
    return release, origin
