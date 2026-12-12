from pathlib import Path
from unittest.mock import Mock

import pytest


def test_guarded_entry_refuses_before_old_setup(monkeypatch):
    import train_connected_learning_live_v33a as trainer
    import run_continuous_train_mcts_v1 as io
    monkeypatch.setattr(io, 'read', lambda _: {'version': 'connected-v30'})
    old = Mock(side_effect=AssertionError('must not create model'))
    monkeypatch.setattr(trainer.staged, 'setup', old)
    with pytest.raises(ValueError, match='connected-v33'):
        trainer.setup(Path('not-a-real-spec'))
    old.assert_not_called()


def test_supervisor_missing_fields_refuses_before_live_configuration():
    import connected_learning_supervisor_v33 as supervisor
    supervisor.CUTOVER_FIELDS = None
    with pytest.raises(ValueError, match='cutover fields'):
        supervisor.configure(None, None)


def test_configure_carries_teacher_and_absolute_origins(monkeypatch):
    import connected_learning_supervisor_v33 as supervisor
    monkeypatch.setattr(supervisor, 'ORIGINAL_CONFIGURE', lambda a, b: {
        'version': 'connected-v30', 'balance_origin_step': 1645639,
        'sampler_origin_step': 351232, 'parent_step': 12345})
    monkeypatch.setattr(supervisor, 'CUTOVER_FIELDS', {'rollout_teacher': 'exact-cutover.pt'})
    s = supervisor.configure('a', 'b')
    assert s['version'] == 'connected-v33'
    assert s['parent_step'] == 12345
    assert s['balance_origin_step'] == 1645639
    assert s['sampler_origin_step'] == 351232
    assert s['rollout_teacher'] == 'exact-cutover.pt'


@pytest.mark.parametrize('change', [
    {'status': 'passed_CPU'}, {'human_risk_receipt_sha256': '0'*64},
    {'historical_retention_canary_passed': True},
    {'accepted_preference_regression_risk': False}, {'technical_preflight_passed': False},
])
def test_release_never_confuses_accepted_risk_with_pass(monkeypatch, change):
    import v33_release_contract_v1 as contract
    import run_continuous_train_mcts_v1 as io
    import build_mcts_training_supervision as hashing
    release = dict(status='passed_v33_cutover_preflight',
        human_risk_receipt_sha256=contract.RISK_SHA,
        historical_retention_canary_passed=False,
        accepted_preference_regression_risk=True, technical_preflight_passed=True)
    release.update(change)
    monkeypatch.setattr(contract, 'accepted_risk', lambda: ({}, {}))
    monkeypatch.setattr(hashing, 'sha', lambda _: 'a'*64)
    monkeypatch.setattr(io, 'read', lambda _: release)
    with pytest.raises(ValueError, match='distinct'):
        contract.validate(dict(version='connected-v33', rollout_release='release.json',
                               rollout_release_sha256='a'*64))


def test_native_failure_cannot_publish_REF_or_spawn_continuous(monkeypatch):
    import connected_learning_supervisor_v33 as supervisor
    settings = dict(out='unused-output', parent='unused-parent')
    monkeypatch.setattr(supervisor.loop, 'read', lambda _: settings)
    monkeypatch.setattr(supervisor, 'validate', lambda _: None)
    monkeypatch.setattr(supervisor.torch, 'load', lambda *a, **k: {})
    child = Mock();child.wait.return_value = 7
    spawn = Mock(return_value=child)
    monkeypatch.setattr(supervisor.loop, 'spawn', spawn)
    publish = Mock(side_effect=AssertionError('must not publish'))
    monkeypatch.setattr(supervisor.loop, 'atomic', publish)
    with pytest.raises(ValueError, match='commissioning failed'):
        supervisor.commission(Path('test-only'))
    assert spawn.call_count == 1
    publish.assert_not_called()


def test_missing_actual_D_origin_cannot_start_native(monkeypatch):
    import train_connected_learning_live_v33a as trainer
    import run_continuous_train_mcts_v1 as io
    monkeypatch.setattr(io, 'read', lambda _: {'version': 'connected-v33'})
    monkeypatch.setattr(trainer, 'validate', Mock(side_effect=ValueError('no actual D origin')))
    old = Mock()
    monkeypatch.setattr(trainer.staged, 'setup', old)
    with pytest.raises(ValueError, match='D origin'):
        trainer.setup(Path('unreleased'))
    old.assert_not_called()
