from pathlib import Path
from unittest.mock import Mock

import pytest


def adapter():
    import v33_cutover_adapter_v1 as module
    return module, object.__new__(module.Adapter)


def test_missing_or_changed_preflight_refuses_before_process_discovery(monkeypatch, tmp_path):
    module, _ = adapter()
    monkeypatch.setattr(module, 'REPO', Path.cwd().resolve())
    monkeypatch.setattr(module, 'sha', lambda _: 'b'*64)
    with pytest.raises(ValueError, match='preflight identity'):
        module.Adapter(tmp_path/'absent', 'a'*64)


def test_existing_one_shot_transaction_never_reclaimed(monkeypatch, tmp_path):
    module, obj = adapter()
    monkeypatch.setattr(module, 'TRANSACTION', tmp_path)
    with pytest.raises(ValueError, match='already exists'):
        with obj.exclusive_transaction():
            raise AssertionError('must not get here')


def test_actual_source_exit_failure_never_reaches_learner_stop(monkeypatch, tmp_path):
    module, obj = adapter()
    before = dict(next_task=32, shards=[{'file': 'one'}], batches={'0': {'actor': 'frozen'}})
    after = {**before, 'status': 'requested_or_storage_stop'}
    def read(path):
        if str(path).endswith('STOP_REQUEST'):
            return dict(reason=module.REASON)
        return before if not marker.called else after
    marker = Mock()
    monkeypatch.setattr(module, 'read', read)
    monkeypatch.setattr(module, 'publish', marker)
    witness = Mock();witness.wait.return_value = dict(exit_code=7)
    obj.exits = {'MAIN': witness}
    with pytest.raises(ValueError, match='MAIN partial'):
        obj.stop_MAIN_preserving_cursor()
    assert marker.call_count == 1
    assert str(marker.call_args.args[0]).endswith('continuous-train-mcts-v2/STOP_REQUEST')


@pytest.mark.parametrize('change', [
    {'next_task': 0}, {'shards': []}, {'batches': {'0': {'actor': 'different'}}},
    {'status': 'failed'},
])
def test_source_regression_or_actor_change_refused(monkeypatch, change):
    module, obj = adapter()
    before = dict(next_task=32, shards=[{'file': 'one'}], batches={'0': {'actor': 'frozen'}})
    after = dict(before, status='requested_or_storage_stop');after.update(change)
    calls = []
    def read(path):
        if str(path).endswith('STOP_REQUEST'):
            return dict(reason=module.REASON)
        return before if not calls else after
    monkeypatch.setattr(module, 'read', read)
    monkeypatch.setattr(module, 'publish', lambda *a: calls.append(a))
    witness = Mock();witness.wait.return_value = dict(exit_code=0)
    obj.exits = {'MAIN': witness}
    with pytest.raises(ValueError, match='MAIN partial'):
        obj.stop_MAIN_preserving_cursor()


def test_root_stop_always_precedes_leaf(monkeypatch):
    module, obj = adapter()
    obj.ref = {'out': 'artifacts/test-only-leaf'}
    calls = []
    monkeypatch.setattr(module, 'publish', lambda path, body: calls.append(path))
    obj.request_root_then_learner_full_stop()
    assert calls == [module.OLD/'STOP_REQUEST', Path(obj.ref['out'])/'STOP_REQUEST']


@pytest.mark.parametrize('code', [1, -9])
def test_supervisor_exit_not_inferred_zero(monkeypatch, code):
    _, obj = adapter()
    witness = Mock();witness.wait.return_value = dict(exit_code=code)
    obj.exits = {'owner': witness}
    with pytest.raises(ValueError, match='supervisor'):
        obj.wait_owner_clean_exit({})


def test_no_thaw_of_reused_identity():
    _, obj = adapter()
    owned = Mock();owned.identity.return_value = dict(pid=42, started=1, command_sha256='a'*64)
    obj.original_owner = owned
    with pytest.raises(ValueError, match='different owner'):
        obj.resume_same_owner(dict(pid=42, started=2, command_sha256='a'*64))
    owned.thaw.assert_not_called()


def test_launch_headroom_does_not_use_runtime12(monkeypatch):
    module, _ = adapter()
    usage = Mock();usage.free = 15*1024**3
    monkeypatch.setattr(module.shutil, 'disk_usage', lambda _: usage)
    with pytest.raises(ValueError, match='16GiB'):
        module.launch_headroom()


def test_component_booleans_do_not_replace_real_preflight(monkeypatch):
    module, obj = adapter()
    obj.preflight_path = 'test-only';obj.preflight_sha = 'a'*64
    obj.preflight = dict(status='passed_v33_integration_preflight_NOT_NATIVE',
        tests_exit_code=0, process_tests_exit_code=1, components=[], formula_changed=False,
        CPU_technical_status='passed_v33_round_CPU_technical')
    monkeypatch.setattr(module, 'sha', lambda _: 'a'*64)
    with pytest.raises(ValueError, match='offline integration'):
        obj.verify_components({'components': {'fake': {'verified': True}}})
