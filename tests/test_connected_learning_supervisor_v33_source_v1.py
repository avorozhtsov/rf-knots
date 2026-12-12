import ast
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import json

import pytest

import connected_learning_supervisor_v33_source_v1 as wrapper


def test_install_binds_all_native_functions_to_new_loop(monkeypatch):
    original_configure=object()
    loop=SimpleNamespace(configure=original_configure,ORIGINAL_SOURCE_CONFIGURE=original_configure)
    native=SimpleNamespace()
    calls=[]
    native.install=lambda fields:calls.append(fields)
    monkeypatch.setitem(sys.modules,'connected_learning_source_loop_v33_v1',loop)
    monkeypatch.setitem(sys.modules,'connected_learning_supervisor_v33',native)
    result=wrapper.install({'teacher':'latest'})
    assert result is native and native.loop is loop
    assert native.ORIGINAL_CONFIGURE is original_configure
    assert calls == [{'teacher':'latest'}]
    loop.configure=object()  # native.install patched the active configure slot.
    wrapper.install({'teacher':'same'})
    assert native.ORIGINAL_CONFIGURE is original_configure


def test_loop_only_reviewed_source_seams_differ():
    """The numerical/handoff engine is not rewritten along with source binding."""
    old=ast.parse(Path('scripts/connected_learning_supervisor_v30.py').read_text())
    new=ast.parse(Path('scripts/connected_learning_source_loop_v33_v1.py').read_text())
    old_functions={n.name:ast.dump(n,include_attributes=False) for n in old.body
                   if isinstance(n,ast.FunctionDef)}
    new_functions={n.name:ast.dump(n,include_attributes=False) for n in new.body
                   if isinstance(n,ast.FunctionDef)}
    assert new_functions.keys() == old_functions.keys() | {
        'validate_source_binding','collection_may_start','handoff_may_start',
        'source_resource_sample','source_exit_ok'}
    for name in old_functions.keys()-{'main','spawn'}:
        assert old_functions[name] == new_functions[name], name
    source=Path('scripts/connected_learning_source_loop_v33_v1.py').read_text()
    assert "collector=spawn(['scripts/collect_connected_learning_v30.py'" not in source
    assert "RANDOM=Path('artifacts/random-TRAIN-stream-v33')" in source
    assert "ROOT=Path('artifacts/connected-learning-live-v33')" in source
    assert "INITIAL_RANDOM=Path('artifacts/random-TRAIN-stream-v33/READY.json')" in source
    assert "--binding-sha256" in source
    assert 'validate_source_binding()' in source


def test_running_collector_blocks_handoff_without_weakening_ref(monkeypatch):
    import connected_learning_source_loop_v33_v1 as loop
    child=object()
    assert not loop.handoff_may_start(True,3601,8,20,child,None)
    assert not loop.collection_may_start(3601,8,20,None,False)
    # Full worker completion releases the same original hourly handoff.
    assert loop.handoff_may_start(True,3601,8,20,None,None)
    assert not loop.handoff_may_start(True,3601,8,20,None,child)
    # New ordinary round may collect again only after its REF/state publication.
    assert loop.collection_may_start(30,0,0,None,False)
    assert not loop.collection_may_start(30,0,0,None,True)
    assert not loop.collection_may_start(30,0,0,None,False,child)
    source=Path('scripts/connected_learning_source_loop_v33_v1.py').read_text()
    assert 'panel_ready and verified and collection_may_start' in source
    assert 'panel_ready and collector is None and main_intake is None' in source


def test_rss_limit_signals_only_retained_source_child(tmp_path,monkeypatch):
    import connected_learning_source_loop_v33_v1 as loop
    monkeypatch.setattr(loop,'ROOT',tmp_path)
    owned=Mock();owned.identity.return_value=dict(pid=4242,started=1,command_sha256='a'*64)
    owned.process.memory_info.return_value=SimpleNamespace(rss=8*2**30+1)
    child=Mock(pid=4242);child.poll.return_value=None
    monkeypatch.setattr(loop,'SOURCE_CHILDREN',{4242:dict(owned=owned,first_batch=1621)})
    loop.source_resource_sample(child)
    assert owned.verify.call_count==2
    owned.process.kill.assert_called_once_with()
    child.wait.assert_called_once_with(timeout=10)
    receipt=json.loads((tmp_path/'source-resource-4242.json').read_text())
    assert receipt['identity']['pid']==4242 and receipt['no_automatic_retry'] is True


def test_identity_refusal_never_kills_source(tmp_path,monkeypatch):
    import connected_learning_source_loop_v33_v1 as loop
    monkeypatch.setattr(loop,'ROOT',tmp_path)
    owned=Mock();owned.verify.side_effect=ValueError('PID identity changed')
    child=Mock(pid=4242);child.poll.return_value=None
    monkeypatch.setattr(loop,'SOURCE_CHILDREN',{4242:dict(owned=owned,first_batch=1621)})
    with pytest.raises(ValueError,match='identity'):loop.source_resource_sample(child)
    owned.process.kill.assert_not_called()
    assert list(tmp_path.iterdir())==[]


def test_actual_exit_race_not_a_pid_absence_success(monkeypatch):
    import connected_learning_source_loop_v33_v1 as loop
    import psutil
    owned=Mock();owned.verify.side_effect=psutil.NoSuchProcess(4242)
    child=Mock(pid=4242);child.poll.side_effect=[None,0]
    monkeypatch.setattr(loop,'SOURCE_CHILDREN',{4242:dict(owned=owned,first_batch=1621)})
    loop.source_resource_sample(child)
    owned.process.kill.assert_not_called()


@pytest.mark.parametrize('code,receipt_present,expected',[(0,True,True),(0,False,False),(-14,False,False)])
def test_parent_reaped_completion_receipt(tmp_path,monkeypatch,code,receipt_present,expected):
    import connected_learning_source_loop_v33_v1 as loop
    monkeypatch.setattr(loop,'ROOT',tmp_path)
    stream=tmp_path/'stream';stream.mkdir()
    monkeypatch.setattr(loop,'RANDOM',stream)
    (stream/'manifest.json').write_text(json.dumps(dict(status='ready_for_next_batch',next_batch=1625)))
    if receipt_present:
        control=stream/'control-001621';control.mkdir()
        (control/'COMPLETED.json').write_text(json.dumps(dict(status='COMPLETED_V33_SOURCE_WINDOW',
            first_batch=1621,last_batch=1624)))
    child=SimpleNamespace(pid=4242,returncode=code)
    monkeypatch.setattr(loop,'SOURCE_CHILDREN',{4242:dict(owned=None,first_batch=1621)})
    assert loop.source_exit_ok(child) is expected
    parent=json.loads((tmp_path/'source-exit-001621.json').read_text())
    assert parent['actual_exit_code']==code and parent['no_automatic_retry'] is True
    assert loop.SOURCE_CHILDREN=={}
