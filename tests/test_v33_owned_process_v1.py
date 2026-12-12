import os
import select
import subprocess
import sys

import pytest

from v33_owned_process_v1 import ExitWitness, OwnedProcess

pytestmark = pytest.mark.skipif(not hasattr(select, 'kqueue'), reason='macOS kqueue proof')


@pytest.fixture
def child(tmp_path):
    command = [sys.executable, '-c', 'import sys;sys.exit(int(sys.stdin.readline()))']
    p = subprocess.Popen(command, cwd=tmp_path, stdin=subprocess.PIPE, text=True)
    owned = OwnedProcess(p.pid, cwd=tmp_path, command=command)
    try:
        yield p, owned
    finally:
        if owned.held:
            owned.thaw()
        if p.poll() is None:
            p.stdin.write('0\n');p.stdin.flush()
        p.wait(timeout=10)


def test_real_hold_thaw_only_owned_child(child):
    p, owned = child
    assert owned.hold() == 'stopped'
    with pytest.raises(ValueError):
        owned.hold()
    owned.thaw()
    with pytest.raises(ValueError):
        owned.thaw()
    assert p.poll() is None


@pytest.mark.parametrize('code', [0, 7])
def test_actual_exit_status_not_presence(child, code):
    p, owned = child
    with ExitWitness(owned) as witness:
        p.stdin.write(str(code)+'\n');p.stdin.flush()
        assert witness.wait(5)['exit_code'] == code
    assert p.wait(timeout=5) == code


def test_timeout_does_not_kill_or_stop(child):
    p, owned = child
    with ExitWitness(owned) as witness:
        with pytest.raises(TimeoutError):
            witness.wait(.02)
    assert p.poll() is None
    assert not owned.held


def test_changed_identity_refuses_before_signal(child):
    p, owned = child
    owned.started += 1
    with pytest.raises(ValueError):
        owned.hold()
    assert not owned.held
    assert p.poll() is None


def test_nonchild_exit_proof(tmp_path):
    # Disposable holder owns the child, matching old supervisor -> MAIN layout.
    # Holder remains alive, unreaping its zombie until this test requests exit.
    source = ('import subprocess,sys;'
              'p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(1);raise SystemExit(9)"]);'
              'print(p.pid,flush=True);sys.stdin.readline();p.wait()')
    command = [sys.executable, '-c', source]
    holder = subprocess.Popen(command, cwd=tmp_path, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True)
    try:
        pid = int(holder.stdout.readline())
        child_command = [sys.executable, '-c', 'import time;time.sleep(1);raise SystemExit(9)']
        owned = OwnedProcess(pid, cwd=tmp_path, command=child_command)
        with ExitWitness(owned) as witness:
            assert witness.wait(5)['exit_code'] == 9
    finally:
        holder.stdin.write('\n');holder.stdin.flush();holder.wait(timeout=10)


def test_self_refused(tmp_path):
    with pytest.raises(ValueError):
        OwnedProcess(os.getpid(), cwd=tmp_path, command=[])
