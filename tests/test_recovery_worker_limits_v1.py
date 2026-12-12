"""Pure fake resource/process/clock tests: NO real setrlimit/process/signal."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import recovery_worker_limits_v1 as L


class Resource:
    RLIMIT_CPU = 0
    RLIM_INFINITY = -1
    def __init__(self, limits=(-1, -1)):
        self.limits = limits
        self.calls = []
    def getrlimit(self, kind):
        assert kind == 0
        return self.limits
    def setrlimit(self, kind, limits):
        self.calls.append((kind, limits)); self.limits = limits


def cpu(api, **kwargs):
    defaults = dict(expected_parent_pid=41, root='/repo', resource_api=api,
        os_api=SimpleNamespace(getpid=lambda: 42, getppid=lambda: 41),
        argv=['/repo/scripts/'+L.WORKER], modules={})
    defaults.update(kwargs)
    return L.install_cpu_limit(7200, **defaults)


def test_worker_cpu_hard_equal_soft_and_readback():
    api = Resource(); result = cpu(api)
    assert api.calls == [(0, (7200, 7200))]
    assert result['lifetime_process_CPU'] and not result['descendant_CPU_included']
    assert not result['source_recovery_authorized'] and not result['wall_enforced']


@pytest.mark.parametrize('limits', [(100, -1), (-1, 100), (100, 100)])
def test_never_raises_stricter_existing_limit(limits):
    api = Resource(limits)
    with pytest.raises(ValueError, match='stricter'): cpu(api)
    assert not api.calls


@pytest.mark.parametrize('kwargs', [dict(expected_parent_pid=99),
    dict(argv=['/repo/scripts/train_connected_learning_live_v30.py']),
    dict(modules={'torch': None}), dict(modules={'rf_knots.actions': None}),
    dict(root='relative')])
def test_bootstrap_scope_refused_before_limit(kwargs):
    api = Resource()
    with pytest.raises(ValueError): cpu(api, **kwargs)
    assert not api.calls


@pytest.mark.parametrize('budget', [0, -1, 14401, True, 1.5, float('inf')])
def test_invalid_cpu_budget(budget):
    api = Resource()
    with pytest.raises(ValueError):
        L.install_cpu_limit(budget, expected_parent_pid=41, root='/repo', resource_api=api)
    assert not api.calls


def test_cpu_readback_failure_is_not_success():
    class Broken(Resource):
        def setrlimit(self, kind, limits): self.calls.append((kind, limits))
    with pytest.raises(ValueError, match='readback'): cpu(Broken())


@pytest.fixture
def fake(tmp_path, monkeypatch):
    import v33_owned_process_v1 as O
    clock = SimpleNamespace(now=10., wall=1000.)
    child = SimpleNamespace(pid=42, code=None)
    child.poll = lambda: child.code
    class Owned:
        def __init__(self):
            self.parent=41; self.cwd=str(tmp_path); self.started=999.
            self.command=['/python','-u',str(tmp_path/'scripts'/L.WORKER)]
            self.process=SimpleNamespace(pid=42, kill=self.kill)
            self.kills=0; self.verifies=0; self.failure=None
        def identity(self): return dict(pid=self.process.pid, started=self.started, command_sha256='fake')
        def verify(self):
            self.verifies+=1
            if self.failure: raise self.failure
        def kill(self): self.kills+=1
    monkeypatch.setattr(O, 'OwnedProcess', Owned)
    monkeypatch.setattr(L.os, 'getpid', lambda: 41)
    owned=Owned()
    def sleep(seconds): clock.now += seconds
    def construct(**kwargs):
        options=dict(root=tmp_path, wall_seconds=5, launched_monotonic=9.,
                     monotonic=lambda:clock.now, wall_clock=lambda:clock.wall, sleep=sleep)
        options.update(kwargs)
        return L.OwnedWorkerWallWatchdog(owned,child,**options)
    return owned, child, clock, construct


def test_only_owned_direct_child_samecwd_command(fake):
    owned, child, _, make=fake
    owned.parent=999
    with pytest.raises(ValueError, match='direct child'): make()
    owned.parent=41; child.pid=99
    with pytest.raises(ValueError, match='direct child'): make()
    child.pid=42; owned.command[-1]='/repo/scripts/train_connected_learning_live_v30.py'
    with pytest.raises(ValueError, match='dedicated'): make()
    assert owned.kills==0


def test_running_then_exact_deadline_kills_only_retained_process_once(fake):
    owned,child,clock,make=fake; watch=make()
    assert watch.check()['status']=='CHILD_RUNNING'
    clock.now=14.
    assert watch.check()['status']=='WALL_TERMINATION_REQUESTED' and owned.kills==1
    assert watch.check()['exit_code'] is None and owned.kills==1
    child.code=-9
    result=watch.check()
    assert result['exit_code']==-9 and result['wall_limit_reached']
    assert result['status']=='CHILD_REAPED_AFTER_WALL_LIMIT'
    with pytest.raises(ValueError,match='closed'): watch.check()


@pytest.mark.parametrize('code',[0,7,-9])
def test_actual_child_exit_preserved_without_signalling(fake,code):
    owned,child,_,make=fake; watch=make();child.code=code
    assert watch.check()['exit_code']==code
    assert not owned.kills


def test_late_parent_poll_does_not_prove_child_exited_before_deadline(fake):
    owned,child,clock,make=fake; watch=make()
    clock.now=20.; child.code=0
    result=watch.check()
    assert result['status']=='CHILD_REAPED_AT_OR_AFTER_DEADLINE'
    assert result['wall_limit_reached'] and not result['termination_requested']
    assert result['exit_code']==0 and not owned.kills


def test_deadline_crossed_during_poll_cannot_backdate_exit(fake):
    owned,child,clock,make=fake; watch=make(); clock.now=13.9
    def delayed_poll(): clock.now=14.1; return 0
    child.poll=delayed_poll
    result=watch.check()
    assert result['wall_limit_reached'] and not result['termination_requested']
    assert not owned.kills


def test_deadline_crossed_during_identity_verification_kills_this_check(fake):
    owned,child,clock,make=fake; watch=make(); clock.now=13.9
    original=owned.verify
    def delayed_verify(): original(); clock.now=14.1
    owned.verify=delayed_verify
    assert watch.check()['wall_limit_reached'] and owned.kills==1


def test_late_attachment_cannot_reset_birth_age(fake):
    owned,child,clock,make=fake
    owned.started=990.  # Already ten wall seconds old, despite fresh launch claim.
    watch=make(launched_monotonic=10.)
    assert watch.deadline==5.
    assert watch.check()['wall_limit_reached'] and owned.kills==1


def test_previously_reaped_handle_cannot_attach_to_reused_pid(fake):
    owned, child, _, make = fake
    child.code = 0
    with pytest.raises(ValueError, match='already reaped'): make()
    assert owned.kills == 0


def test_identity_failure_never_signals_or_retries(fake):
    owned,_,clock,make=fake;watch=make();clock.now=20.
    owned.failure=ValueError('PID reuse')
    with pytest.raises(ValueError,match='PID reuse'):watch.check()
    owned.failure=None
    with pytest.raises(ValueError,match='closed'):watch.check()
    assert owned.kills==0


def test_monotonic_regression_refuses_no_signal(fake):
    owned,_,clock,make=fake;watch=make();clock.now=9.
    with pytest.raises(ValueError,match='regressed'):watch.check()
    assert owned.kills==0


def test_birth_or_future_launch_refuses(fake):
    owned,_,_,make=fake
    with pytest.raises(ValueError,match='clock'):make(launched_monotonic=11.)
    owned.started=1001.
    with pytest.raises(ValueError,match='clock'):make()
    assert owned.kills==0


def test_stalled_worker_wait_has_bounded_reap_timeout(fake):
    owned,_,clock,make=fake;watch=make();clock.now=14.
    with pytest.raises(TimeoutError,match='not reaped'):watch.wait(poll_seconds=.1,reap_seconds=.2)
    assert owned.kills==1 and watch.closed and clock.now < 15.


def test_kill_error_poisoned_and_not_retried(fake):
    owned,_,clock,make=fake;watch=make();clock.now=14.
    def refused(): raise PermissionError('fake kill refused')
    owned.process.kill=refused
    with pytest.raises(PermissionError):watch.check()
    assert watch.closed and watch.termination_requested
    with pytest.raises(ValueError,match='closed'):watch.check()
