"""Limits for a FUTURE fresh disposable recovery worker; no CLI or launch.

Nothing happens on import. Worker CPU limit must be installed before RF/Torch
imports. Parent wall watchdog accepts only a retained, exact direct-child handle
for the specifically named recovery worker, never a PID or process group.
No live RF process is inspected or signalled by importing/testing this module.
Controller/PLAN/STARTED, disk checks and aggregate parent/descendant CPU accounting
are NOT implemented here. RLIMIT_CPU counts THIS process's lifetime CPU (threads
included), not wall time or a descendant tree. SIGKILL cannot write a receipt;
the future parent controller must preserve FAILED/partial evidence itself.
"""
import math
import os
from pathlib import Path
import sys
import time

WORKER = 'recovery_collector_worker_v1.py'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def bounded(value, maximum, name):
    require(type(value) is int and 0 < value <= maximum, 'bounded '+name+' required')
    return value


def worker_command(command, root):
    require(type(command) in (list, tuple) and all(type(x) is str for x in command),
            'explicit worker command required')
    scripts = [x for x in command[1:] if x.endswith('.py')]
    require(len(scripts) == 1 and Path(scripts[0]).is_absolute()
            and Path(scripts[0]) == root/'scripts'/WORKER,
            'only exact dedicated recovery worker command allowed')


def install_cpu_limit(cpu_seconds, *, expected_parent_pid, root, resource_api=None,
                      os_api=os, argv=None, modules=None):
    """Call inside fresh worker bootstrap BEFORE importing RF/Torch workloads.

    The limit is absolute lifetime CPU seconds, not an additional budget after
    installation. Existing stricter limits refuse; never raise an inherited cap.
    Injected APIs are solely for disposable pure tests, not production adapters.
    """
    budget = bounded(cpu_seconds, 14400, 'CPU seconds')
    require(type(expected_parent_pid) is int and expected_parent_pid > 1
            and os_api.getppid() == expected_parent_pid, 'worker parent identity differs')
    root = Path(root)
    require(root.is_absolute(), 'absolute repository root required')
    args = sys.argv if argv is None else argv
    require(args and Path(args[0]) == root/'scripts'/WORKER,
            'CPU limits only inside dedicated worker bootstrap')
    loaded = sys.modules if modules is None else modules
    require(not any(name == 'torch' or name.startswith('torch.')
                    or name == 'rf_knots' or name.startswith('rf_knots.') for name in loaded),
            'CPU limit must precede RF/Torch imports')
    if resource_api is None:
        import resource as resource_api
    soft, hard = resource_api.getrlimit(resource_api.RLIMIT_CPU)
    infinity = resource_api.RLIM_INFINITY
    require(all(v == infinity or (type(v) is int and v >= budget) for v in (soft, hard)),
            'existing stricter CPU limit cannot be raised')
    resource_api.setrlimit(resource_api.RLIMIT_CPU, (budget, budget))
    require(resource_api.getrlimit(resource_api.RLIMIT_CPU) == (budget, budget),
            'hard CPU limit readback differs')
    return dict(status='INSTALLED_PROCESS_CPU_LIMIT_NOT_RECOVERY',
                pid=os_api.getpid(), parent_pid=expected_parent_pid,
                soft_cpu_seconds=budget, hard_cpu_seconds=budget,
                lifetime_process_CPU=True, descendant_CPU_included=False,
                wall_enforced=False, source_recovery_authorized=False)


class OwnedWorkerWallWatchdog:
    """Parent-side active wall bound for ONE retained direct disposable child.

    check()/wait() must run in an independently scheduled parent; this object
    does not start a thread/service. launched_monotonic must be captured BEFORE
    Popen. Actual process birth age also prevents late attachment resetting the
    wall budget. Retained psutil kill rechecks PID reuse; no killpg/signals by PID.
    Absence, identity refusal or an un-reaped child NEVER means successful exit.
    """
    def __init__(self, owned, child, *, root, wall_seconds, launched_monotonic,
                 monotonic=time.monotonic, wall_clock=time.time, sleep=time.sleep):
        from v33_owned_process_v1 import OwnedProcess
        require(isinstance(owned, OwnedProcess), 'actual owned process handle required')
        self.wall_seconds = bounded(wall_seconds, 28800, 'wall seconds')
        root = Path(root)
        require(root.is_absolute() and root.resolve(strict=True) == root,
                'explicit existing canonical repository root required')
        worker_command(owned.command, root)
        parent = os.getpid()
        require(type(parent) is int and parent > 1 and owned.parent == parent
                and child.pid == owned.process.pid and owned.cwd == str(root),
                'only exact same-cwd direct child may be bounded')
        require(child.poll() is None, 'worker already reaped before watchdog attachment')
        owned.verify()
        now, wall = monotonic(), wall_clock()
        require(type(launched_monotonic) in (int, float) and math.isfinite(launched_monotonic)
                and math.isfinite(now) and launched_monotonic <= now
                and math.isfinite(wall) and math.isfinite(owned.started)
                and wall >= owned.started, 'invalid launch/birth clock evidence')
        self.start = min(launched_monotonic, now-(wall-owned.started))
        self.deadline = self.start+self.wall_seconds
        self.owned, self.child = owned, child
        self.identity = dict(owned.identity())
        self.monotonic, self.sleep = monotonic, sleep
        self.last_time = now
        self.termination_requested = False
        self.closed = False

    def check(self):
        try:
            return self._check()
        except BaseException:
            self.closed = True
            raise

    def _now(self):
        now = self.monotonic()
        require(type(now) in (int, float) and math.isfinite(now) and now >= self.last_time,
                'watchdog monotonic clock regressed or invalid')
        self.last_time = now
        return now

    def _check(self):
        require(not self.closed, 'watchdog closed; no retry')
        self._now()
        # Popen.poll uses waitpid for this retained child: real reaped status.
        code = self.child.poll()
        now = self._now()  # Scheduling/poll latency cannot backdate exit evidence.
        if code is not None:
            self.closed = True
            late = now >= self.deadline
            return dict(status='CHILD_REAPED_AFTER_WALL_LIMIT' if self.termination_requested
                        else 'CHILD_REAPED_AT_OR_AFTER_DEADLINE' if late else 'CHILD_REAPED', exit_code=code,
                        wall_limit_reached=self.termination_requested or late,
                        termination_requested=self.termination_requested,
                        identity=dict(self.identity), source_recovery_authorized=False)
        require(self.owned.identity() == self.identity, 'owned identity handle changed')
        self.owned.verify()
        now = self._now()  # Identity verification may itself cross the deadline.
        if now >= self.deadline and not self.termination_requested:
            # Set before syscall: a partially completed kill is never retried.
            self.termination_requested = True
            self.owned.process.kill()
        return dict(status='WALL_TERMINATION_REQUESTED' if self.termination_requested else 'CHILD_RUNNING',
                    exit_code=None, wall_limit_reached=self.termination_requested,
                    identity=dict(self.identity), source_recovery_authorized=False)

    def wait(self, *, poll_seconds=.05, reap_seconds=5):
        require(type(poll_seconds) in (int, float) and math.isfinite(poll_seconds)
                and 0 < poll_seconds <= 1, 'bounded polling interval required')
        require(type(reap_seconds) in (int, float) and math.isfinite(reap_seconds)
                and 0 < reap_seconds <= 30, 'bounded reap interval required')
        reap_deadline = None
        while True:
            result = self.check()
            if result['exit_code'] is not None:
                return result
            if self.termination_requested:
                if reap_deadline is None:
                    reap_deadline = self.last_time+reap_seconds
                if self.last_time >= reap_deadline:
                    self.closed = True
                    raise TimeoutError('owned child not reaped after wall termination; preserve/review')
                remaining = reap_deadline-self.last_time
            else:
                remaining = max(0, self.deadline-self.last_time)
            self.sleep(min(poll_seconds, remaining))
