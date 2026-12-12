"""Bounded same-identity process control; no discovery, CLI or live defaults.

Only an explicitly captured process can be held/thawed. macOS kqueue records
actual exit status even for non-child workers; never infer exit0 from absence.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import select
import time

import psutil

NOTE_EXITSTATUS = 0x04000000  # macOS SDK sys/event.h, permission-to-signal target


def command_sha(command):
    return hashlib.sha256(json.dumps(command, separators=(',', ':')).encode()).hexdigest()


class OwnedProcess:
    def __init__(self, pid, *, cwd, command):
        if type(pid) is not int or pid <= 1 or pid == os.getpid():
            raise ValueError('explicit non-self process required')
        self.process = psutil.Process(pid)
        self.cwd = str(Path(cwd).resolve(strict=True))
        self.command = list(command)
        self.started = self.process.create_time()
        self.parent = self.process.ppid()
        self.held = False
        self.verify()

    def identity(self):
        return dict(pid=self.process.pid, started=self.started,
                    command_sha256=command_sha(self.command))

    def verify(self, *, zombie=False):
        p = self.process
        # Fresh Process prevents stale accessor caches; is_running also guards
        # PID reuse in psutil's signal methods on the retained original object.
        fresh = psutil.Process(p.pid)
        if (not p.is_running() or fresh.create_time() != self.started
                or fresh.ppid() != self.parent or fresh.uids().real != os.getuid()):
            raise ValueError('owned process identity changed')
        state = fresh.status()
        if zombie and state == psutil.STATUS_ZOMBIE:
            return state
        if fresh.cmdline() != self.command or str(Path(fresh.cwd()).resolve()) != self.cwd:
            raise ValueError('owned process command/cwd changed')
        return state

    def wait_state(self, predicate, timeout):
        if not math.isfinite(timeout) or not 0 < timeout <= 3600:
            raise ValueError('bounded wait required')
        deadline = time.monotonic() + timeout
        while True:
            state = self.verify()
            if predicate(state):
                return state
            if time.monotonic() >= deadline:
                raise TimeoutError('owned process state timeout')
            time.sleep(.02)

    def hold(self, timeout=5):
        if self.held or self.verify() == psutil.STATUS_STOPPED:
            raise ValueError('do not take ownership of an existing pause')
        # Flag before syscall: caller must thaw on any partially completed hold.
        self.held = True
        self.process.suspend()
        return self.wait_state(lambda s: s == psutil.STATUS_STOPPED, timeout)

    def thaw(self, timeout=5):
        if not self.held:
            raise ValueError('no pause owned by this handle')
        self.verify()
        self.process.resume()
        self.wait_state(lambda s: s != psutil.STATUS_STOPPED, timeout)
        self.held = False


class ExitWitness:
    """Register BEFORE stop; bounded exact raw wait status, not PID polling."""
    def __init__(self, owned):
        owned.verify()
        self.owned = owned
        self.queue = select.kqueue()
        try:
            event = select.kevent(owned.process.pid, filter=select.KQ_FILTER_PROC,
                flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                fflags=select.KQ_NOTE_EXIT | NOTE_EXITSTATUS)
            self.queue.control([event], 0, 0)
            owned.verify()
        except BaseException:
            self.queue.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.queue.close()

    def wait(self, timeout):
        if not math.isfinite(timeout) or not 0 < timeout <= 3600:
            raise ValueError('bounded exit wait required')
        events = self.queue.control(None, 1, timeout)
        if not events:
            raise TimeoutError('owned exit timeout; preserve/review, no kill/retry')
        event, = events
        if (event.ident != self.owned.process.pid
                or event.filter != select.KQ_FILTER_PROC
                or event.flags & select.KQ_EV_ERROR
                or not event.fflags & select.KQ_NOTE_EXIT
                or not event.fflags & NOTE_EXITSTATUS):
            raise ValueError('missing authoritative exit status')
        return dict(pid=event.ident, started=self.owned.started,
                    raw_wait_status=event.data,
                    exit_code=os.waitstatus_to_exitcode(event.data))
