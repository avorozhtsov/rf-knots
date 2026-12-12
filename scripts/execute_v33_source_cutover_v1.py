"""One strict route-B attempt; default read-only, no observer/pending fallback."""
import argparse
import json
import os
from pathlib import Path
import time


def no_other_driver(listing, self_pid):
    for pid, command in listing:
        if pid == self_pid: continue
        for arg in command[1:]:
            name = Path(arg).name
            if name.endswith('.py') and name.startswith(('execute_v33_', 'wait_v33_', 'rehearse_v33_')):
                raise ValueError('existing observer/driver; no competing cutover')


def writer_environment(root, environment):
    if (environment.get('RF_KNOTS_COMPACT_ROOT') != str(root)
            or environment.get('RF_KNOTS_COMPACT_V31') != '1'
            or environment.get('RF_KNOTS_COMPACT_WRITE') != '1'):
        raise ValueError('execution requires reviewed common v31a --write transport before any STOP')


def bundle(preflight, sha):
    from v33_replacement_cutover_transaction_v2 import REQUIRED_COMPONENTS
    return dict(schema='v33-cutover-components-v1', formula_change=False, optimizer_reset=False,
        components={n:dict(verified=True, receipt=str(preflight), sha256=sha) for n in REQUIRED_COMPONENTS})


def execute(adapter, components, *, commit=False, sleep=time.sleep):
    from v33_replacement_cutover_transaction_v2 import transaction
    from v33_replacement_cutover_guards_v2 import prospective_holds
    adapter.verify_components(components)
    for index in range(3):
        snapshot = adapter.snapshot()  # STRICT; no diagnostic wrapper at any stage
        if index < 2: sleep(5)
    holds = prospective_holds(snapshot['health'])
    if holds or not commit:
        return dict(status='awaiting_route_B_safe_window' if holds else 'prospective_route_B_ONLY',
            holds=holds, stop_requested=False, native_launch_authorized=False,
            old_source_failure_preserved=True)
    return transaction(adapter, components)  # original order; strict STARTED/barrier snapshots


def main():
    from v33_source_cutover_adapter_v1 import Adapter
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preflight', required=True, type=Path)
    p.add_argument('--preflight-sha256', required=True)
    p.add_argument('--source-review', required=True, type=Path)
    p.add_argument('--source-review-sha256', required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if a.execute:
        writer_environment(Path.cwd().resolve(), os.environ)
    import psutil
    no_other_driver([(p.pid, p.info['cmdline'] or []) for p in psutil.process_iter(['cmdline'])], os.getpid())
    adapter = Adapter(a.preflight, a.preflight_sha256, a.source_review, a.source_review_sha256)
    print(json.dumps(execute(adapter, bundle(a.preflight,a.preflight_sha256), commit=a.execute),
                     sort_keys=True, allow_nan=False), flush=True)


if __name__ == '__main__': main()
