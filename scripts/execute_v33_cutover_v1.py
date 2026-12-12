"""Observe by default; --execute consumes ONE pinned safe V33 cutover attempt."""
import argparse
import json
from pathlib import Path
import time


def main():
    from v33_cutover_adapter_v1 import Adapter
    from cutover_safety_v33 import prospective_holds
    from v33_cutover_transaction_v1 import REQUIRED_COMPONENTS, transaction
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', type=Path, required=True)
    parser.add_argument('--preflight-sha256', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    adapter = Adapter(args.preflight, args.preflight_sha256)
    bundle = dict(schema='v33-cutover-components-v1', formula_change=False,
        optimizer_reset=False, components={name: dict(verified=True,
            receipt=str(args.preflight), sha256=args.preflight_sha256)
            for name in REQUIRED_COMPONENTS})
    adapter.verify_components(bundle)
    # Independent spaced headroom observations, before consuming any one-shot
    # journal or pausing a worker. No wait-until-lucky unbounded launch loop.
    for n in range(3):
        snapshot = adapter.snapshot()
        if n < 2:
            time.sleep(5)
    holds = prospective_holds(snapshot['health'])
    if holds or not args.execute:
        print(json.dumps(dict(status='awaiting_safe_source_window' if holds else 'prospective_window_ONLY',
            holds=holds, stop_requested=False, native_launch_authorized=False)))
        return
    result = transaction(adapter, bundle)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
