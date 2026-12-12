"""Current V33 objective/native integration with a separate source-bound loop.

No legacy source-latch clearing, old owner restart, or action on import.
"""
import sys
from pathlib import Path


def install(fields):
    import connected_learning_source_loop_v33_v1 as source_loop
    import connected_learning_supervisor_v33 as native
    # Explicit disposable-supervisor composition; all modules are separately
    # pinned in the source-bound release. No live process/module is patched.
    native.loop=source_loop
    native.ORIGINAL_CONFIGURE=source_loop.ORIGINAL_SOURCE_CONFIGURE
    native.install(fields)
    return native


def main():
    import connected_learning_source_loop_v33_v1 as source_loop
    from v33_release_contract_v1 import validate
    prepared=source_loop.read(source_loop.ROOT/'prepared.json')
    initial=source_loop.read(Path(prepared['spec']))
    validate(initial)
    source_loop.validate_source_binding()
    fields={k:initial[k] for k in ('rollout_teacher','rollout_teacher_sha256',
        'rollout_ownership_registry','rollout_ownership_registry_sha256',
        'D_origin','D_origin_sha256','rollout_release','rollout_release_sha256')}
    native=install(fields)
    native.main()


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        import time
        import connected_learning_source_loop_v33_v1 as source_loop
        if source_loop.ROOT.exists():
            source_loop.atomic(source_loop.ROOT/'failure.json',dict(
                error=repr(error),time=time.time(),no_automatic_retry=True))
        raise
