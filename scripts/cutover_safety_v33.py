"""Pure prospective cutover guards. NO stop, launch, release or D-origin writes.

A green observation is NOT a release or an atomic barrier. A future coordinator
must revalidate under a source-safe barrier before requesting any graceful stop.
"""
import math


def first_post_switch_MAIN_batch(next_task, frozen_batches):
    """Exclude every batch with any pre-switch frozen actor or completed task.

    Even a frozen actor with zero completed conditions excludes its whole batch.
    This is intentionally conservative; the old work still completes normally.
    """
    if type(next_task) is not int or next_task < 0:
        raise ValueError('invalid MAIN cursor')
    if any(type(b) is not int or b < 0 for b in frozen_batches):
        raise ValueError('invalid frozen MAIN batch identity')
    return max((next_task+31)//32, max(frozen_batches, default=-1)+1)


def prospective_holds(snapshot):
    """Return reasons to keep current training running; never clear evidence."""
    holds=[]
    if not snapshot['runtime_verified']:holds.append('fresh runtime not verified')
    if snapshot['supervisors']!=1 or snapshot['learners']!=1:
        holds.append('missing or duplicate current owner/learner')
    if snapshot['replacement_learners']:
        holds.append('replacement learner already exists')
    if snapshot['failure'] or snapshot['supply_stopped'] or snapshot['intake_stopped']:
        holds.append('failure or stopped dataflow requires review')
    if snapshot['collector_processes'] or snapshot['intake_processes']:
        holds.append('wait for current source window/intake to finish')
    if (snapshot['random_status']!='ready_for_next_batch'
            or type(snapshot['random_next_batch']) is not int
            or snapshot['random_next_batch']<0 or snapshot['random_next_batch']%4):
        holds.append('random four-batch window is not complete')
    if type(snapshot['pending_random_views']) is not int or snapshot['pending_random_views']<32:
        holds.append('random collector can restart without backpressure')
    if type(snapshot['pending_MAIN_paths']) is not int or snapshot['pending_MAIN_paths']<32:
        holds.append('MAIN intake can restart without backpressure')
    ages=snapshot['stable_free_samples_GiB']
    if len(ages)<3 or any(not math.isfinite(x) or x<16 for x in ages):
        holds.append('three stable launch-headroom samples required')
    elapsed=snapshot['learner_elapsed_seconds']
    if not math.isfinite(elapsed) or not 120<=elapsed<=1800:
        holds.append('outside early continuous-training observation window')
    if snapshot['stop_marker_exists']:
        holds.append('existing stop marker must not be bypassed')
    if not snapshot['all_pins_verified']:
        holds.append('immutable source/runtime/result pins not verified')
    return holds


def observation(snapshot):
    holds=prospective_holds(snapshot)
    return dict(status='awaiting_safe_source_window' if holds else 'prospective_window_ONLY',
                holds=holds, stop_authorized=False, release_created=False,
                D_origin_initialized=False,
                still_required=['atomic source-safe coordinator',
                    'latest actual full-state validation and immutable D ledger',
                    'native ordinary commissioning and advancing runtime proof'])
