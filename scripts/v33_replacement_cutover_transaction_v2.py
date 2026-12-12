"""Staged single-cutover transaction core; NO CLI or live OS adapter exists.

Tests inject an in-memory fake. Importing this module cannot read artifacts,
signal workers, write STOP/REF/origin, or launch anything. A real pinned adapter,
new supervisor/health integration and native commissioning remain mandatory.
"""
from v33_replacement_cutover_guards_v2 import prospective_holds


class CutoverRefused(ValueError):
    pass


REQUIRED_COMPONENTS = frozenset({
    'atomic_owner_barrier', 'full_state_validator', 'immutable_v33_supervisor',
    'v33_healthchecker', 'native_commissioner', 'immutable_D_origin_writer',
    'source_cursor_transport', 'human_risk_acceptance_validator',
    'bounded_waits_and_identity_revalidation',
})


def ready_components(bundle):
    """Structural precondition only; each receipt must be independently pinned.

    This function does not establish that the adapter or its receipts are real.
    The future concrete adapter MUST verify every SHA and receipt body, not only
    pass boolean readiness. No such production adapter is supplied here.
    """
    if bundle.get('schema') != 'v33-cutover-components-v1':
        raise CutoverRefused('wrong readiness schema')
    if set(bundle.get('components', {})) != REQUIRED_COMPONENTS:
        raise CutoverRefused('incomplete component coverage')
    for name, proof in bundle['components'].items():
        if (proof.get('verified') is not True or not proof.get('receipt')
                or len(proof.get('sha256', '')) != 64):
            raise CutoverRefused('missing independently verified component: '+name)
    if bundle.get('formula_change') or bundle.get('optimizer_reset'):
        raise CutoverRefused('current V33 authorization excludes formula/reset changes')


def same_owner(before, after):
    keys=('pid','started','command_sha256')
    return (type(before.get('pid')) is int and before['pid'] > 1
            and bool(before.get('started')) and len(before.get('command_sha256',''))==64
            and all(after.get(k)==before.get(k) for k in keys))


def source_stop_ok(proof):
    return (proof.get('exit_code')==0
            and proof.get('status')=='requested_or_storage_stop'
            and proof.get('reason')=='authorized v33 cutover preserve frozen MAIN cursor'
            and proof.get('cursor_and_frozen_actors_preserved') is True
            and proof.get('completed_searches_repeated')==0)


def latest_parent_ok(proof, minimum_step):
    return (type(proof.get('step')) is int and proof['step'] >= minimum_step
            and proof.get('latest_actual_full') is True
            and proof.get('learner_exit_code')==0
            and proof.get('supervisor_exit_code')==0
            and proof.get('stop_reason')=='user_stop_request'
            and proof.get('all_old_owned_workers_absent') is True
            and proof.get('finite_AdamW_states')==71
            and proof.get('RNG_EMA_origins_preserved') is True
            and proof.get('source_integrity_verified') is True
            and len(proof.get('checkpoint_sha256',''))==64)


def transaction(adapter, bundle):
    """Execute one ordered transaction ONLY through a future verified adapter.

    Staged core, not a launch command. `adapter.verify_components` is mandatory
    and must read independent immutable evidence; a status string alone is not
    sufficient. Production capability is absent until the real adapter exists.

    Stop MAIN while the supervisor alone is held, BEFORE stopping the learner.
    This preserves our exact MAIN marker: the old supervisor otherwise writes a
    generic resource-stop reason if its MAIN child is still alive during reap.
    """
    ready_components(bundle)
    adapter.verify_components(bundle)
    with adapter.exclusive_transaction():
        initial=adapter.snapshot()
        if (type(initial.get('live_step')) is not int
                or type(initial.get('durable_step')) is not int
                or initial['live_step'] < initial['durable_step']):
            raise CutoverRefused('missing/regressed live update evidence')
        holds=prospective_holds(initial['health'])
        if holds:
            return dict(status='PENDING_SAFE_WINDOW',holds=holds,stop_requested=False)
        owner=initial['owner']
        if not same_owner(owner,owner):
            raise CutoverRefused('invalid owned supervisor identity')
        held=False
        stop_requested=False
        try:
            # Set held BEFORE calling: a partial pause failure must attempt thaw.
            held=True
            adapter.hold_owner(owner)
            paused=adapter.owner_state(owner)
            if not same_owner(owner,paused) or paused.get('state')!='stopped':
                raise CutoverRefused('owned supervisor barrier not established')
            current=adapter.snapshot()
            if (not same_owner(owner,current['owner'])
                    or current['ref_sha256'] != initial['ref_sha256']
                    or type(current.get('live_step')) is not int
                    or current['live_step'] < initial['live_step']):
                raise CutoverRefused('owner/REF changed at barrier')
            holds=prospective_holds(current['health'])
            if holds:
                return dict(status='PENDING_BARRIER_RECHECK',holds=holds,stop_requested=False)
            adapter.verify_components(bundle)
            adapter.journal('barrier_revalidated',dict(owner=owner))
            # No irreversible stop is allowed before ALL above checks pass.
            stop_requested=True
            source=adapter.stop_MAIN_preserving_cursor()
            if not source_stop_ok(source):
                raise CutoverRefused('MAIN stop failed; preserve partial work, no retry')
            # Root STOP must precede leaf STOP so owner cannot start more supply
            # when resumed. Exact marker payloads are the concrete adapter's duty.
            adapter.request_root_then_learner_full_stop()
            learner=adapter.wait_learner_full_exit()
            if (learner.get('exit_code')!=0 or learner.get('full_save_verified') is not True
                    or type(learner.get('final_step')) is not int
                    or learner['final_step'] < current['live_step']):
                raise CutoverRefused('learner full stop failed; no replacement launch')
            adapter.resume_same_owner(owner)
            held=False
            adapter.wait_owner_clean_exit(owner)
            parent=adapter.validate_latest_parent()
            if (not latest_parent_ok(parent,learner['final_step'])
                    or parent['step'] != learner['final_step']):
                raise CutoverRefused('latest actual full-state proof failed')
            adapter.journal('old_clean_full_stop',parent)
            # capture/persist must refuse an existing origin and bind the latest
            # parent, source prefix, excluded in-flight batch and immutable C.
            origin=adapter.capture_and_pin_origin_once(parent,source)
            if origin.get('parent_sha256') != parent['checkpoint_sha256']:
                raise CutoverRefused('origin parent differs from actual latest full')
            release=adapter.freeze_technical_release(parent,origin,bundle)
            proof=adapter.native_commission_once(release)
            if (proof.get('passed') is not True
                    or proof.get('from_parent_sha256')!=parent['checkpoint_sha256']
                    or proof.get('accepted_native_updates_preserved') is not True):
                raise CutoverRefused('native commissioning failed; no retry/continuous start')
            active=adapter.start_continuous_and_verify_advance(proof)
            if active.get('verified_advancing') is not True:
                raise CutoverRefused('continuous progress not verified')
            adapter.journal('verified_v33_active',active)
            return dict(status='VERIFIED_V33_ACTIVE',stop_requested=True,parent=parent,
                        origin=origin,active=active)
        except BaseException as exc:
            adapter.journal('FAILED_PRESERVE_REVIEW',dict(error=repr(exc),
                                                       stop_requested=stop_requested))
            raise
        finally:
            if held:
                # Must verify same start identity; never signal a reused PID.
                adapter.resume_same_owner(owner)

