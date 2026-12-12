"""Pure prospective guard tests; no processes, live data, stop markers or writes."""
import copy
import pytest
from cutover_safety_v33 import first_post_switch_MAIN_batch,observation


@pytest.mark.parametrize('cursor,frozen,expected',[
    (0,[],0),(32,[0],1),(33,[0,1],2),(32,[0,1],2),
    (64,[0,1],2),(63,[0,1],2),(65,[0,1,2],3)])
def test_entire_prestarted_MAIN_batch_is_excluded(cursor,frozen,expected):
    assert first_post_switch_MAIN_batch(cursor,frozen)==expected


@pytest.mark.parametrize('cursor,frozen',[(-1,[]),(1.5,[]),(32,[-1]),(32,['1'])])
def test_corrupt_MAIN_cursor_fails_closed(cursor,frozen):
    with pytest.raises(ValueError):first_post_switch_MAIN_batch(cursor,frozen)


def good():
    return dict(runtime_verified=True,supervisors=1,learners=1,replacement_learners=0,
        failure=False,supply_stopped=False,intake_stopped=False,collector_processes=0,
        intake_processes=0,random_status='ready_for_next_batch',random_next_batch=128,
        pending_random_views=32,pending_MAIN_paths=32,stable_free_samples_GiB=[20.,21.,20.],
        learner_elapsed_seconds=300.,stop_marker_exists=False,all_pins_verified=True)


@pytest.mark.parametrize('change',[
    dict(runtime_verified=False),dict(supervisors=2),dict(learners=0),
    dict(replacement_learners=1),dict(failure=True),dict(supply_stopped=True),
    dict(intake_stopped=True),dict(collector_processes=1),dict(intake_processes=1),
    dict(random_status='collecting'),dict(random_next_batch=129),
    dict(pending_random_views=31),dict(pending_MAIN_paths=31),
    dict(stable_free_samples_GiB=[20.,20.]),dict(stable_free_samples_GiB=[20.,15.,20.]),
    dict(stable_free_samples_GiB=[20.,float('nan'),20.]),dict(learner_elapsed_seconds=3600),
    dict(stop_marker_exists=True),dict(all_pins_verified=False),
    dict(pending_random_views=float('nan')),dict(pending_MAIN_paths=float('nan'))])
def test_known_unsafe_cutover_is_pending_not_stop_or_retry(change):
    s={**good(),**change};before=copy.deepcopy(s);r=observation(s)
    assert r['holds'] and not r['stop_authorized'] and not r['D_origin_initialized']
    # NaN is unequal to itself: compare the unchanged representation, not values.
    assert repr(s)==repr(before)


def test_green_observation_is_never_itself_a_release_or_stop_authority():
    r=observation(good())
    assert not r['holds'] and r['status']=='prospective_window_ONLY'
    assert not r['stop_authorized'] and not r['release_created']
