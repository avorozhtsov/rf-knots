"""Pure D source-boundary and AND-counter tests; no live reads or writes."""
import pytest
from paired_learning_cd_gate_v1 import thresholds,source_boundary,retained_prefix,bind_native_origin,ORIGIN


@pytest.mark.parametrize('seconds,episodes,ready',[
    (172799.99,200000,False),(172800,199999,False),(172800,200000,True),
    (200000,250000,True),(0,0,False)])
def test_both_exact_D_gates_are_required(seconds,episodes,ready):
    assert thresholds(seconds,episodes)==ready


@pytest.mark.parametrize('seconds,episodes',[
    (-1,200000),(float('nan'),200000),(float('inf'),200000),(172800,-1),(172800,200000.5)])
def test_regression_or_nonfinite_is_not_pending_healthy(seconds,episodes):
    with pytest.raises(ValueError):thresholds(seconds,episodes)


@pytest.mark.parametrize('next_task,frozen,boundary,excluded',[
    (320,[8,9],10,[]),(321,[8,9,10],11,[10]),(320,[8,9,10],11,[10])])
def test_whole_prestarted_batch_excluded_even_zero_completed(next_task,frozen,boundary,excluded):
    r=source_boundary(8,[dict(batch=8),dict(batch=9)],next_task,frozen)
    assert r['first_new_MAIN_batch']==boundary and r['first_new_MAIN_task']==32*boundary
    assert r['excluded_prestarted_MAIN_batches']==excluded


@pytest.mark.parametrize('entries,cursor,frozen',[
    ([dict(batch=8),dict(batch=8)],320,[8,9]),
    ([dict(batch=8),dict(batch=10)],352,[8,9,10]),
    ([dict(batch=8),dict(batch=9)],400,[8,9,10,11,12]),
    ([dict(batch=8),dict(batch=9)],256,[7])])
def test_gaps_duplicates_and_cursor_mismatch_block_origin(entries,cursor,frozen):
    with pytest.raises(ValueError):source_boundary(8,entries,cursor,frozen)


def test_postswitch_completion_of_old_partial_is_not_new_D_experience():
    origin=dict(committed_MAIN_prefix=[dict(batch=8,sha='a'),dict(batch=9,sha='b')],
                first_new_MAIN_batch=11)
    current=origin['committed_MAIN_prefix']+[dict(batch=10,sha='oldpartial'),dict(batch=11,sha='new')]
    assert retained_prefix(origin,current,8)==[dict(batch=11,sha='new')]
    assert origin['first_new_MAIN_batch']==11


def test_changed_or_missing_origin_prefix_fails_not_reset():
    origin=dict(committed_MAIN_prefix=[dict(batch=8,sha='a')],first_new_MAIN_batch=9)
    for current in [[],[dict(batch=8,sha='changed')]]:
        with pytest.raises(ValueError):retained_prefix(origin,current,8)


@pytest.mark.parametrize('changed',['version','D_origin_sha256','rollout_teacher_sha256'])
def test_free_standing_origin_cannot_rebase_native_D_clock(changed):
    s=dict(version='connected-v33',D_origin=str(ORIGIN),D_origin_sha256='fixed',
           rollout_teacher='latest-parent.pt',rollout_teacher_sha256='latest-parent-sha')
    m=dict(contract=dict(inputs={str(ORIGIN):'fixed'}))
    o=dict(original_balance_origin=1645639,parent=dict(checkpoint='latest-parent.pt',
                                                    checkpoint_sha256='latest-parent-sha'))
    release={**s,'status':'passed_v33_cutover_preflight'}
    bind_native_origin(s,m,o,'fixed',release)
    with pytest.raises(ValueError):bind_native_origin({**s,changed:'tampered'},m,o,'fixed',release)


def test_unpinned_native_contract_cannot_use_an_origin_even_if_release_matches():
    s=dict(version='connected-v33',D_origin=str(ORIGIN),D_origin_sha256='fixed')
    with pytest.raises(ValueError,match='pinned'):
        bind_native_origin(s,dict(contract=dict(inputs={})),dict(original_balance_origin=1645639),
                           'fixed',dict(status='passed_v33_cutover_preflight',
                                        D_origin=str(ORIGIN),D_origin_sha256='fixed'))
