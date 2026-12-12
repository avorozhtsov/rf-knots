"""Isolated witnesses/CPU tensors only, never touch live training or heldout."""
import copy
import random
import pytest
import torch
from rf_knots import mcts_loop as M
from rf_knots.evidence import UnknotWitness
from rf_knots.actions import CROSSING_CHANGE, DESTABILIZE, REDUCE
import rollout_preferences_v33 as r
import balanced_rollout_preferences_v33 as b


def row_for(instance, actions):
    w = UnknotWitness.from_actions(instance.word, instance.strands, instance.spec, actions)
    return dict(path_id='unit-test-only', origin='MCTS_best_success_not_reference',
                gradient_scope='exact_zero_spent_TRAIN_root_only', witness=w.to_dict(),
                root_action=w.steps[0].action.to_dict(),
                achieved=dict(cc=w.crossing_changes, moves=w.moves))


def test_mechanical_witness_does_not_invent_neural_labels():
    r.reset()
    i=M.Instance('unit',(1,-1,1),2,1,cap_moves=5)
    # Choose actions by the shared deterministic reducer, not search.
    from verified_reduction_search_v28 import reduce_trace
    _,actions=reduce_trace(i,M.SearchState(i.word,i.strands,0,0))
    assert r.verified_decisions(row_for(i,actions),i)==()


def test_decision_index_preserves_all_rng_and_reaches_nonroot_population():
    before=random.getstate(); torch_before=torch.get_rng_state().clone()
    selected={r.decision_index('TRAIN-only',step,8) for step in range(1000,1100)}
    assert selected==set(range(8))
    assert random.getstate()==before and torch.equal(torch_before,torch.get_rng_state())
    with pytest.raises(ValueError):r.decision_index('x',1,0)


def test_reference_label_is_forbidden_before_any_replay():
    i=M.Instance('unit',(1,),2,1)
    with pytest.raises(ValueError,match='TRAIN'):
        r.verified_decisions(dict(origin='reference'),i)


def test_real_intermediate_spent_context_and_immutable_cache():
    r.reset()
    # Two crossing changes with a mechanical reduction between them; all TRAIN
    # unit data, not any saved evaluation instance.
    i=M.Instance('unit',(1,1,1,2,2,2),3,2,cap_moves=12)
    from rf_knots.cost_mcts_rollout import advance
    from rf_knots.site_proposals import proposal_candidates
    from verified_reduction_search_v28 import automatic_action
    s=M.SearchState(i.word,i.strands,0,0); actions=[]
    for _ in range(12):
        if s.key==M.SOLVED:break
        pool=proposal_candidates(i,s,4)
        a=automatic_action(i,s,pool)
        if a is None:
            position=0 if s.used_cc==0 else 1
            a=next(a for a in pool if i.spec.decode(a)[:2]==(CROSSING_CHANGE,position))
        actions.append(a);s=advance(i,s,a)
    assert s.key==M.SOLVED
    row=row_for(i,actions); ds=r.verified_decisions(row,i)
    assert ds and all(s.used_moves>0 for s,_,_ in ds)
    assert any(s.used_cc>0 for s,_,_ in ds)
    for state,pool,action in ds:
        assert action in pool and len(pool)>1 and automatic_action(i,state,pool) is None
    corrupt=copy.deepcopy(row);corrupt['achieved']['moves']+=1
    with pytest.raises(ValueError,match='immutable'):r.verified_decisions(corrupt,i)


def test_full_budget_still_exact_and_includes_head():
    fs,ms,_=b.scales(3.,7.,.5,4.)
    assert 3*fs==pytest.approx(7*ms)
    assert b.full_norm([torch.tensor([3.]),torch.tensor([4.])])==5


def test_unreleased_trainer_fails_closed(tmp_path,monkeypatch):
    import train_connected_learning_live_v33 as trainer
    monkeypatch.setattr(trainer,'read',lambda path:dict(version='connected-v30'))
    with pytest.raises(ValueError,match='released v33'):
        trainer.setup(tmp_path/'never-published.json')


def test_spent_budget_is_not_reset_to_admit_a_longer_witness():
    r.reset()
    i=M.Instance('unit',(1,1,1),2,1,cap_moves=6)
    from rf_knots.cost_mcts_rollout import advance
    from rf_knots.site_proposals import proposal_candidates
    from verified_reduction_search_v28 import automatic_action
    s=M.SearchState(i.word,i.strands,0,0);actions=[]
    while s.key!=M.SOLVED:
        pool=proposal_candidates(i,s,4)
        a=automatic_action(i,s,pool)
        if a is None:a=next(a for a in pool if i.spec.decode(a)[:2]==(CROSSING_CHANGE,0))
        actions.append(a);s=advance(i,s,a)
    row=row_for(i,actions)
    import dataclasses
    with pytest.raises(ValueError,match='resource'):
        r.verified_decisions(row,dataclasses.replace(i,cap_moves=1))
