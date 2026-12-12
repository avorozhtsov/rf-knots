"""Synthetic state permissions only; no heldout examples or live artifact I/O."""
from types import SimpleNamespace
import pytest
import rollout_ownership_v33 as o
import rollout_preferences_v33 as r


@pytest.mark.parametrize('split,group,normalized,allowed',[
    ('train',(3,2),((1,1,1),2),True),
    ('val',(3,2),((1,1,1),2),False),
    ('test',(3,2),((1,1,1),2),False),
    ('train',(9,4),((1,1,1),2),False),
    ('train',(3,2),((2,-1),3),False)])
def test_intermediate_split_group_and_normalized_state_are_all_required(monkeypatch,split,group,normalized,allowed):
    monkeypatch.setattr(o,'state_fingerprint',lambda *args:(split,group,normalized))
    registry=dict(groups={(9,4)},states={((2,-1),3)})
    assert o.allowed_state(SimpleNamespace(word=(7,7,7),strands=4),registry)==allowed


def test_root_TRAIN_tag_never_bypasses_missing_intermediate_registry():
    o.reset()
    with pytest.raises(ValueError,match='registry required'):
        r.permitted_decisions(dict(origin='MCTS_best_success_not_reference'),None,{})


def test_excluded_contexts_are_not_negatives_and_spent_resources_are_preserved(monkeypatch):
    first=SimpleNamespace(word=(1,),strands=2,used_cc=1,used_moves=5)
    second=SimpleNamespace(word=(2,),strands=3,used_cc=2,used_moves=9)
    before=(second.used_cc,second.used_moves)
    monkeypatch.setattr(o,'get_registry',lambda s:dict(groups=set(),states=set()))
    monkeypatch.setattr(o,'allowed_state',lambda state,registry:state is second)
    monkeypatch.setattr(r,'verified_decisions',lambda row,instance:((first,(4,5),4),(second,(7,8),8)))
    ds=r.permitted_decisions({},None,{})
    assert ds==((second,(7,8),8),) and (second.used_cc,second.used_moves)==before


def test_geometric_cache_cannot_bypass_changed_permissions(monkeypatch):
    state=SimpleNamespace(word=(1,),strands=2,used_cc=0,used_moves=1)
    registry={'allowed':True}
    monkeypatch.setattr(o,'get_registry',lambda s:registry)
    monkeypatch.setattr(o,'allowed_state',lambda state,registry:registry['allowed'])
    monkeypatch.setattr(r,'verified_decisions',lambda row,instance:((state,(1,2),1),))
    assert r.permitted_decisions({},None,{})
    registry['allowed']=False
    assert not r.permitted_decisions({},None,{})


def test_new_panel_inventory_invalidates_cached_permission_before_file_reads(monkeypatch):
    o.reset()
    monkeypatch.setattr(o,'_CURRENT',dict(groups=set(),states=set()))
    monkeypatch.setattr(o,'_IDENTITY',('registry.json','fixed'))
    monkeypatch.setattr(o,'_PANELS',('old/panel.json',))
    monkeypatch.setattr(o,'panel_inventory',lambda:('new/panel.json','old/panel.json'))
    with pytest.raises(ValueError,match='inventory changed'):
        o.get_registry(dict(rollout_ownership_registry='registry.json',
                            rollout_ownership_registry_sha256='fixed'))


@pytest.mark.parametrize('incomplete', ['states','groups','inputs',None])
def test_registry_independently_matches_complete_protected_sources(monkeypatch,incomplete):
    o.reset()
    import learning_pipeline_v30 as pipeline
    import build_mcts_training_supervision as utils
    import run_continuous_train_mcts_v1 as reader
    registry=dict(schema=o.SCHEMA,status='frozen_protected_registry_v33',
                  held_groups=[[9,4]],held_states=[[[2,-1],3]],inputs={'protected':'pinned'})
    if incomplete=='states':registry['held_states']=[]
    if incomplete=='groups':registry['held_groups']=[]
    if incomplete=='inputs':registry['inputs']={}
    monkeypatch.setattr(o,'panel_inventory',lambda:())
    monkeypatch.setattr(o,'required_input_pins',lambda:{'protected':'pinned'})
    monkeypatch.setattr(utils,'sha',lambda path:'fixed')
    monkeypatch.setattr(reader,'read',lambda path:registry)
    monkeypatch.setattr(pipeline,'pins_ok',lambda pins:None)
    monkeypatch.setattr(pipeline,'protected_registry',lambda:({(9,4)},{((2,-1),3)},set(),{}))
    settings=dict(rollout_ownership_registry='registry.json',rollout_ownership_registry_sha256='fixed')
    if incomplete is not None:
        with pytest.raises(ValueError):o.get_registry(settings)
    else:
        loaded=o.get_registry(settings)
        assert loaded['states']=={((2,-1),3)} and loaded['groups']=={(9,4)}
