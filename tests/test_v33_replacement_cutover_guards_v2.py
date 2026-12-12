import ast
import copy
from pathlib import Path
import pytest
from test_v33_replacement_cutover_guards_v1 import observation
from test_v33_cutover_transaction_v1 import Fake,bundle
from v33_replacement_cutover_guards_v2 import prospective_holds
from v33_replacement_cutover_transaction_v2 import transaction,CutoverRefused

def test_authorized_forced_window_removes_only_scheduling_waits():
    h=observation();h.update(learner_elapsed_seconds=140*60,pending_MAIN_paths=0,pending_random_views=0)
    assert prospective_holds(h)==[]

@pytest.mark.parametrize('field,value', [('collector_processes',1),('intake_processes',1),
    ('pending_MAIN_paths',-1),('pending_random_views',True),('learner_elapsed_seconds',119),
    ('learner_elapsed_seconds',float('nan')),('old_incident_pins_verified',False),
    ('replacement_source_contract_verified',False),('all_pins_verified',False),
    ('stop_marker_exists',True),('stable_free_samples_GiB',[20,20,15])])
def test_integrity_and_actual_races_still_refuse(field,value):
    h=observation();h[field]=value;assert prospective_holds(h)

def fake():
    a=Fake();a.initial['health']=observation()
    a.initial['health'].update(learner_elapsed_seconds=8400,pending_MAIN_paths=11)
    a.current=copy.deepcopy(a.initial);return a

def test_latest_full_order_not_changed():
    a=fake();r=transaction(a,bundle());assert r['status']=='VERIFIED_V33_ACTIVE'
    assert a.events.index('hold')<a.events.index('stop_MAIN')<a.events.index('root_then_leaf_STOP')
    assert a.events.index('latest_parent')<a.events.index('origin_once')<a.events.index('native')

@pytest.mark.parametrize('field',['collector_processes','intake_processes'])
def test_worker_appearing_at_actual_barrier_never_stops(field):
    a=fake();a.current['health'][field]=1
    assert transaction(a,bundle())['status']=='PENDING_BARRIER_RECHECK'
    assert not a.paused and 'stop_MAIN' not in a.events

def test_transaction_functions_identical_to_original():
    def bodies(path):return [ast.dump(n,include_attributes=False) for n in ast.parse(Path(path).read_text()).body
        if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
    assert bodies('scripts/v33_replacement_cutover_transaction_v2.py')==bodies('scripts/v33_cutover_transaction_v1.py')
