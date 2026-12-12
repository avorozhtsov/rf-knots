import ast
from pathlib import Path

import pytest

from v33_replacement_cutover_guards_v1 import prospective_holds


def observation():
    return dict(old_runtime_status='VERIFIED_V30_UPDATES_WITH_HISTORICAL_SOURCE_FAILURE',
        old_source_status='DEGRADED_DATAFLOW',old_supply_stopped=True,
        old_incident_pins_verified=True,
        replacement_data_status='VERIFIED_COMPLETED_COLLECTION_NOT_INSTALLED',
        replacement_source_contract_verified=True,supervisors=1,learners=1,
        replacement_learners=0,failure=False,intake_stopped=False,
        collector_processes=0,intake_processes=0,random_next_batch=1621,
        random_status='ready_for_next_batch',pending_random_views=48,pending_MAIN_paths=35,
        stable_free_samples_GiB=[20,20,20],learner_elapsed_seconds=900,
        stop_marker_exists=False,all_pins_verified=True)


def test_exact_route_not_old_health():
    assert prospective_holds(observation()) == []


@pytest.mark.parametrize('field,value',[
    ('old_runtime_status','VERIFIED_ACTIVE'),('old_source_status','VERIFIED_ACTIVE'),
    ('old_supply_stopped',False),('old_incident_pins_verified',False),
    ('replacement_data_status','READY'),('replacement_source_contract_verified',False),
    ('supervisors',2),('learners',0),('replacement_learners',1),('failure',True),
    ('intake_stopped',True),('collector_processes',1),('intake_processes',1),
    ('random_next_batch',1622),('random_next_batch',1620),
    ('pending_random_views',31),('pending_MAIN_paths',31),
    ('learner_elapsed_seconds',119),('learner_elapsed_seconds',1801),
    ('stable_free_samples_GiB',[20,20,15]),('stop_marker_exists',True),
    ('all_pins_verified',False)])
def test_every_original_and_typed_guard(field,value):
    value_dict=observation();value_dict[field]=value
    assert prospective_holds(value_dict)


def test_transaction_order_and_failure_handling_are_unchanged():
    def functions(path):
        tree=ast.parse(Path(path).read_text())
        return [ast.dump(n,include_attributes=False) for n in tree.body
                if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
    assert functions('scripts/v33_replacement_cutover_transaction_v1.py') == \
        functions('scripts/v33_cutover_transaction_v1.py')
