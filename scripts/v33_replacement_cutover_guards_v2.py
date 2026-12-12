"""Human-authorized forced route-B guards (2026-11-03), never a fake old VERIFIED_ACTIVE state.

Old source remains FAILED. Independent accepted replacement-data and a reviewed
ongoing-source implementation are required in addition to old numerical proof.
"""

# Pending32 and age<=1800 were scheduling surrogates, not integrity proofs.
# Explicit human forced-cutover authority removes those waits only. The actual
# transaction still holds/revalidates the same owner and refuses any collector
# or intake before stopping MAIN, then preserves the latest accepted FULL.
import math


def prospective_holds(snapshot):
    holds=[]
    if snapshot.get('old_runtime_status') != 'VERIFIED_V30_UPDATES_WITH_HISTORICAL_SOURCE_FAILURE':
        holds.append('old numerical/consumption proof absent')
    if (snapshot.get('old_source_status') != 'DEGRADED_DATAFLOW'
            or snapshot.get('old_supply_stopped') is not True
            or snapshot.get('old_incident_pins_verified') is not True):
        holds.append('not the exact separately retained historical source incident')
    if (snapshot.get('replacement_data_status') != 'VERIFIED_COMPLETED_COLLECTION_NOT_INSTALLED'
            or snapshot.get('replacement_source_contract_verified') is not True):
        holds.append('replacement data or ongoing-source contract not reviewed')
    if snapshot['supervisors'] != 1 or snapshot['learners'] != 1 or snapshot['replacement_learners']:
        holds.append('missing or competing owner/learner')
    if snapshot['failure'] or snapshot['intake_stopped']:
        holds.append('new failure or MAIN intake stop')
    if snapshot['collector_processes'] or snapshot['intake_processes']:
        holds.append('active source collector/intake')
    next_batch=snapshot['random_next_batch']
    if (snapshot['random_status'] != 'ready_for_next_batch' or type(next_batch) is not int
            or next_batch < 1621 or (next_batch-1621) % 4):
        holds.append('incomplete replacement four-batch boundary')
    for field in ('pending_random_views','pending_MAIN_paths'):
        if type(snapshot[field]) is not int or snapshot[field] < 0:
            holds.append('pending counters must be nonnegative integers')
    samples=snapshot['stable_free_samples_GiB']
    if len(samples) < 3 or any(not math.isfinite(v) or v < 16 for v in samples):
        holds.append('three stable16GiB samples required')
    age=snapshot['learner_elapsed_seconds']
    if not math.isfinite(age) or age < 120:
        holds.append('actual continuous learner not established for120s')
    if snapshot['stop_marker_exists'] or snapshot['all_pins_verified'] is not True:
        holds.append('STOP marker or unverified immutable inputs')
    return holds

