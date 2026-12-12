"""Separate B->C study: +48 durable hours AND +200k audited MAIN episodes.

No training mutation, restart, baseline replacement, or implicit initialization.
Every archive consumer must run through run_compact_v31a.py. No-flags is read-only.
"""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from build_mcts_training_supervision import atomic, sha
from run_continuous_train_mcts_v1 import read, policy
import paired_learning_comparison_v3 as previous
from analyze_learning_comparison_v3 import bootstrap

OUT = Path('artifacts/paired-learning-B-C-48h200k-v1')
AB = Path('artifacts/paired-learning-48h100k-v3')
REF = Path('artifacts/continuous-r2-current-training.json')
A_SHA = 'a2bf6f7b975a134352176e9d8c36059f9e9584bfd4bf47a0614747bf90541d1c'
B_SHA = '8f8a9bca4f200f075046fc0f011b7c4e2fde80ca0d45069ffc7444c21b782645'
AB_ANALYSIS_SHA = 'c02980024f6f3aaf4d218198f59c9be2363ae96ab5aff99e40892a2a98859ce9'


def ready_thresholds(active, episodes):
    assert math.isfinite(active) and active >= -1e-6 and episodes >= 0, 'counter regression'
    return active >= 172800 and episodes >= 200000


def pins_ok(pins):
    for name, expected in pins.items():
        assert sha(Path(name)) == expected, name


def full_state(path, entry):
    from connected_learning_supervisor_v30 import finite
    assert sha(path) == entry['checkpoint_sha256']
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['step'] == entry['step']
    assert saved['contract_sha256'] == entry['contract_sha256']
    assert len(saved['optimizer']['state']) == 71
    assert all(k in saved for k in ('rng', 'torch_rng', 'mps_rng'))
    assert saved['metrics']['balance_origin_step'] == 1645639
    assert saved['metrics']['balance_ema_f'] > 0
    finite(saved)
    return saved


def episode_ledger(baseline_a, boundary_conditions):
    """Validate unique FULL source batches once; pin the exact B prefix.

    The B receipt froze conditions as well as episodes. Consecutive batch IDs
    reconstruct that immutable prefix; never use wall time or today's cursor.
    """
    assert boundary_conditions >= 0 and boundary_conditions % 32 == 0
    data = Path(baseline_a['main_search'])
    start = (baseline_a['first_new_task'] + 31) // 32
    boundary = start + boundary_conditions // 32
    audits = read(data/'manifest.json')['audits']
    selected = [a for a in audits if a['batch'] >= start]
    ordered = sorted(selected, key=lambda a: a['batch'])
    assert [a['batch'] for a in ordered] == list(range(start, start + len(ordered))), 'duplicate or missing MAIN batch'
    assert len(ordered) >= boundary_conditions // 32, 'B source history regressed'
    prefix, before, after, seen_shards, verified = [], 0, 0, set(), {}

    def checked(path, expected):
        key = str(path)
        if key in verified:
            assert verified[key] == expected, 'conflicting source pin'
        else:
            assert sha(path) == expected, str(path)
            verified[key] = expected

    for entry in ordered:
        bid = entry['batch']; report_path = Path(entry['report'])
        checked(report_path, entry['sha256']); report = read(report_path)
        assert not report['partial'] and report['conditions'] == 32, 'partial MAIN cannot count'
        batch_path = data/f'batch-{bid:06d}'/'manifest.json'
        checked(batch_path, report['batch_manifest_sha256']); batch = read(batch_path)
        assert batch['batch_id'] == bid and batch['first_task'] == bid*32
        assert len(batch['shards']) == 32
        pins_ok_cached = batch['contract']['inputs']
        for name, expected in pins_ok_cached.items(): checked(Path(name), expected)
        actor = batch['actor']
        assert report['actor'] == actor
        checked(Path(actor['file']), actor['sha256'])
        checked(Path(actor['training_spec']), actor['training_spec_sha256'])
        checked(Path(actor['bank'])/'manifest.json', actor['bank_manifest_sha256'])
        actual = 0
        for shard in batch['shards']:
            assert shard['file'] not in seen_shards, 'duplicate MAIN shard'
            seen_shards.add(shard['file']); path = data/shard['file']
            checked(path, shard['sha256']); payload = read(path)
            if payload.get('row'): actual += len(payload['row']['episodes'])
        assert actual == report['episodes_replayed'], 'independent replay count differs'
        if bid < boundary:
            before += actual; prefix.append(dict(entry))
        else:
            after += actual
    return dict(prefix=prefix, before_episodes=before, after_episodes=after,
        after_conditions=(len(ordered)-len(prefix))*32, first_new_batch=boundary,
        total_audited_episodes=before+after)


def initialize():
    assert not OUT.exists(), 'B->C already initialized; never reset origin/counters'
    assert shutil.disk_usage('.').free >= 16*2**30
    pins_ok(read(AB/'study.json')['inputs'])
    assert sha(AB/'baseline.pt') == A_SHA and sha(AB/'candidate.pt') == B_SHA
    assert sha(AB/'evaluation/analysis.json') == AB_ANALYSIS_SHA
    b = read(AB/'candidate.json'); a = read(AB/'baseline.json')
    assert b['step'] == 2169947 and b['checkpoint_sha256'] == B_SHA
    assert a['checkpointed_active_origin_seconds'] == 206004.2251009539
    assert a['first_counted_task'] == 39168
    full_state(Path(b['checkpoint']), b)
    origin = b['gates']; assert origin['ready']
    ledger = episode_ledger(a, origin['new_audited_conditions'])
    assert ledger['before_episodes'] == origin['new_audited_MCTS_episodes'] == 178070
    baseline = dict(b, run=origin['current_run'],
        active_origin_since_A=origin['new_checkpointed_active_seconds'],
        MAIN_origin_since_A=origin['new_audited_MCTS_episodes'],
        MAIN_conditions_origin_since_A=origin['new_audited_conditions'],
        first_new_MAIN_batch=ledger['first_new_batch'], first_new_MAIN_task=ledger['first_new_batch']*32,
        B_audit_prefix=ledger['prefix'], initialized_unix=time.time(),
        note='Existing frozen B; no new model copy, no restart or clock reset. Count already accumulated post-B training.')
    protocol = dict(read(Path('artifacts/paired-learning-48h100k-v3-protocol.json')))
    protocol.update(schema='rf-knots-B-C-48h200k-v1',
        purpose='One next stage B->C, without modifying A->B or any training state.',
        baseline='Existing frozen B step2169947; active and independently-audited source origins from its original receipt.',
        gates=dict(minimum_new_checkpointed_active_training_seconds=172800,
            minimum_new_independently_replayed_TRAIN_MCTS_episodes=200000, operator='AND',
            exclude=['downtime','unsaved loss','random','evaluation','draws','intake replay','duplicate shards']),
        panel_reuse='Same protected original32 roots, no builder, new selection or score-adaptation. Sequential descriptive comparison, NOT a fresh independent holdout.',
        candidate='First full durable checkpoint observed by3h monitor meeting BOTH B-relative gates; freeze C before scores; never replace based on results.',
        evaluation=dict(protocol['evaluation'], seeds=[20291023,20291024], arms=['frozen_B','frozen_C']),
        limitation='Repeated synthetic-family panel already examined at A->B; intervals descriptive, no independent-confirmation/universal/production or nonneural-superiority claim.')
    OUT.mkdir()
    atomic(OUT/'baseline-B.json', baseline)
    atomic(OUT/'protocol.json', protocol)
    paths = [AB/'study.json', AB/'baseline.json', AB/'baseline.pt', AB/'candidate.json', AB/'candidate.pt',
        AB/'panel.json', AB/'evaluation/analysis.json', OUT/'baseline-B.json', OUT/'protocol.json',
        Path('scripts/paired_learning_comparison_bc_v1.py'), Path('tests/test_paired_learning_comparison_bc_v1.py'),
        Path('research/471-B-C-48h200k-no-training-reset.md')]
    inputs = {str(p): sha(p) for p in paths}
    for name in ('runtime-pins.json','runtime-v31a-pins.json'):
        p = Path('artifacts/compact-storage-v31')/name
        inputs[str(p)] = sha(p); pins_ok(read(p)['files'])
    atomic(OUT/'study.json', dict(status='FROZEN_B_WAITING_48H_AND_200K', inputs=inputs,
        no_training_restart_or_reset=True, created_unix=time.time()))
    print(gate(), flush=True)


def gate():
    study = read(OUT/'study.json'); pins_ok(study['inputs'])
    pins_ok(read(AB/'study.json')['inputs'])
    for name in ('runtime-pins.json','runtime-v31a-pins.json'):
        pins_ok(read(Path('artifacts/compact-storage-v31')/name)['files'])
    b = read(OUT/'baseline-B.json'); a = read(AB/'baseline.json')
    assert b['checkpoint_sha256'] == B_SHA and sha(Path(b['checkpoint'])) == B_SHA
    ref = read(REF); run = Path(ref['out']); mp = run/'manifest.json'
    mh = sha(mp); manifest = read(mp)
    assert sha(Path(ref['spec'])) == ref['spec_sha256']
    active_a = previous.training_delta(a, run)
    assert sha(mp) == mh and read(REF) == ref, 'concurrent hourly handoff; retry read-only later'
    ledger = episode_ledger(a, b['MAIN_conditions_origin_since_A'])
    assert ledger['prefix'] == b['B_audit_prefix'], 'B source prefix changed'
    assert ledger['before_episodes'] == b['MAIN_origin_since_A']
    active = active_a-b['active_origin_since_A']; episodes = ledger['after_episodes']
    e = manifest['checkpoints'][-1]
    checkpoint = dict(checkpoint=str(run/e['file']), checkpoint_sha256=e['sha256'],
        step=e['step'], contract_sha256=manifest['contract_sha256'])
    assert checkpoint['step'] >= b['step']
    return dict(ready=ready_thresholds(active, episodes), new_checkpointed_active_seconds=active,
        new_audited_MCTS_episodes=episodes, new_audited_conditions=ledger['after_conditions'],
        remaining_active_seconds=max(0.,172800-active), remaining_MAIN_episodes=max(0,200000-episodes),
        optimizer_steps_since_B=e['step']-b['step'], current_run=str(run), checkpoint=checkpoint,
        total_active_seconds_since_A=active_a, total_MAIN_episodes_since_A=ledger['total_audited_episodes'],
        first_counted_MAIN_task=b['first_new_MAIN_task'])


def validate_frozen_c(candidate):
    pins_ok(candidate['inputs'])
    assert candidate['baseline_B_sha256'] == B_SHA
    assert candidate['gates']['ready']
    assert ready_thresholds(candidate['gates']['new_checkpointed_active_seconds'], candidate['gates']['new_audited_MCTS_episodes'])
    full_state(Path(candidate['checkpoint']), candidate)


def freeze_c(g):
    assert g['ready'], 'both gates required'
    assert not (OUT/'candidate-C.json').exists() and not (OUT/'candidate-C.pt').exists(), 'C already frozen; review, no replacement'
    assert shutil.disk_usage('.').free >= 16*2**30
    entry = g['checkpoint']; full_state(Path(entry['checkpoint']), entry)
    target = OUT/'candidate-C.pt'
    with Path(entry['checkpoint']).open('rb') as source, target.open('xb') as dest:
        shutil.copyfileobj(source, dest)
    assert sha(target) == entry['checkpoint_sha256']
    c = dict(entry, checkpoint=str(target), source_checkpoint=entry['checkpoint'],
        baseline_B_sha256=B_SHA, gates=g, inputs={str(OUT/'study.json'):sha(OUT/'study.json')},
        frozen_unix=time.time())
    atomic(OUT/'candidate-C.json', c)
    return c


def leakage_check():
    from freeze_learning_comparison_v3 import inspect, state_id, substantial
    from rf_knots.evidence import UnknotWitness
    ref = read(REF); spec = read(Path(ref['spec']))
    assert sha(Path(ref['spec'])) == ref['spec_sha256']
    groups, states, bank_pins = set(), set(), {}
    for key in ('bank','positive_bank','random_positive_bank'):
        bank = Path(spec[key]); m = read(bank/'manifest.json')
        expected = spec['bank_sha256'] if key == 'bank' else spec[key+'_sha256']
        assert sha(bank/'manifest.json') == expected
        bank_pins[str(bank/'manifest.json')] = expected
        for entry in m.get('paths',m.get('roots',[])):
            path = bank/entry['file']; assert sha(path) == entry['sha256']
            inspect(read(path), groups, states)
    panel = read(AB/'panel.json'); assert len(panel['rows']) == 32
    for row in panel['rows']:
        assert tuple(row['query_group']) not in groups, 'heldout group leaked'
        witness = UnknotWitness.from_dict(row['witness']); witness.verify()
        assert state_id(witness.start.word,witness.start.strands) not in states, 'heldout root leaked'
        for state in [witness.start,*[s.after for s in witness.steps]]:
            if substantial(state.word,state.strands):
                assert state_id(state.word,state.strands) not in states, 'heldout intermediate leaked'
    return dict(status='passed_full_bank_leakage', current_ref=ref, bank_pins=bank_pins,
        panel_sha256=sha(AB/'panel.json'), checked_unix=time.time())


def evaluation(candidate):
    from rf_knots import mcts_loop as M
    panel = read(AB/'panel.json'); b = read(OUT/'baseline-B.json')
    out = OUT/'evaluation'
    assert not out.exists(), 'evaluation already started; no automatic retry'
    out.mkdir()
    atomic(out/'leakage.json', leakage_check())
    actors = {}
    for arm, entry in [('baseline',b),('candidate',candidate)]:
        actors[arm] = policy(dict(file=entry['checkpoint'], sha256=entry['checkpoint_sha256'],
            step=entry['step'], contract_sha256=entry['contract_sha256']))
        assert all(p.device.type == 'cpu' and p.dtype == torch.float32 for obj in actors[arm] for p in obj.parameters())
    for root, row in enumerate(panel['rows']):
        for wi, weight in enumerate((10,1000)):
            for seed in (20291023,20291024):
                order = ['baseline','candidate']
                if hashlib.sha256(f'{root}:{weight}:{seed}'.encode()).digest()[0]%2: order.reverse()
                d = row['instances'][wi]; instance = M.Instance(**{**d,'word':tuple(d['word'])})
                for arm in order:
                    assert shutil.disk_usage('.').free >= 12*2**30
                    actor = b if arm == 'baseline' else candidate
                    result = previous.timed_search(instance,*actors[arm],seed)
                    atomic(out/f'{root:03d}-{weight}-{seed}-{arm}.json',dict(root=root,weight=weight,
                        seed=seed,arm=arm,actor_sha256=actor['checkpoint_sha256'],
                        panel_sha256=sha(AB/'panel.json'),result=result))
    atomic(out/'COMPLETED.json',dict(status='completed_search_needs_paired_analysis',cells=256))
    analyze(candidate)


def analyze(candidate):
    out = OUT/'evaluation'; assert not (out/'analysis.json').exists()
    assert read(out/'COMPLETED.json')['cells'] == 256
    result = {}; b = read(OUT/'baseline-B.json'); ph = sha(AB/'panel.json')
    for weight in (10,1000):
        deltas, joint, resources = [], [], []; wins = ties = losses = 0
        for root in range(32):
            diffs = []
            for seed in (20291023,20291024):
                arms = []
                for arm, actor in [('baseline',b),('candidate',candidate)]:
                    cell = read(out/f'{root:03d}-{weight}-{seed}-{arm}.json')
                    assert (cell['root'],cell['weight'],cell['seed'],cell['arm']) == (root,weight,seed,arm)
                    assert cell['actor_sha256'] == actor['checkpoint_sha256'] and cell['panel_sha256'] == ph
                    r = cell['result']; arms.append(r)
                    resources.append(dict(arm=arm,cpu=r['cpu_seconds'],wall=r['wall_seconds'],
                        simulations=r['actual_simulations'],episodes=len(r['episodes']),
                        neural=r['neural_evaluations'],stop=r['stop_reason']))
                old, new = arms; diffs.append(int(new['solved'])-int(old['solved']))
                key = lambda r:(not r['solved'],r['CC'] if r['solved'] else 0,r['moves'] if r['solved'] else 0)
                wins += key(new)<key(old); ties += key(new)==key(old); losses += key(new)>key(old)
                if old['solved'] and new['solved']: joint.append({k:new[k]-old[k] for k in ('CC','moves','L10','L1000')})
            deltas.append(sum(diffs)/2)
        result[str(weight)] = dict(success_difference=bootstrap(deltas),
            paired_lexicographic=dict(wins=wins,ties=ties,losses=losses),
            success_difference_by_length_band=[float(np.mean(deltas[i*8:(i+1)*8])) for i in range(4)],
            joint_success_pairs=len(joint), conditional_mean_differences={k:float(np.mean([r[k] for r in joint])) if joint else None for k in ('CC','moves','L10','L1000')}, resources=resources)
    atomic(out/'analysis.json',dict(status='completed_B_C_paired_analysis',primary=result['1000']['success_difference'],
        by_objective=result,baseline_B_sha256=B_SHA,candidate_C_sha256=candidate['checkpoint_sha256'],
        limitation=read(OUT/'protocol.json')['limitation'],
        conclusion='positive_descriptive_interval_on_reused_panel' if result['1000']['success_difference']['CI95'][0]>0 else 'inconclusive_null_or_worse'))


def main():
    parser = argparse.ArgumentParser(); modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--initialize',action='store_true'); modes.add_argument('--run-if-ready',action='store_true')
    args = parser.parse_args(); torch.set_num_threads(1)
    if args.initialize:
        initialize(); return
    g = gate(); print(g,flush=True)
    if not args.run_if_ready or not g['ready']: return
    # Existing results or ANY partial launch are never an implicit retry.
    assert not (OUT/'evaluation').exists() and not (OUT/'candidate-C.json').exists(), 'already started/completed; never rerun'
    with (OUT/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (OUT/'candidate-C.json').exists() and not (OUT/'evaluation').exists()
        from check_connected_runtime_v30a import verify_started
        from check_connected_learning_live_v30 import check
        live = check(); state = read(Path('artifacts/connected-learning-live-v30/state.json'))
        verify_started(live['LIVE'],live['durable'],state['status'],2169947)
        candidate = freeze_c(g); validate_frozen_c(candidate)
        evaluation(candidate)


if __name__ == '__main__': main()
