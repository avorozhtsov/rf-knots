"""Train one no-KL candidate from F and compare on a score-blind validation panel."""
import copy
import hashlib
import os
import random
from dataclasses import replace
from pathlib import Path

import torch
import kl_aux_effects_v2 as matched
from ef_comparison_core_v1 import validate_result
from evaluate_embedding_cost_search import query_instance
from freeze_learning_comparison_v3 import inspect, state_id, substantial
from rf_knots.conjugate_witnesses import conjugate_witness
from rf_knots.embedding_replay_corpus import invariants, owner
from verified_reduction_search_v28 import search

OUT = Path("artifacts/F-no-KL-validation-pilot-v1")
SOURCE_PLAN = Path("artifacts/F-KL-aux-effects-v1/PLAN-v2.json")
SOURCE_SHA = "652d4074138c7f44b20abd06dc8729fc6cd395c9cdd3937974df363d15ecc398"
GENERATOR_SEED = 20261122001
SEARCH_SEEDS = (20261122, 20261123)
UPDATE_COUNT = 128

def panel(settings):
    ownership = matched.learner.rollout.ownership
    registry = ownership.get_registry(settings)
    groups = set(registry["groups"])
    states = {state_id(w, n) for w, n in registry["states"]}
    for key in ("bank", "positive_bank", "random_positive_bank"):
        bank = Path(settings[key])
        manifest = matched.read(bank / "manifest.json")
        for entry in manifest.get("paths", manifest.get("roots", [])):
            path = bank / entry["file"]
            assert matched.sha(path) == entry["sha256"]
            inspect(matched.read(path), groups, states)
    bands = [[] for _ in range(4)]
    limits = ((20, 64), (65, 96), (97, 128), (129, 192))
    for index in range(32000):
        witness = conjugate_witness(GENERATOR_SEED, index, max_strands=20, min_depth=8, max_depth=60)
        length = len(witness.start.word)
        band = next((i for i, (lo, hi) in enumerate(limits) if lo <= length <= hi), None)
        if band is None or len(bands[band]) == 4:
            continue
        fp = invariants(witness.start.word, witness.start.strands)
        group = (fp[0], abs(fp[1]))
        if owner(fp) != "validation" or group in groups:
            continue
        ids = {state_id(witness.start.word, witness.start.strands)}
        ids.update(state_id(s.word, s.strands) for s in (x.after for x in witness.steps)
                   if substantial(s.word, s.strands))
        if ids & states:
            continue
        witness.verify()
        instance, fits = query_instance(index, witness, witness_caps=True)
        assert fits
        bands[band].append(dict(index=index, group=group, witness=witness.to_dict(),
                                instances=[replace(instance, cc_weight=w).to_dict() for w in (10, 1000)]))
        groups.add(group)
        states.update(ids)
        if all(len(items) == 4 for items in bands):
            return [row for items in bands for row in items]
    raise ValueError(f"Validation supply exhausted: {[len(items) for items in bands]}")

def run():
    os.chdir(matched.BASE)
    read, sha, publish = matched.read, matched.sha, matched.publish
    assert sha(SOURCE_PLAN) == SOURCE_SHA
    original = read(SOURCE_PLAN)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    f, settings, order = matched.settings()
    draws = matched.draws(order, f["step"])
    assert draws == original["draws"] and len(draws) == UPDATE_COUNT
    print("Building validation panel before training and scoring", flush=True)
    rows = panel(settings)
    schedule = []
    for root in range(len(rows)):
        for weight_index in (1, 0):
            for seed_index, seed in enumerate(SEARCH_SEEDS):
                arms = ("F", "noKL") if (root + weight_index + seed_index) % 2 == 0 else ("noKL", "F")
                schedule.extend((root, weight_index, seed, arm) for arm in arms)
    plan = dict(parent=f, draws=draws, rows=rows, schedule=schedule,
                search_cpu_seconds=30, simulations=4096, validation_generator_seed=GENERATOR_SEED,
                kl_weight=0, auxiliary_weight=.1, acceptance="both solved counts nondecreasing and at least one increasing",
                implementation_sha256=sha(__file__), learner_sha256=sha(matched.learner.__file__))
    publish(OUT / "PROTOCOL.json", plan)
    protocol_sha = sha(OUT / "PROTOCOL.json")
    print(f"Validation frozen: {len(rows)} roots, {len(schedule)} matched cells", flush=True)

    saved = torch.load(f["checkpoint"], map_location="cpu", weights_only=False)
    from connected_learning_supervisor_v30 import finite
    finite(saved)
    matched.prior.setup_training()
    learner = matched.learner
    base = learner.base
    net, objective = base.load_actor()
    net.encoder.graph_rounds = 2
    head = base.AuxiliaryCostHead()
    for key, model in (("model", net), ("objective", objective), ("auxiliary_head", head)):
        model.load_state_dict(saved[key], strict=True)
        assert matched.exact_tree(saved[key], model.state_dict())
    optimizer = torch.optim.AdamW([*net.parameters(), *objective.parameters(), *head.parameters()])
    optimizer.load_state_dict(copy.deepcopy(saved["optimizer"]))
    assert len(optimizer.state) == 71 and matched.exact_tree(saved["optimizer"], optimizer.state_dict())
    learner.configure(kl_weight=0., aux_weight=.1)
    learner.initialize(settings, saved)
    assert learner.EMA_F == saved["metrics"]["balance_ema_f"]
    random.setstate(saved["rng"])
    torch.set_rng_state(saved["torch_rng"])
    metrics = []
    for n, draw in enumerate(draws, 1):
        matched.guard()
        root, group, index = matched.generic.selected_group(order, draw["step"])
        m = learner.train_step(net, objective, head, optimizer, group, draw["step"])
        learner.numerical_gate(m)
        assert (root["root_index"], index) == (draw["F_root"], draw["F_group"])
        assert (m["positive_admitted_path_id"], m["positive_sampling_source"]) == (draw["path_id"], draw["source"])
        assert not m["teacher_forward_enabled"] and m["rollout_retention_KL"] == 0
        metrics.append({k: v for k, v in m.items() if k != "connected_consumption"})
        if n % 16 == 0:
            publish(OUT / f"train-{n:03}.json", dict(updates=n, protocol_sha256=protocol_sha))
            print(f"Training {n}/{len(draws)}", flush=True)
    candidate = OUT / "candidate.pt"
    state = dict(step=f["step"] + len(draws), model=net.state_dict(), objective=objective.state_dict(),
                 auxiliary_head=head.state_dict(), optimizer=optimizer.state_dict(), rng=random.getstate(),
                 torch_rng=torch.get_rng_state(), metrics=m, protocol_sha256=protocol_sha,
                 sampler_next_step=f["step"] + len(draws), device="cpu")
    finite(state)
    with candidate.open("xb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    publish(OUT / "CANDIDATE.json", dict(step=state["step"], checkpoint=str(candidate),
                                        sha256=sha(candidate), protocol_sha256=protocol_sha, updates=metrics))
    from run_continuous_train_mcts_v1 import policy
    models = {"F": policy(dict(file=f["checkpoint"], sha256=f["checkpoint_sha256"],
                               step=f["step"], contract_sha256=f["contract_sha256"])),
              "noKL": (net.eval(), objective.eval())}
    (OUT / "cells").mkdir()
    counts = {arm: {"10": 0, "1000": 0} for arm in models}
    for number, (root, wi, seed, arm) in enumerate(schedule):
        matched.guard()
        raw = rows[root]["instances"][wi]
        instance = learner.M.Instance(**{**raw, "word": tuple(raw["word"])})
        result = search(instance, *models[arm], seed, cpu_seconds=30., simulations=4096)
        validate_result(result, instance, replay=True)
        publish(OUT / "cells" / f"{number:03}.json",
                dict(root=root, weight=instance.cc_weight, seed=seed, arm=arm,
                     protocol_sha256=protocol_sha, result=result))
        counts[arm][str(instance.cc_weight)] += int(result["solved"])
        print(f"Validation {number+1}/{len(schedule)}", flush=True)
    matched.protected()
    delta = {w: counts["noKL"][w] - counts["F"][w] for w in ("10", "1000")}
    accept = min(delta.values()) >= 0 and max(delta.values()) > 0
    publish(OUT / "COMPLETED.json", dict(protocol_sha256=protocol_sha, counts=counts, delta=delta,
                                         accept_on_validation=accept, cells=len(schedule),
                                         candidate_sha256=sha(candidate)))

if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        matched.publish(OUT / "FAILED.json", {"error": repr(error)})
        raise
