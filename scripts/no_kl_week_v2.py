"""Seven-day training and paired selection from the verified F pilot."""
import copy
import json
import os
import random
import sys
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
import no_kl_validation_pilot_v1 as pilot
from connected_learning_supervisor_v30 import finite
from evaluate_embedding_cost_search import query_instance
from freeze_learning_comparison_v3 import inspect, state_id, substantial
from rf_knots.conjugate_witnesses import conjugate_witness
from rf_knots.embedding_replay_corpus import invariants, owner

m = pilot.matched
OUT = Path("artifacts/F-no-KL-week-v2")
PILOT = pilot.OUT
DURATION = 7 * 86400
UPDATE_COUNT = 128
WEIGHTS = ("10", "1000")


def decide(counts):
    delta = {w: counts["candidate"][w] - counts["parent"][w] for w in WEIGHTS}
    return delta, min(delta.values()) >= 0 and max(delta.values()) > 0


def verify_pilot():
    planfile = PILOT / "PROTOCOL.json"
    plan, done = m.read(planfile), m.read(PILOT / "COMPLETED.json")
    started, ended = (m.read(PILOT / name) for name in ("WORKER_STARTED.json", "OS_EXIT.json"))
    assert ended["exit_code"] == ended["raw_wait_status"] == 0
    assert all(started[k] == ended[k] for k in ("pid", "parent"))
    assert not (PILOT / "FAILED.json").exists()
    assert done["protocol_sha256"] == m.sha(planfile)
    candidate = m.read(PILOT / "CANDIDATE.json")
    assert candidate["sha256"] == done["candidate_sha256"] == m.sha(PILOT / "candidate.pt")
    schedule = plan["schedule"]
    assert len(schedule) == len({tuple(row) for row in schedule}) == done["cells"] == 128
    assert len(list((PILOT / "cells").glob("*.json"))) == 128
    counts = {arm: {w: 0 for w in WEIGHTS} for arm in ("F", "noKL")}
    for number, (root, wi, seed, arm) in enumerate(schedule):
        c = m.read(PILOT / "cells" / f"{number:03}.json")
        weight = (10, 1000)[wi]
        assert (c["root"], c["weight"], c["seed"], c["arm"]) == (root, weight, seed, arm)
        assert c["protocol_sha256"] == done["protocol_sha256"]
        pilot.validate_result(c["result"])
        counts[arm][str(weight)] += int(c["result"]["solved"])
    delta, accept = decide({"parent": counts["F"], "candidate": counts["noKL"]})
    assert (counts, delta, accept) == (done["counts"], done["delta"], done["accept_on_validation"])
    return plan, done


def restore(saved):
    base = m.learner.base
    net, objective = base.load_actor()
    net.encoder.graph_rounds = 2
    head = base.AuxiliaryCostHead()
    for name, model in zip(("model", "objective", "auxiliary_head"), (net, objective, head), strict=True):
        model.load_state_dict(saved[name], strict=True)
        assert m.exact_tree(saved[name], model.state_dict())
    optimizer = torch.optim.AdamW([*net.parameters(), *objective.parameters(), *head.parameters()])
    optimizer.load_state_dict(copy.deepcopy(saved["optimizer"]))
    assert len(optimizer.state) == 71 and m.exact_tree(saved["optimizer"], optimizer.state_dict())
    random.setstate(saved["rng"])
    torch.set_rng_state(saved["torch_rng"])
    return net, objective, head, optimizer


def train(saved, order, cursor, directory):
    learner = m.learner
    net, objective, head, optimizer = restore(saved)
    learner.EMA_F = saved["metrics"]["balance_ema_f"]
    learner.COUNTS = copy.deepcopy(saved["metrics"]["connected_consumption"])
    select = learner.sampler.select
    draws = []
    for offset in range(UPDATE_COUNT):
        m.guard()
        data_step = cursor + offset
        step = saved["step"] + offset
        root, group, index = m.generic.selected_group(order, data_step)
        with patch.object(learner.sampler, "select", lambda _: select(data_step)):
            metrics = learner.train_step(net, objective, head, optimizer, group, step)
        learner.numerical_gate(metrics)
        assert metrics["KL_weight"] == 0 and not metrics["teacher_forward_enabled"]
        assert metrics["rollout_retention_KL"] == 0 and metrics["auxiliary_cost_weight"] == .1
        draws.append(dict(step=step, data_step=data_step, root=root["root_index"], group=index,
                          path=metrics["positive_admitted_path_id"], source=metrics["positive_sampling_source"]))
        if (offset + 1) % 32 == 0:
            print(directory.name, "updates", offset + 1, flush=True)
    state = dict(step=saved["step"] + UPDATE_COUNT, model=net.state_dict(),
                 objective=objective.state_dict(), auxiliary_head=head.state_dict(),
                 optimizer=optimizer.state_dict(), rng=random.getstate(),
                 torch_rng=torch.get_rng_state(), metrics=metrics, device="cpu")
    finite(state)
    m.publish(directory / "TRAIN.json", dict(draws=draws, step=state["step"], kl_weight=0))
    return state, (net.eval(), objective.eval())


def evaluate(rows, seeds, models, destination, block):
    counts = {arm: {w: 0 for w in WEIGHTS} for arm in models}
    for root, row in enumerate(rows):
        for wi in (1, 0):
            raw = row["instances"][wi]
            instance = m.learner.M.Instance(**{**raw, "word": tuple(raw["word"])})
            for si, seed in enumerate(seeds):
                arms = tuple(models)
                if (root + wi + si) % 2:
                    arms = arms[::-1]
                for arm in arms:
                    m.guard()
                    result = pilot.search(instance, *models[arm], seed, cpu_seconds=30., simulations=4096)
                    pilot.validate_result(result, instance, replay=True)
                    m.publish(destination / f"{block}-{root:02d}-{wi}-{si}-{arm}.json",
                              dict(root=root, weight=instance.cc_weight, seed=seed, arm=arm, result=result))
                    counts[arm][str(instance.cc_weight)] += int(result["solved"])
    return counts


def save_checkpoint(directory, state):
    path = directory / "accepted.pt"
    with path.open("xb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    return {"checkpoint": str(path), "sha256": m.sha(path), "step": state["step"]}


def build_final_panel(settings, validation_rows):
    ownership = m.learner.rollout.ownership
    registry = ownership.get_registry(settings)
    groups = set(registry["groups"])
    states = {state_id(w, n) for w, n in registry["states"]}
    for key in ("bank", "positive_bank", "random_positive_bank"):
        bank = Path(settings[key])
        manifest = m.read(bank / "manifest.json")
        for entry in manifest.get("paths", manifest.get("roots", [])):
            path = bank / entry["file"]
            assert m.sha(path) == entry["sha256"]
            inspect(m.read(path), groups, states)
    for row in validation_rows:
        groups.add(tuple(row["group"]))
        inspect(row["witness"], groups, states)
    bands = [[] for _ in range(4)]
    limits = ((20, 64), (65, 96), (97, 128), (129, 192))
    for index in range(32000):
        witness = conjugate_witness(20261129001, index, max_strands=20, min_depth=8, max_depth=60)
        length = len(witness.start.word)
        band = next((i for i, (lo, hi) in enumerate(limits) if lo <= length <= hi), None)
        if band is None or len(bands[band]) == 4:
            continue
        fp = invariants(witness.start.word, witness.start.strands)
        group = (fp[0], abs(fp[1]))
        if owner(fp) != "test" or group in groups:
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

def final_test(rows, initial, current):
    directory = OUT / "final-test"
    directory.mkdir()
    models = {}
    for label, entry in (("parent", initial), ("candidate", current)):
        assert m.sha(entry["checkpoint"]) == entry["sha256"]
        saved = torch.load(entry["checkpoint"], map_location="cpu", weights_only=False)
        net, objective, _, _ = restore(saved)
        models[label] = (net.eval(), objective.eval())
    counts = evaluate(rows, (20261129002, 20261129003), models, directory, "test")
    delta, _ = decide(counts)
    m.publish(directory / "RESULT.json", dict(initial=initial, final=current, counts=counts, delta=delta))


def run():
    os.chdir(m.BASE)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan, done = verify_pilot()
    m.publish(OUT / "PILOT_VERIFIED.json", done)
    f, settings, order = m.settings()
    m.prior.setup_training()
    m.learner.configure(kl_weight=0., aux_weight=.1)
    initial = dict(checkpoint=f["checkpoint"], sha256=f["checkpoint_sha256"], step=f["step"])
    if done["accept_on_validation"]:
        initial = {k: m.read(PILOT / "CANDIDATE.json")[k] for k in ("checkpoint", "sha256", "step")}
    current = initial.copy()
    cursor = f["step"] + UPDATE_COUNT
    rows = plan["rows"]
    print("Freezing final test before round one", flush=True)
    test_rows = build_final_panel(settings, rows)
    m.publish(OUT / "FINAL_TEST_PANEL.json", {"rows": test_rows})
    start = time.time()
    deadline = start + DURATION
    m.publish(OUT / "PROTOCOL.json", dict(start=start, deadline=deadline, initial=initial,
              pilot_protocol_sha256=done["protocol_sha256"], updates=UPDATE_COUNT,
              first_data_cursor=cursor, validation_roots=len(rows), cpu_seconds_per_cell=30,
              marginal_confirmation="one additional paired block for preliminary gains of one solution; apply same rule to pooled counts",
              kl=0, auxiliary=.1, final_test_seed=20261129001,
              source_spec_sha256=f["source_ref"]["spec_sha256"], script_sha256=m.sha(__file__)))
    index = 0
    accepted = 0
    while time.time() < deadline - 3 * 3600:
        index += 1
        directory = OUT / f"round-{index:03d}"
        directory.mkdir()
        assert m.sha(current["checkpoint"]) == current["sha256"]
        saved = torch.load(current["checkpoint"], map_location="cpu", weights_only=False)
        assert saved["step"] == current["step"]
        seeds = tuple(202612000 + index * 8 + i for i in range(4))
        m.publish(directory / "STARTED.json", dict(parent=current, data_cursor=cursor, seeds=seeds))
        print("Starting", directory.name, "from", current["step"], "data cursor", cursor, flush=True)
        state, candidate = train(saved, order, cursor, directory)
        cursor += UPDATE_COUNT
        parent, objective, _, _ = restore(saved)
        models = {"parent": (parent.eval(), objective.eval()), "candidate": candidate}
        counts = evaluate(rows, seeds[:2], models, directory, "validation")
        delta, accept = decide(counts)
        confirmed = accept and max(delta.values()) == 1
        preliminary = copy.deepcopy(counts)
        if confirmed:
            extra = evaluate(rows, seeds[2:], models, directory, "confirmation")
            for arm in counts:
                for weight in WEIGHTS:
                    counts[arm][weight] += extra[arm][weight]
            delta, accept = decide(counts)
        if time.time() >= deadline:
            m.publish(directory / "EXPIRED.json", dict(counts=counts, delta=delta, retained=current))
            break
        previous = current
        if accept:
            current = save_checkpoint(directory, state)
            accepted += 1
        m.publish(directory / "DECISION.json", dict(parent=previous, retained=current,
                  next_data_cursor=cursor, preliminary=preliminary, counts=counts, delta=delta,
                  accepted=accept, confirmation=confirmed, time=time.time()))
        print(directory.name, "accepted" if accept else "rejected", delta, flush=True)
    m.protected()
    m.publish(OUT / "SELECTION_COMPLETE.json", dict(rounds=index, accepted=accepted,
              initial=initial, final=current, time=time.time()))
    final_test(test_rows, initial, current)
    m.protected()
    m.publish(OUT / "COMPLETED.json", dict(rounds=index, accepted=accepted, final=current,
              deadline=deadline, time=time.time()))


if __name__ == "__main__":
    if "--verify-pilot" in sys.argv:
        print(json.dumps(verify_pilot()[1]))
    else:
        try:
            run()
        except Exception as error:
            m.publish(OUT / "FAILED.json", {"error": repr(error)})
            raise
