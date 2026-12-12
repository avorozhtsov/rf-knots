"""Resume only the missing cells of the interrupted first no-KL week's final test."""
import argparse
import json
import os
import shutil
from pathlib import Path

import resume_no_kl_week_v2_v2 as selection

week, source = selection.week, selection.OUT
m = week.m
out = Path("artifacts/F-no-KL-week-v2-final-recovery-v2")
prior_attempt = Path("artifacts/F-no-KL-week-v2-final-recovery-v1")
arms = ("parent", "candidate")


def cells(rows, seeds, block):
    for root, row in enumerate(rows):
        for wi in (1, 0):
            for si, seed in enumerate(seeds):
                for arm in (arms[::-1] if (root + wi + si) % 2 else arms):
                    yield f"{block}-{root:02d}-{wi}-{si}-{arm}.json", root, row["instances"][wi], seed, arm


def verify_cell(path, root, raw, seed, arm, replay=False):
    cell = m.read(path)
    assert (cell["root"], cell["weight"], cell["seed"], cell["arm"]) == (root, raw["cc_weight"], seed, arm), path
    instance = m.learner.M.Instance(**{**raw, "word": tuple(raw["word"])}) if replay else None
    return week.pilot.validate_result(cell["result"], instance, replay=replay)["solved"]


def tally(directory, schedule):
    assert {file.name for file in directory.glob(f"{schedule[0][0].split('-')[0]}-*.json")} == {row[0] for row in schedule}
    counts = {arm: dict.fromkeys(week.WEIGHTS, 0) for arm in arms}
    for name, root, raw, seed, arm in schedule:
        counts[arm][str(raw["cc_weight"])] += verify_cell(directory / name, root, raw, seed, arm)
    return counts


def audit():
    for name, digest in {'FAILED.json': '5dc85acb4b7670d427bab7272135d1ccca497df33bb601e0105a4703ae45f45d', 'OS_EXIT.json': '648d0c37ab5a8686eee161d506c723a500a3ebf23157904697cc9e35637bd549', 'WORKER_STARTED.json': '78363cbe5bb7598d529157b910867b66df30704082b0c75ec970e997068b3b3a'}.items():
        assert m.sha(prior_attempt / name) == digest
    old_started, old_exit = (m.read(prior_attempt / name) for name in ("WORKER_STARTED.json", "OS_EXIT.json"))
    assert old_exit == {"pid": old_started["pid"], "parent": old_started["parent"], "raw_wait_status": 256, "exit_code": 1}
    assert m.read(prior_attempt / "FAILED.json") == {"error": "AssertionError('16 GiB launch floor')"}
    assert not (prior_attempt / "final-test").exists()
    protocol, _, _, _ = selection.make_resume_state()
    ended, started = (m.read(source / name) for name in ("OS_EXIT.json", "WORKER_STARTED.json"))
    assert ended == {"pid": started["pid"], "parent": started["parent"], "raw_wait_status": 256, "exit_code": 1}
    assert m.read(source / "FAILED.json") == {"error": "ValueError('12GiB disk floor')"}
    assert not (source / "COMPLETED.json").exists()
    completion = m.read(source / "SELECTION_COMPLETE.json")
    current = protocol["initial"]
    assert completion["initial"] == current and m.sha(current["checkpoint"]) == current["sha256"]
    plan = week.verify_pilot()[0]
    rows = plan["rows"]
    assert len(rows) == protocol["validation_roots"] == 16
    cursor = protocol["first_data_cursor"]
    decisions = accepted = 0
    persisted = []
    for base, numbers in ((selection.ORIGINAL, range(1, 55)), (source, range(57, 103))):
        for n in numbers:
            directory = base / f"round-{n:03}"
            started, train, decision = (m.read(directory / name) for name in ("STARTED.json", "TRAIN.json", "DECISION.json"))
            if n == 57:
                cursor += 2 * week.UPDATE_COUNT
            assert started["parent"] == decision["parent"] == current
            assert started["data_cursor"] == cursor and decision["next_data_cursor"] == cursor + week.UPDATE_COUNT
            assert train["kl_weight"] == 0 and train["step"] == current["step"] + week.UPDATE_COUNT
            assert len(train["draws"]) == week.UPDATE_COUNT
            for offset, draw in enumerate(train["draws"]):
                assert (draw["step"], draw["data_step"]) == (current["step"] + offset, cursor + offset)
            seeds = [202612000 + n * 8 + i for i in range(4)]
            assert started["seeds"] == seeds
            counts = tally(directory, list(cells(rows, seeds[:2], "validation")))
            assert counts == decision["preliminary"]
            delta, accept = week.decide(counts)
            confirmed = accept and max(delta.values()) == 1
            assert decision["confirmation"] is confirmed
            if confirmed:
                extra = tally(directory, list(cells(rows, seeds[2:], "confirmation")))
                counts = {a: {w: counts[a][w] + extra[a][w] for w in week.WEIGHTS} for a in arms}
                delta, accept = week.decide(counts)
            else:
                assert not list(directory.glob("confirmation-*.json"))
            assert decision["counts"] == counts and decision["delta"] == delta and decision["accepted"] is accept
            assert protocol["start"] <= decision["time"] <= completion["time"] <= protocol["deadline"]
            if accept:
                current = decision["retained"]
                assert Path(current["checkpoint"]) == directory / "accepted.pt"
                assert train["step"] == current["step"] and m.sha(current["checkpoint"]) == current["sha256"]
                accepted += 1
            else:
                assert decision["retained"] == current and not (directory / "accepted.pt").exists()
            cursor = decision["next_data_cursor"]
            decisions += 1
    assert (decisions, accepted, current) == (completion["rounds"], completion["accepted"], completion["final"])
    rows = m.read(selection.ORIGINAL / "FINAL_TEST_PANEL.json")["rows"]
    assert len(rows) == 16
    schedule = list(cells(rows, (20261129002, 20261129003), "test"))
    previous = source / "final-test"
    existing = {p.name for p in previous.iterdir()}
    assert len(existing) == 13 and existing == {row[0] for row in schedule[:len(existing)]}
    for name, root, raw, seed, arm in schedule[:len(existing)]:
        path = previous / name
        verify_cell(path, root, raw, seed, arm, replay=True)
        persisted.append((path, m.sha(path)))
    proof = dict(initial=completion["initial"], final=current, accepted=accepted, decisions=decisions,
                 next_data_cursor=cursor, original_cells={p.name: sha for p, sha in persisted},
                 selection_complete_sha256=m.sha(source / "SELECTION_COMPLETE.json"),
                 final_test_panel_sha256=m.sha(selection.ORIGINAL / "FINAL_TEST_PANEL.json"))
    return protocol, proof, schedule, persisted


def launch_floor():
    assert shutil.disk_usage(m.BASE).free >= 16 * 1024**3, "16 GiB launch floor"


def run(check):
    week.torch.set_num_threads(1)
    week.torch.set_num_interop_threads(1)
    m.protected()
    protocol, proof, schedule, prior = audit()
    print(json.dumps(proof), flush=True)
    if check:
        return
    launch_floor()
    f, _, _ = m.settings()
    assert f["source_ref"]["spec_sha256"] == protocol["source_spec_sha256"]
    m.prior.setup_training()
    m.learner.configure(kl_weight=0., aux_weight=.1)
    models = {}
    for arm, entry in zip(arms, (proof["initial"], proof["final"]), strict=True):
        assert m.sha(entry["checkpoint"]) == entry["sha256"]
        saved = week.torch.load(entry["checkpoint"], map_location="cpu", weights_only=False)
        assert saved["step"] == entry["step"]
        net, objective, _, _ = week.restore(saved)
        models[arm] = net.eval(), objective.eval()
    launch_floor()
    directory = out / "final-test"
    directory.mkdir()
    m.publish(out / "AUDIT.json", proof)
    for path, digest in prior:
        data = path.read_bytes()
        with (directory / path.name).open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        assert m.sha(directory / path.name) == digest
    for name, root, raw, seed, arm in schedule[len(prior):]:
        m.guard()
        instance = m.learner.M.Instance(**{**raw, "word": tuple(raw["word"])})
        result = week.pilot.search(instance, *models[arm], seed, cpu_seconds=30., simulations=4096)
        week.pilot.validate_result(result, instance, replay=True)
        m.publish(directory / name, dict(root=root, weight=raw["cc_weight"], seed=seed, arm=arm, result=result))
        print(name, flush=True)
    counts = tally(directory, schedule)
    for path, digest in prior:
        assert m.sha(path) == digest == m.sha(directory / path.name)
    m.protected()
    m.publish(directory / "RESULT.json", dict(initial=proof["initial"], final=proof["final"], counts=counts, delta=week.decide(counts)[0]))
    m.publish(out / "COMPLETED.json", dict(retained=proof["final"], resumed_cells=len(schedule)-len(prior),
                                          original_cells=len(prior), result_sha256=m.sha(directory / "RESULT.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        if not args.check:
            launch_floor()
        run(args.check)
    except Exception as error:
        if not args.check:
            m.publish(out / "FAILED.json", dict(error=repr(error)))
        raise
