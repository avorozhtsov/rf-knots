"""Resume the disk-interrupted no-KL week from the last accepted full checkpoint."""
import copy
import os
import shutil
import sys
import time
from pathlib import Path

import no_kl_week_v2 as week

m = week.m
ORIGINAL = week.OUT
PREVIOUS_RECOVERY = Path("artifacts/F-no-KL-week-v2-recovery-v1")
OUT = Path("artifacts/F-no-KL-week-v2-recovery-v2")
LAST_INTERRUPTED = 56
FAILED_ROUND = 55
PINS = {
    ORIGINAL / "PROTOCOL.json": "37a3b12a037fcef334017c1fa1870a1506ac41d535951ff32e07c7ed64b738b1",
    ORIGINAL / "FINAL_TEST_PANEL.json": "93651a2275a81a31803491994965add37613b87b51380d5c38d657577127d6d3",
    ORIGINAL / "FAILED.json": "447471cd16d4852d39716b4e5f7cad0325c97868595def307dc7760030a51f08",
    ORIGINAL / "OS_EXIT.json": "7de5858f8d907b1e9cfde75592c60c57497b81b95424c83f90d0f7da3a92e445",
    PREVIOUS_RECOVERY / "FAILED.json": "447471cd16d4852d39716b4e5f7cad0325c97868595def307dc7760030a51f08",
    PREVIOUS_RECOVERY / "OS_EXIT.json": "9ea0d198e3556efee0a48a5260319aa000cc392584d1062cb95b85bcb63c454b",
    PREVIOUS_RECOVERY / "RECOVERY_STARTED.json": "214f48a471e397fd6e8bb9af8ececdcbfe29196e2b5874244689a02ee188696b",
    PREVIOUS_RECOVERY / "round-056" / "STARTED.json": "8f1747a4ef1260e91061f7e2d972c7aa5723cca09e335abe86a0d4de976f2b4c",
    PREVIOUS_RECOVERY / "round-056" / "TRAIN.json": "65689489f4925ba67fed9a4f3bc29eb1859bb833ca75dfea816cbdc7f3c4873b",
    Path(week.__file__): "cbc91b8460f967ca4993f4a90f7b90b7848960d5811783b1612d164764ad4fc1",
}


def make_resume_state():
    for path, digest in PINS.items():
        assert m.sha(path) == digest, path
    protocol = m.read(ORIGINAL / "PROTOCOL.json")
    last_done = m.read(ORIGINAL / "round-054" / "DECISION.json")
    interrupted = ORIGINAL / "round-055"
    started = m.read(interrupted / "STARTED.json")
    train = m.read(interrupted / "TRAIN.json")
    current = last_done["retained"]
    assert current["sha256"] == "f7cac984a8de6dbb94da752b5ed4d574cac69de88d430a4b01689b376e813447"
    assert m.sha(current["checkpoint"]) == current["sha256"]
    assert started["parent"] == current
    assert started["data_cursor"] == last_done["next_data_cursor"] == 4513320
    assert train["kl_weight"] == 0 and train["step"] == current["step"] + week.UPDATE_COUNT
    assert not (interrupted / "DECISION.json").exists()
    assert not (interrupted / "accepted.pt").exists()
    assert len(list(interrupted.glob("validation-*.json"))) == 88
    assert not list(interrupted.glob("confirmation-*.json"))
    accepted = sum(m.read(ORIGINAL / f"round-{n:03}" / "DECISION.json")["accepted"]
                   for n in range(1, FAILED_ROUND))
    assert accepted == 12
    assert {p.name for p in PREVIOUS_RECOVERY.glob("round-*")} == {"round-056"}
    second_partial = PREVIOUS_RECOVERY / "round-056"
    second_started = m.read(second_partial / "STARTED.json")
    assert second_started["parent"] == current
    assert second_started["data_cursor"] == started["data_cursor"] + week.UPDATE_COUNT
    assert not (second_partial / "DECISION.json").exists()
    assert not (second_partial / "accepted.pt").exists()
    assert len(list(second_partial.glob("validation-*.json"))) == 15
    assert not list(second_partial.glob("confirmation-*.json"))
    return protocol, current, second_started["data_cursor"] + week.UPDATE_COUNT, accepted


def run(check_only):
    os.chdir(m.BASE)
    assert shutil.disk_usage(m.BASE).free >= 16 * 1024**3, "16 GiB launch floor"
    week.torch.set_num_threads(1)
    week.torch.set_num_interop_threads(1)
    protocol, current, cursor, accepted = make_resume_state()
    deadline = protocol["deadline"]
    assert time.time() < deadline - 3 * 3600, "original selection window closed"
    pilot_plan, pilot_result = week.verify_pilot()
    assert pilot_result["protocol_sha256"] == protocol["pilot_protocol_sha256"]
    f, _, order = m.settings()
    assert f["source_ref"]["spec_sha256"] == protocol["source_spec_sha256"]
    initial = protocol["initial"]
    assert (f["checkpoint"], f["checkpoint_sha256"], f["step"]) == (
        initial["checkpoint"], initial["sha256"], initial["step"])
    m.prior.setup_training()
    m.learner.configure(kl_weight=0., aux_weight=.1)
    saved = week.torch.load(current["checkpoint"], map_location="cpu", weights_only=False)
    assert saved["step"] == current["step"]
    week.restore(saved)
    if check_only:
        print("Verified resume checkpoint, 71 AdamW states, pilots and frozen inputs.", flush=True)
        return

    assert shutil.disk_usage(m.BASE).free >= 16 * 1024**3, "16 GiB launch floor"
    rows = pilot_plan["rows"]
    test_rows = m.read(ORIGINAL / "FINAL_TEST_PANEL.json")["rows"]
    assert len(rows) == len(test_rows) == protocol["validation_roots"]
    m.publish(OUT / "RECOVERY_STARTED.json", dict(
        original=str(ORIGINAL), start=protocol["start"], deadline=deadline,
        original_decisions=54, accepted=accepted, retained=current, skipped_rounds=[FAILED_ROUND, LAST_INTERRUPTED],
        skip_reason="Neither interrupted validation had a saved candidate or decision.",
        next_round=LAST_INTERRUPTED + 1, next_data_cursor=cursor,
        input_sha256={str(path): digest for path, digest in PINS.items()}))

    index = LAST_INTERRUPTED
    decisions = FAILED_ROUND - 1
    while time.time() < deadline - 3 * 3600:
        index += 1
        directory = OUT / f"round-{index:03}"
        directory.mkdir()
        assert m.sha(current["checkpoint"]) == current["sha256"]
        saved = week.torch.load(current["checkpoint"], map_location="cpu", weights_only=False)
        assert saved["step"] == current["step"]
        seeds = tuple(202612000 + index * 8 + i for i in range(4))
        m.publish(directory / "STARTED.json", dict(parent=current, data_cursor=cursor, seeds=seeds))
        print("Starting", directory.name, "from", current["step"], "data cursor", cursor, flush=True)
        state, candidate = week.train(saved, order, cursor, directory)
        cursor += week.UPDATE_COUNT
        parent, objective, _, _ = week.restore(saved)
        models = {"parent": (parent.eval(), objective.eval()), "candidate": candidate}
        counts = week.evaluate(rows, seeds[:2], models, directory, "validation")
        delta, accept = week.decide(counts)
        confirmed = accept and max(delta.values()) == 1
        preliminary = copy.deepcopy(counts)
        if confirmed:
            extra = week.evaluate(rows, seeds[2:], models, directory, "confirmation")
            for arm in counts:
                for weight in week.WEIGHTS:
                    counts[arm][weight] += extra[arm][weight]
            delta, accept = week.decide(counts)
        if time.time() >= deadline:
            m.publish(directory / "EXPIRED.json", dict(counts=counts, delta=delta, retained=current))
            break
        previous = current
        if accept:
            current = week.save_checkpoint(directory, state)
            accepted += 1
        m.publish(directory / "DECISION.json", dict(parent=previous, retained=current,
                  next_data_cursor=cursor, preliminary=preliminary, counts=counts, delta=delta,
                  accepted=accept, confirmation=confirmed, time=time.time()))
        decisions += 1
        print(directory.name, "accepted" if accept else "rejected", delta, flush=True)

    m.protected()
    m.publish(OUT / "SELECTION_COMPLETE.json", dict(rounds=decisions, accepted=accepted,
              initial=initial, final=current, time=time.time()))
    week.OUT = OUT
    week.final_test(test_rows, initial, current)
    m.protected()
    m.publish(OUT / "COMPLETED.json", dict(rounds=decisions, accepted=accepted, final=current,
              deadline=deadline, time=time.time()))


if __name__ == "__main__":
    check_only = sys.argv[1:] == ["--check"]
    assert check_only or len(sys.argv) == 1
    try:
        run(check_only)
    except Exception as error:
        if not check_only:
            m.publish(OUT / "FAILED.json", {"error": repr(error)})
        raise
