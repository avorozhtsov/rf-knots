"""Run the second seven-day no-KL experiment with frozen rotating panels."""

import argparse
import os
import plistlib
import shutil
import subprocess
import time
from pathlib import Path

import no_kl_week_rotating_panels_v1 as panels

OUT = Path("artifacts/F-no-KL-week-four-panels-v1")
LABEL = "org.rfknots.no-kl-week-four-panels-v1"
MANIFEST_SHA = "3d9da58cfb7ca8df36cd1559490ee8d6688f48f25faf909d2170bd60719e97df"
WEEK_ONE = Path("artifacts/F-no-KL-week-v2")
HANDOFF = Path("artifacts/F-no-KL-week-v2-recovery-v2")
FINAL = Path("artifacts/F-no-KL-week-v2-final-recovery-v2")
CHECKPOINT_SHA = "fa67496b91e1d54000865787f48933ff4b0372f5b4a35d2759a7677dd7d4d71d"
PINS = {
    Path("scripts/no_kl_week_v2.py"): "cbc91b8460f967ca4993f4a90f7b90b7848960d5811783b1612d164764ad4fc1",
    Path("scripts/no_kl_week_rotating_panels_v1.py"): "e03ad842b9bb1666461c27e4e6206b2f6d62b16a5db9a865c54af63f3ae51467",
    HANDOFF / "SELECTION_COMPLETE.json": "2acd66b5831f447372a849369221d70d09dc1df272396df7362936b731d35836",
    FINAL / "AUDIT.json": "c9a3c4d44af19abb734bd6a8c4f3379e4781a58c86ebdc2a878aa10993634b2b",
    FINAL / "OS_EXIT.json": "ecf4860f2711b4a6861051735179d1a538a3a3cf0dd96205264cfdc248717695",
    FINAL / "final-test/RESULT.json": "0a19264eab5a25a863162d17076b66cf60ed41850005f76ad72ae09c8586f593",
}


def launch_floor():
    free = shutil.disk_usage(".").free
    if free < 16 * 2**30:
        raise RuntimeError(f"Launch requires 16 GiB free, available {free / 2**30:.2f} GiB")
    return free


def final_panel(manifest):
    entry = manifest["final_test"]
    path = panels.OUT / entry["path"]
    if panels.sha(path) != entry["sha256"]:
        raise ValueError("final-test panel changed")
    return panels.read(path)


def verify_inputs():
    for path, digest in PINS.items():
        assert panels.sha(path) == digest, path
    status = panels.read(FINAL / "OS_EXIT.json")
    assert status["raw_wait_status"] == status["exit_code"] == 0
    final = panels.read(FINAL / "final-test/RESULT.json")
    handoff = panels.read(HANDOFF / "SELECTION_COMPLETE.json")
    audit = panels.read(FINAL / "AUDIT.json")
    initial = handoff["final"]
    assert initial == final["final"] == audit["final"]
    assert initial["step"] == 4508968 and initial["sha256"] == CHECKPOINT_SHA
    assert panels.sha(Path(initial["checkpoint"])) == CHECKPOINT_SHA
    cursor = audit["next_data_cursor"]
    assert cursor == 4519464 == panels.read(HANDOFF / "round-102/DECISION.json")["next_data_cursor"]
    manifest_path = panels.OUT / "MANIFEST.json"
    assert panels.sha(manifest_path) == MANIFEST_SHA
    manifest = panels.read(manifest_path)
    assert (manifest["runs_per_arm_per_weight"], manifest["search_cpu_seconds"], manifest["max_simulations"]) == (64, 30, 4096)
    first_cycle = [panels.validation_for_round(panels.OUT, MANIFEST_SHA, n)[2] for n in range(1, 5)]
    assert len({receipt["panel"] for receipt in first_cycle}) == 4
    test = final_panel(manifest)
    test_seeds = set(test["search_seeds"])
    assert test["split"] == "test" and len(test["rows"]) == 32 and len(test_seeds) == 2
    assert test_seeds.isdisjoint(seed for receipt in first_cycle for seed in receipt["search_seeds"])
    for path, digest in manifest["exclusion_pins"].items():
        assert panels.sha(Path(path)) == digest, path
    return initial, cursor, manifest


def load_state(week, checkpoint):
    path = checkpoint["checkpoint"]
    assert week.m.sha(path) == checkpoint["sha256"]
    state = week.torch.load(path, map_location="cpu", weights_only=False)
    assert state["step"] == checkpoint["step"]
    week.finite(state)
    return state


def evaluate_final(week, manifest, initial, retained):
    test = final_panel(manifest)
    directory = OUT / "final-test"
    directory.mkdir()
    m = week.m
    m.publish(directory / "STARTED.json", dict(initial=initial, final=retained,
              panel_sha256=manifest["final_test"]["sha256"], search_seeds=test["search_seeds"]))
    models = {}
    for arm, checkpoint in (("parent", initial), ("candidate", retained)):
        net, objective, _, _ = week.restore(load_state(week, checkpoint))
        models[arm] = net.eval(), objective.eval()
    counts = week.evaluate(test["rows"], test["search_seeds"], models, directory, "test")
    assert len(list(directory.glob("test-*.json"))) == 256
    m.publish(directory / "RESULT.json", dict(initial=initial, final=retained, counts=counts,
              delta=week.decide(counts)[0], runs_per_arm_per_weight=64))
    return m.sha(directory / "RESULT.json")


def run(week, initial, cursor, manifest, order):
    m = week.m
    launch_floor()
    start = time.time()
    deadline = start + week.DURATION
    m.publish(OUT / "PROTOCOL.json", dict(start=start, deadline=deadline, initial=initial,
              first_data_cursor=cursor, panel_manifest_sha256=MANIFEST_SHA,
              final_test_sha256=manifest["final_test"]["sha256"], kl=0, auxiliary=.1,
              updates=week.UPDATE_COUNT, runs_per_arm_per_weight=64, cpu_seconds_per_cell=30,
              simulations=4096, worker_sha256=panels.sha(Path(__file__)), selection=manifest["selection"]))
    current = initial
    number = decisions = accepted = 0
    while time.time() < deadline - 3 * 3600:
        number += 1
        m.guard()
        rows, seeds, assignment = panels.validation_for_round(panels.OUT, MANIFEST_SHA, number)
        directory = OUT / f"round-{number:03d}"
        directory.mkdir()
        m.publish(directory / "STARTED.json", dict(parent=current, data_cursor=cursor, assignment=assignment))
        print("Starting", directory.name, "panel", assignment["panel"], "from", current["step"], flush=True)
        saved = load_state(week, current)
        state, candidate = week.train(saved, order, cursor, directory)
        cursor += week.UPDATE_COUNT
        parent, objective, _, _ = week.restore(saved)
        counts = week.evaluate(rows, seeds, {"parent": (parent.eval(), objective.eval()), "candidate": candidate},
                               directory, "validation")
        assert len(list(directory.glob("validation-*.json"))) == 256
        delta, accept = week.decide(counts)
        if time.time() >= deadline:
            m.publish(directory / "EXPIRED.json", dict(counts=counts, delta=delta, retained=current,
                      assignment=assignment, next_data_cursor=cursor))
            break
        previous = current
        if accept:
            m.guard()
            current = week.save_checkpoint(directory, state)
            accepted += 1
        m.publish(directory / "DECISION.json", dict(parent=previous, retained=current, next_data_cursor=cursor,
                  counts=counts, delta=delta, accepted=accept, assignment=assignment, time=time.time()))
        decisions += 1
        print(directory.name, "accepted" if accept else "rejected", delta, flush=True)
    m.protected()
    m.publish(OUT / "SELECTION_COMPLETE.json", dict(rounds=decisions, accepted=accepted, initial=initial,
              final=current, next_data_cursor=cursor, time=time.time()))
    result_sha = evaluate_final(week, manifest, initial, current)
    m.protected()
    m.publish(OUT / "COMPLETED.json", dict(rounds=decisions, accepted=accepted, final=current,
              next_data_cursor=cursor, final_result_sha256=result_sha))


def worker(check):
    import no_kl_week_v2 as week

    m = week.m
    try:
        if not check:
            launch_floor()
        initial, cursor, manifest = verify_inputs()
        week.torch.set_num_threads(1)
        week.torch.set_num_interop_threads(1)
        frozen, _, order = m.settings()
        assert frozen["source_ref"]["spec_sha256"] == m.read(WEEK_ONE / "PROTOCOL.json")["source_spec_sha256"]
        m.prior.setup_training()
        m.learner.configure(kl_weight=0., aux_weight=.1)
        week.restore(load_state(week, initial))
        print(f"Verified full step {initial['step']}, 71 AdamW states, next data cursor {cursor}", flush=True)
        if not check:
            run(week, initial, cursor, manifest, order)
    except Exception as error:
        if not check:
            m.publish(OUT / "FAILED.json", dict(error=repr(error)))
        raise


def launch():
    launch_floor()
    domain = f"gui/{os.getuid()}"
    services = subprocess.check_output(["launchctl", "list"], text=True).splitlines()
    for service in services:
        parts = service.split()
        if len(parts) == 3:
            pid, _, label = parts
            if label == LABEL or (pid.isdecimal() and label.startswith("org.rfknots.no-kl-week")):
                raise RuntimeError(f"Weekly job already registered or active: {label}")
    assert not OUT.exists(), OUT
    verify_inputs()
    launch_floor()
    template = plistlib.loads((WEEK_ONE / "job.plist").read_bytes())
    template["ProgramArguments"][3] = (template["ProgramArguments"][3]
        .replace("artifacts/F-no-KL-week-v2", str(OUT))
        .replace("scripts/no_kl_week_v2.py", "scripts/no_kl_week_four_panels_v1.py")
        .replace("str(target)],preexec_fn", "str(target),'worker'],preexec_fn"))
    template["ProgramArguments"][4] = panels.sha(Path(__file__))
    template.update(Label=LABEL, WorkingDirectory=str(Path.cwd()),
                    StandardErrorPath=str((OUT / "stderr.log").resolve()),
                    StandardOutPath=str((OUT / "stdout.log").resolve()))
    OUT.mkdir(mode=0o700)
    job = OUT / "job.plist"
    with job.open("xb") as stream:
        plistlib.dump(template, stream)
        stream.flush()
        os.fsync(stream.fileno())
    subprocess.run(["launchctl", "bootstrap", domain, str(job.resolve())], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify-inputs", "check", "launch", "worker"))
    action = parser.parse_args().action
    if action == "verify-inputs":
        initial, cursor, _ = verify_inputs()
        print(f"Verified launch inputs: full step {initial['step']}, data cursor {cursor}")
    elif action == "launch":
        launch()
    else:
        worker(check=action == "check")


if __name__ == "__main__":
    main()
