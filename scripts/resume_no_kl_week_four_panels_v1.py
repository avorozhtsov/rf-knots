"""Continue the interrupted four-panel week using its original deadline and assignment."""

import argparse
import copy
import io
import multiprocessing
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import no_kl_week_four_panels_v1 as original
import no_kl_week_v2 as week

ROOT = Path(__file__).resolve().parents[1]
OLD_ROOT = Path("/Users/artemvorozhtsov/projects")
REPOS = ("rf-knots", "pgx-mcts-bench", "unknotdb")
PREVIOUS = original.OUT.with_name(original.OUT.name + "-recovery-v1")
OUT = original.OUT.with_name(original.OUT.name + "-recovery-v2")
PREVIOUS_PINS = {
    "FAILED.json": "38653d4cb546d8afcd57832cb700812c923e21b07723713c275bd45a2e1178ed",
    "RECOVERY_STARTED.json": "7ac0e5ebadb65144ef8062d26f5605a8a2b0e5872de01c51a84884241db5e34b",
    "round-001/STARTED.json": "be630ddb4190d329d1805e847c7f07caed51e3f085d90534271446d12ebf13be",
}
HANDOFF = Path("handoff/2026-12-12.json")
WORKERS = 8
SEARCH_MODELS = {}
m = week.m


def relocated_path(path):
    path = Path(path)
    if not path.is_relative_to(OLD_ROOT):
        return path
    relative = path.relative_to(OLD_ROOT)
    if len(relative.parts) < 2 or relative.parts[0] not in REPOS or ".." in relative.parts:
        raise ValueError(f"Unknown historical pin path: {path}")
    repo, *parts = relative.parts
    root = ROOT.parent / repo
    destination = (root / Path(*parts)).resolve()
    if not destination.is_relative_to(root):
        raise ValueError(f"Historical pin escapes destination checkout: {path}")
    return destination


def translate_pins(pins):
    result = {}
    for name, digest in pins.items():
        path = str(relocated_path(name))
        if result.setdefault(path, digest) != digest:
            raise ValueError(f"Conflicting relocated SHA-256 for {path}")
    return result


@contextmanager
def relocated_inputs():
    import check_qrun_common_witnesses as qrun
    import learning_pipeline_v30 as pipeline
    import raster_pair_training as raster

    ownership = m.learner.rollout.ownership
    required = ownership.required_input_pins
    qrun_sha = qrun.sha
    pipeline_check = pipeline.pins_ok
    load_model = raster.load_model

    def historical_ownership_keys():
        return {
            str(OLD_ROOT / "rf-knots" / Path(name).relative_to(ROOT))
            if Path(name).is_absolute() and Path(name).is_relative_to(ROOT)
            else name: digest
            for name, digest in required().items()
        }

    # Preserve digest checks and original ownership keys. Only the path used
    # to read each historical pin changes. Current files are read as usual.
    with ExitStack() as stack:
        stack.enter_context(patch.object(m, "BASE", ROOT))
        stack.enter_context(
            patch.object(ownership, "required_input_pins", historical_ownership_keys)
        )
        stack.enter_context(
            patch.object(pipeline, "pins_ok", lambda pins: pipeline_check(translate_pins(pins)))
        )
        stack.enter_context(patch.object(qrun, "sha", lambda path: qrun_sha(relocated_path(path))))
        stack.enter_context(
            patch.object(
                raster,
                "load_model",
                lambda label, baseline, pins: load_model(label, baseline, translate_pins(pins)),
            )
        )
        yield


def original_state():
    handoff = m.read(HANDOFF)
    for name, record in handoff["checkpoint_and_receipt_files"].items():
        if Path(name).stat().st_size != record["bytes"] or m.sha(name) != record["sha256"]:
            raise ValueError(f"Handoff file differs: {name}")
    for name, digest in handoff["source_file_pins"].items():
        if m.sha(name) != digest:
            raise ValueError(f"Handoff source differs: {name}")
    revisions = {}
    for repo in REPOS:
        rev = subprocess.check_output(
            ["git", "-C", str(ROOT.parent / repo), "rev-parse", "HEAD"], text=True
        ).strip()
        revisions[repo] = rev
    assert revisions["pgx-mcts-bench"] == handoff["pgx_mcts_bench_commit"]
    assert revisions["unknotdb"] == handoff["unknotdb_commit"]

    initial, cursor, manifest = original.verify_inputs()
    protocol = m.read(original.OUT / "PROTOCOL.json")
    stopped = m.read(original.OUT / "OS_EXIT.json")
    worker = m.read(original.OUT / "WORKER_STARTED.json")
    interrupted = original.OUT / "round-001"
    _, _, assignment = original.panels.validation_for_round(
        original.panels.OUT, original.MANIFEST_SHA, 1
    )
    assert set(interrupted.iterdir()) == {interrupted / "STARTED.json"}
    assert m.read(interrupted / "STARTED.json") == dict(
        parent=initial, data_cursor=cursor, assignment=assignment
    )
    assert stopped == handoff["worker_exit"]
    assert (worker["pid"], worker["parent"]) == (stopped["pid"], stopped["parent"])
    assert protocol["initial"] == initial and protocol["first_data_cursor"] == cursor
    assert protocol["deadline"] == handoff["deadline_unix"] == protocol["start"] + week.DURATION
    assert protocol["worker_sha256"] == worker["script_sha256"] == m.sha(original.__file__)
    assert {str(path.relative_to(PREVIOUS)) for path in PREVIOUS.rglob("*") if path.is_file()} == (
        PREVIOUS_PINS.keys()
    )
    for name, digest in PREVIOUS_PINS.items():
        assert m.sha(PREVIOUS / name) == digest, name
    assert m.read(PREVIOUS / "round-001/STARTED.json") == m.read(interrupted / "STARTED.json")
    return initial, cursor, manifest, protocol, revisions


def setup():
    provenance = original_state()
    initial, cursor, *_ = provenance
    week.torch.set_num_threads(1)
    week.torch.set_num_interop_threads(1)
    frozen, settings, order = m.settings()
    digest = frozen["source_ref"]["spec_sha256"]
    assert digest == m.read(original.WEEK_ONE / "PROTOCOL.json")["source_spec_sha256"]
    assert digest == m.sha(frozen["source_ref"]["spec"])
    m.prior.setup_training()
    m.learner.configure(kl_weight=0.0, aux_weight=0.1)
    week.restore(original.load_state(week, initial))
    row, instance = m.learner.sampler.select(cursor)
    m.learner.rollout.permitted_decisions(row, instance, settings)
    return provenance, order


def setup_search(models):
    week.torch.set_num_threads(1)
    week.torch.set_num_interop_threads(1)
    with relocated_inputs():
        net, objective = m.learner.base.load_actor()
    net.encoder.graph_rounds = 2
    m.BASE = ROOT
    for arm, payload in models.items():
        model, cost = copy.deepcopy(net), copy.deepcopy(objective)
        state = week.torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        cost.load_state_dict(state["objective"], strict=True)
        SEARCH_MODELS[arm] = model.eval(), cost.eval()


def search_pair(task):
    root, wi, si, raw, seed, directory, block = task
    instance = m.learner.M.Instance(**{**raw, "word": tuple(raw["word"])})
    arms = ("parent", "candidate")
    if (root + wi + si) % 2:
        arms = arms[::-1]
    counts = {}
    # Both arms of a pair run on the same process, with the original
    # alternating order. The search measures CPU time in that process.
    for arm in arms:
        m.guard()
        result = week.pilot.search(
            instance, *SEARCH_MODELS[arm], seed, cpu_seconds=30.0, simulations=4096
        )
        week.pilot.validate_result(result, instance, replay=True)
        m.publish(
            directory / f"{block}-{root:02d}-{wi}-{si}-{arm}.json",
            dict(root=root, weight=instance.cc_weight, seed=seed, arm=arm, result=result),
        )
        counts[arm] = int(result["solved"])
    return str(instance.cc_weight), counts


def evaluate(rows, seeds, models, destination, block):
    data = {}
    for arm, (net, cost) in models.items():
        buffer = io.BytesIO()
        week.torch.save(dict(model=net.state_dict(), objective=cost.state_dict()), buffer)
        data[arm] = buffer.getvalue()
    tasks = [
        (root, wi, si, row["instances"][wi], seed, destination, block)
        for root, row in enumerate(rows)
        for wi in (1, 0)
        for si, seed in enumerate(seeds)
    ]
    counts = {arm: {weight: 0 for weight in week.WEIGHTS} for arm in models}
    with ProcessPoolExecutor(
        max_workers=WORKERS,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=setup_search,
        initargs=(data,),
    ) as pool:
        for weight, outcomes in pool.map(search_pair, tasks):
            for arm, solved in outcomes.items():
                counts[arm][weight] += solved
    assert len(list(destination.glob(f"{block}-*.json"))) == 256
    return counts


def continue_week(provenance, order):
    initial, cursor, manifest, protocol, revisions = provenance
    deadline = protocol["deadline"]
    current = initial
    decisions = accepted = 0
    while time.time() < deadline - 3 * 3600:
        number = decisions + 1
        rows, seeds, assignment = original.panels.validation_for_round(
            original.panels.OUT, original.MANIFEST_SHA, number
        )
        directory = OUT / f"round-{number:03d}"
        m.guard()
        directory.mkdir()
        m.publish(
            directory / "STARTED.json",
            dict(parent=current, data_cursor=cursor, assignment=assignment),
        )
        print(
            f"Starting {directory.name}, {assignment['panel']}, "
            f"step {current['step']}, cursor {cursor}",
            flush=True,
        )
        saved = original.load_state(week, current)
        state, candidate = week.train(saved, order, cursor, directory)
        cursor += week.UPDATE_COUNT
        parent, objective, _, _ = week.restore(saved)
        counts = evaluate(
            rows,
            seeds,
            {"parent": (parent.eval(), objective.eval()), "candidate": candidate},
            directory,
            "validation",
        )
        delta, accept = week.decide(counts)
        if time.time() >= deadline:
            m.publish(
                directory / "EXPIRED.json",
                dict(
                    counts=counts,
                    delta=delta,
                    retained=current,
                    assignment=assignment,
                    next_data_cursor=cursor,
                ),
            )
            break
        previous = current
        if accept:
            m.guard()
            current = week.save_checkpoint(directory, state)
            accepted += 1
        m.publish(
            directory / "DECISION.json",
            dict(
                parent=previous,
                retained=current,
                next_data_cursor=cursor,
                counts=counts,
                delta=delta,
                accepted=accept,
                assignment=assignment,
                time=time.time(),
            ),
        )
        decisions += 1
        print(directory.name, "accepted" if accept else "rejected", delta, flush=True)
    m.protected()
    summary = dict(
        rounds=decisions, accepted=accepted, initial=initial, final=current, next_data_cursor=cursor
    )
    m.publish(OUT / "SELECTION_COMPLETE.json", dict(summary, time=time.time()))
    with patch.object(original, "OUT", OUT), patch.object(week, "evaluate", evaluate):
        final_sha = original.evaluate_final(week, manifest, initial, current)
    m.protected()
    m.publish(OUT / "COMPLETED.json", dict(summary, final_result_sha256=final_sha))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "worker"))
    args = parser.parse_args()
    os.chdir(ROOT)
    with relocated_inputs():
        provenance, order = setup()
        initial, cursor, _, protocol, revisions = provenance
        print(
            f"Verified full step {initial['step']}, 71 AdamW states, next data cursor {cursor}",
            flush=True,
        )
        if args.mode == "check":
            return
        original.launch_floor()
        if time.time() >= protocol["deadline"] - 3 * 3600:
            raise ValueError("Original selection window has closed")
        OUT.mkdir(mode=0o700)
        try:
            m.publish(
                OUT / "RECOVERY_STARTED.json",
                dict(
                    original=str(original.OUT),
                    original_protocol_sha256=m.sha(original.OUT / "PROTOCOL.json"),
                    interrupted_round_sha256=m.sha(original.OUT / "round-001/STARTED.json"),
                    previous_exit_sha256=m.sha(original.OUT / "OS_EXIT.json"),
                    previous_recovery=str(PREVIOUS),
                    previous_recovery_pins=PREVIOUS_PINS,
                    start=protocol["start"],
                    deadline=protocol["deadline"],
                    retained=initial,
                    next_data_cursor=cursor,
                    validation_processes=WORKERS,
                    pid=os.getpid(),
                    threads_per_search=1,
                    python=sys.version,
                    torch=week.torch.__version__,
                    spherogram=version("spherogram"),
                    machine=platform.machine(),
                    revisions=revisions,
                    runner_sha256=m.sha(__file__),
                ),
            )
            continue_week(provenance, order)
        except Exception as error:
            m.publish(OUT / "FAILED.json", dict(error=repr(error)))
            raise


if __name__ == "__main__":
    main()
