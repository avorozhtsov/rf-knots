"""Freeze the next no-KL week's matched validation panels and separate final test."""

import argparse
import hashlib
import json
import secrets
from dataclasses import replace
from pathlib import Path

SCHEMA = "no-kl-week-rotating-panels-v1"
OUT = Path("artifacts") / SCHEMA
LENGTH_BANDS = ((20, 64), (65, 96), (97, 128), (129, 192))
WEIGHTS = (10, 1000)
ROOTS_PER_BAND = 8
PANEL_COUNT = 4
MAX_GENERATOR_INDICES = 32_000
OLD_PILOT = Path("artifacts/F-no-KL-validation-pilot-v1/PROTOCOL.json")
OLD_TEST = Path("artifacts/F-no-KL-week-v2/FINAL_TEST_PANEL.json")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, sort_keys=True, separators=(",", ":"))
        stream.write("\n")


def validation_for_round(destination, manifest_sha, round_number):
    """Load one score-blind assignment before training and persist its receipt in STARTED."""
    if round_number < 1:
        raise ValueError("round numbers start at 1")
    manifest_path = destination / "MANIFEST.json"
    if sha(manifest_path) != manifest_sha:
        raise ValueError("rotating-panel manifest changed")
    manifest = read(manifest_path)
    if manifest["schema"] != SCHEMA:
        raise ValueError("wrong rotating-panel manifest schema")
    records = manifest["validation_panels"]
    if len(records) != PANEL_COUNT or len({record["id"] for record in records}) != PANEL_COUNT:
        raise ValueError("invalid validation panel roster")
    cycle, slot = divmod(round_number - 1, PANEL_COUNT)
    nonce = manifest["rotation_seed"]
    order = sorted(records, key=lambda record: hashlib.sha256(
        f"{SCHEMA}:{nonce}:{cycle}:{record['id']}".encode()
    ).digest())
    record = order[slot]
    path = destination / "validation" / f"{record['id']}.json"
    if sha(path) != record["sha256"]:
        raise ValueError(f"validation panel changed: {path}")
    panel = read(path)
    rows, seeds = panel["rows"], panel["search_seeds"]
    if (panel["split"], panel["id"]) != ("validation", record["id"]):
        raise ValueError("validation panel identity mismatch")
    if len(rows) != len(LENGTH_BANDS) * ROOTS_PER_BAND or len(set(seeds)) != 2 or len(seeds) != 2:
        raise ValueError("validation panel must have 32 roots and two paired seeds")
    receipt = dict(round=round_number, cycle=cycle + 1, slot=slot + 1,
                   panel=record["id"], panel_sha256=record["sha256"],
                   manifest_sha256=manifest_sha, search_seeds=seeds, runs_per_arm_per_weight=64)
    return rows, seeds, receipt


def training_exclusions():
    import kl_aux_effects_v2 as prior
    from freeze_learning_comparison_v3 import inspect, state_id

    prior.protected()
    frozen = prior.read(prior.F)
    spec_path = Path(frozen["source_ref"]["spec"])
    settings = prior.read(spec_path)
    registry = prior.learner.rollout.ownership.get_registry(settings)
    groups = set(registry["groups"])
    states = {state_id(word, strands) for word, strands in registry["states"]}
    registry_path = Path(settings["rollout_ownership_registry"])
    pins = {str(path): sha(path) for path in (prior.F, spec_path, registry_path)}
    for key in ("bank", "positive_bank", "random_positive_bank"):
        bank = Path(settings[key])
        manifest_path = bank / "manifest.json"
        digest = prior.sha(manifest_path)
        if digest != settings[f"{key}_sha256"]:
            raise ValueError(f"training bank changed: {bank}")
        pins[str(manifest_path)] = digest
        manifest = prior.read(manifest_path)
        for entry in manifest.get("paths", manifest.get("roots", [])):
            path = bank / entry["file"]
            if prior.sha(path) != entry["sha256"]:
                raise ValueError(f"training bank entry changed: {path}")
            inspect(prior.read(path), groups, states)
    for path in (OLD_PILOT, OLD_TEST):
        pins[str(path)] = sha(path)
        for row in read(path)["rows"]:
            inspect(row["witness"], groups, states)
    return groups, states, pins


def panel_rows(split, generator_seed, groups, states):
    from evaluate_embedding_cost_search import query_instance
    from freeze_learning_comparison_v3 import state_id, substantial
    from rf_knots.conjugate_witnesses import conjugate_witness
    from rf_knots.embedding_replay_corpus import invariants, owner

    bands = [[] for _ in LENGTH_BANDS]
    for index in range(MAX_GENERATOR_INDICES):
        witness = conjugate_witness(generator_seed, index, max_strands=20, min_depth=8, max_depth=60)
        size = len(witness.start.word)
        band = next((i for i, (lo, hi) in enumerate(LENGTH_BANDS) if lo <= size <= hi), None)
        if band is None or len(bands[band]) == ROOTS_PER_BAND:
            continue
        fp = invariants(witness.start.word, witness.start.strands)
        group = (fp[0], abs(fp[1]))
        if owner(fp) != split or group in groups:
            continue
        ids = {state_id(witness.start.word, witness.start.strands)}
        for step in witness.steps:
            state = step.after
            if substantial(state.word, state.strands):
                ids.add(state_id(state.word, state.strands))
        if ids & states:
            continue
        instance, fits = query_instance(index, witness, witness_caps=True)
        if not fits:
            raise ValueError("reference witness exceeds search limits")
        bands[band].append(dict(index=index, group=group, witness=witness.to_dict(),
                                instances=[replace(instance, cc_weight=w).to_dict() for w in WEIGHTS]))
        groups.add(group)
        states.update(ids)
        if all(len(rows) == ROOTS_PER_BAND for rows in bands):
            return [row for rows in bands for row in rows]
    raise ValueError(f"{split} supply exhausted for {generator_seed}: {[len(rows) for rows in bands]}")


def prepare(destination):
    groups, states, pins = training_exclusions()
    print(f"Verified baseline exclusions: {len(groups)} groups and {len(states)} states", flush=True)
    panels = []
    for split, panel_id, index in [
        *(("validation", f"validation-{i:02}", i) for i in range(1, PANEL_COUNT + 1)),
        ("test", "final-test", PANEL_COUNT + 1),
    ]:
        generator_seed = 20261128000 + index
        rows = panel_rows(split, generator_seed, groups, states)
        panels.append(dict(split=split, id=panel_id, generator_seed=generator_seed,
                           search_seeds=[2026112800 + index * 2, 2026112801 + index * 2],
                           rows=rows))
        print(f"Generated {panel_id}: {len(rows)} roots", flush=True)
    destination.mkdir(mode=0o700)
    (destination / "validation").mkdir(mode=0o700)
    (destination / "final-test").mkdir(mode=0o700)
    records = []
    for panel in panels[:-1]:
        path = destination / "validation" / f"{panel['id']}.json"
        write(path, panel)
        records.append(dict(id=panel["id"], sha256=sha(path)))
    final_path = destination / "final-test" / "FINAL_TEST_PANEL.json"
    write(final_path, panels[-1])
    write(destination / "MANIFEST.json", dict(
        schema=SCHEMA, validation_panels=records, rotation_seed=secrets.token_hex(32),
        final_test=dict(path=str(final_path.relative_to(destination)), sha256=sha(final_path),
                        use="compare initial and last accepted checkpoints after selection ends"),
        length_bands=LENGTH_BANDS, roots_per_band=ROOTS_PER_BAND, weights=WEIGHTS,
        runs_per_arm_per_weight=64, search_cpu_seconds=30, max_simulations=4096,
        selection="both solved counts nondecreasing and at least one increasing",
        implementation_sha256=sha(Path(__file__)), exclusion_pins=pins,
    ))
    return sha(destination / "MANIFEST.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    assignment = commands.add_parser("assignment")
    assignment.add_argument("--manifest-sha256", required=True)
    assignment.add_argument("--round", type=int, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.directory))
    else:
        _, _, receipt = validation_for_round(args.directory, args.manifest_sha256, args.round)
        print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
