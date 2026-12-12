# RF Knots — hand-off to a larger computer (2026-12-12)

**State: intentionally stopped for machine transfer.** This is the current
RF Knots model-training hand-off, not the independent MCTS experiment in
`pgx-mcts-bench/HANDOFF.md`.

## What to resume

| Checkpoint | Model step | SHA-256 | Role |
|---|---:|---|---|
| D | 3907511 | `19bebeeb8fc9ad39bc51d925ddb5b6bb38546f1737f1b0de57fc97d14f69762c` | Frozen historical comparator |
| E | 4233296 | `162c5a6dbcbc5daab20a7be145cc1b7a1b33437acc4a1c3d42e15aef6ec6a2bc` | Frozen historical comparator |
| F | 4506280 | `180e47cf0b3d1ce89a9827e33196daeb05716acf9254a1e8efe96047e0fdbaf5` | Native lineage, intentionally paused |
| Week 1, round 095 | **4508968** | `fa67496b91e1d54000865787f48933ff4b0372f5b4a35d2759a7677dd7d4d71d` | **Resume anchor for no-KL training** |

The resume anchor is the full saved
`artifacts/F-no-KL-week-v2-recovery-v2/round-095/accepted.pt`,
including the optimizer (71 AdamW parameter states), RNG and EMA. **Next
data cursor: 4519464**, separate from the model step. Do not restore
only inference weights or reset AdamW, RNG, data cursor or absolute phase.

All four checkpoint files, frozen rotating panel inputs and stop receipts
are packaged in the local verified archive
`artifacts/handoff-20261212/checkpoints-and-receipts.tar.gz`
(12,392,787 bytes; SHA-256
`a32eacc5d11a9034294a82c0d388cf5b88e0802ba897026f36418cef7287b53f`).
The archive was independently read back and each entry was hash-checked.
The same archive is available on Google Drive:
[rf-knots-handoff-20261212-checkpoints-and-receipts.tar.gz](https://drive.google.com/file/d/1Yo5iwHA985NTOiWEMAiqIFLvfX_PYwXU/view?usp=drivesdk)
in `Research/RF-Knots/Project-Files/artefacts`. Drive metadata confirms
the exact byte count and SHA-256 above, with owner-only access. Download
and verify the archive before extracting it into the repository root;
do not overwrite mismatching existing artifacts.
Detailed machine-readable paths and hashes, including the pinned source
files, are in [handoff/2026-12-12.json](handoff/2026-12-12.json).

## Stop evidence (second week)

- The local LaunchAgent `org.rfknots.no-kl-week-four-panels-v1` launched
  successfully; parent PID 3651, worker PID 3652.
- First round was started at 2026-12-12 17:28:03 UTC. Fixed experiment
  deadline: 2026-12-19 17:28:03 UTC (Unix 1797701283.4652312).
- User asked to stop the local process for migration. Worker received
  SIGTERM; actual parent wait receipt is raw status 15, exit code -15.
  Both processes were confirmed absent. This is intentional, not a
  training failure or successful completion of the week.
- Round 001 has STARTED.json only. No TRAIN.json, validation cells,
  DECISION.json or accepted checkpoint. In-memory partial training was
  not durable and receives no credit. The frozen assignment remains
  validation-01, seeds 2026112802/2026112803, data cursor 4519464.
- Preserve the entire interrupted directory unchanged. Do not delete its
  STARTED/OS_EXIT or invoke the one-shot `launch` again. A continuation
  needs a new versioned recovery namespace and runner, with the frozen
  assignment reused, the same parent and cursor, and the original
  deadline. If starting a **new** seven-day experiment after that
  deadline, record explicit authorization and a separate protocol.
- Local scheduled automation is PAUSED; no automatic relaunch.
  The original native V33 F/REF/MAIN remains paused and is not G.

## Scientific protocol and last result

Week 1: 100 audited selection decisions, 21 accepts; rounds 055/056
were interrupted and excluded. Last accepted round 095 advanced F by
2688 optimizer updates. Separate held-out test (32 runs per arm and
weight): L10 6/32 → 9/32, L1000 6/32 → 9/32, three newly solved and
zero newly unsolved in each weight. Descriptive results on a small
fixed panel, not a universal improvement claim.

Week 2: KL=0, auxiliary=0.1, 128 updates per proposal, same full-vector
50:50 source balance and one AdamW. Four frozen validation panels,
32 roots × 2 paired seeds = 64 runs **per checkpoint and weight**;
one panel chosen before training, shuffled without repetition in each
four-round cycle. Compare parent and candidate on identical panel and
seeds. Accept if either L10 or L1000 improves and neither declines;
otherwise retain the parent full checkpoint including optimizer state.
Do not train on validation or final-test fixtures. Final test is a
separate frozen panel and distinct seeds, used only after selection
closes. Maintain the original 30 CPU seconds/4096 simulations per
cell, one CPU thread per search, and disk floor 16 GiB launch/12 GiB
runtime until a different protocol is explicitly authorized. Separate
parallelism or new compute settings must not silently alter the paired
comparison budget.

## Moving to the other computer

The three sibling repositories are `rf-knots`, `pgx-mcts-bench` and
`unknotdb`. The latter two checkout identities are recorded in the
JSON hand-off. The required `pgx-mcts-bench/src` checkout was clean at
the stop; unrelated working-tree changes in that repository are not
included in this Git hand-off. Do not commit them incidentally.

This repository intentionally excludes generated `artifacts/` from
Git. The pushed code, pinned contracts and hand-off document do **not**
carry the large data tree. A complete copy from the old Mac to the new
computer (approximately 69 GiB on the source filesystem) is the
conservative archival option, **not a demonstrated minimum for training**.
Keep paths
relative to the repository root unchanged; in particular preserve
`artifacts/compact-storage-v31/store.sqlite3` and its committed
metadata, frozen banks, protected registry, source specs, native
manifests, and old completed experiments. Do not export a live SQLite
snapshot; the relevant training processes have stopped. The compact
store is approximately 11.8 GB by itself and must not be omitted,
because many historical artifact paths are virtualized through its
common reader. A small checkpoint archive alone is **not** enough for
a training restart. Only the 12.4 MB archive above has been uploaded to
Drive; the bulk data and destination installation have not been transferred.

For the second-week no-KL continuation, the essential distinction is:

- Resume the full round-095 checkpoint, its data cursor, the frozen four
  validation panels and final-test panel, and the interrupted-round receipts.
- The current runner also explicitly reads the frozen F checkpoint/receipt,
  current training REF, native and MAIN manifests, and source spec 203.
  The three frozen training banks are `continuous-additive-f-bank-v59`,
  `connected-learning-live-v33-prefix-v1/main-intake-005479-005482/bank`,
  and `random-TRAIN-stream-v33-prefix-v1/window-003329-003332/bank`.
  The ownership registry `rollout-ownership-v33-staged-001/registry.json`
  verifies its pinned inputs and reconstructs protected state/group coverage;
  all such dependencies and virtualized bank rows must be accessible.
- D and E are small historical comparators, not the next optimizer state.
  Old search outputs, previous source-generation windows, rejected candidates
  and unrelated studies need not all be copied merely because they exist.
  Preserve their original evidence on the old machine or archival storage.
  A smaller transfer is viable only after checking its full dependency closure
  and running the read-only preflight on the destination without access to
  the omitted artifacts. No such reduced bundle has yet been verified.

For example, from the destination computer with the old Mac accessible
over SSH (replace the placeholder with its login/hostname):

```bash
# In the rf-knots checkout on the destination:
git pull --ff-only origin main
# Copy the ignored artifacts from the stopped original computer.
# No --delete: preserve any existing destination evidence.
rsync -a --progress OLD_MAC:~/projects/rf-knots/artifacts/ ./artifacts/
# Verify the two critical full checkpoints.
shasum -a 256 artifacts/F-no-KL-week-v2-recovery-v2/round-095/accepted.pt \
  artifacts/paired-learning-E-F-comparison-v1/candidate-F.pt
```

Alternatively copy the tree via an external SSD. Use a destination
with adequate disk headroom, preferably substantially above the
16/12 GiB launch/runtime floors after copying. Do not use the Linux
or macOS process IDs from the old machine to operate processes on the
new machine. The original LaunchAgent plist is macOS-specific and
contains old paths; do not replay it on another host.

## Preflight before any recovery

1. Verify hand-off JSON file hashes and the preserved first-week
   hand-off, second-week STARTED, PROTOCOL and OS_EXIT.
2. Reproduce the Python 3.12/Torch environment on the new host, including
   sibling `pgx-mcts-bench/src` on PYTHONPATH. Use the common compact
   reader, not a destructive migration or mass restore.
3. After data transfer, run the existing read-only input and full-state
   preflight:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/no_kl_week_four_panels_v1.py verify-inputs
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts:../pgx-mcts-bench/src \
  .venv/bin/python scripts/run_compact_v31a.py scripts/no_kl_week_four_panels_v1.py check
```

   These verify the original inputs and restore full state in memory
   without training. They are not recovery commands. Do not bypass
   mismatching hashes, missing CAS files, or ownership/source checks.
4. Implement/review a host-appropriate **new recovery** entrypoint
   using original pinned `PROTOCOL.json` and `round-001/STARTED.json`,
   retaining the frozen round selection and deadline; check no duplicate
   worker. Do not point a fresh `launch` at the consumed namespace.
   Only after the actual process and fresh round evidence are present
   report training resumed.

Historical E/F and KL/aux results are immutable; see research notes
[568](research/568-E-F-comparison-completed-and-independently-verified.md)
and [571](research/571-KL-aux-factorial-completed-and-verified.md).
No native G resumption, old evaluation rerun, DB mutation or model
promotion is part of this hand-off.
