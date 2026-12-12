# RF Knots — hand-off to a larger computer (2026-12-12)

**State: intentionally stopped for machine transfer.** This is the current
RF Knots model-training hand-off, not the independent MCTS experiment in
`pgx-mcts-bench/HANDOFF.md`.

## Migration update — verified compact resume kit (2026-12-12)

**Use the [resume kit on Google Drive](https://drive.google.com/drive/folders/1KCmUEqM8qi-UtXLsDNnwwjRQk1I_xc6J),
not a 69 GiB transfer, for the current no-KL continuation.**
[resume-materialized-v2.tar.zst](https://drive.google.com/file/d/1bdS2z2CdW2MPIRBQcjo7PUTB3wcH-p-f/view?usp=drivesdk)
is 95,322,730 bytes, SHA-256
`2834b218bf351e7a920cf5ca6a1b2e88293c88b04a3e9a979945db10bac9cfe6`.
All 42,613 files were independently checked against the staged/source data;
the materialized archive contains the three frozen banks and required model,
ownership, panel and training-state dependencies as ordinary files, without
the historical CAS database. Drive size and SHA-256 were verified.

The original read-only preflight passed, and a clean Git staging tree using
only those materialized artifacts passed the relocated read-only preflight
with the old artifact tree inaccessible: step 4508968 and 71 AdamW states,
cursor 4519464. Historical absolute-path pin names require a host relocation
review if the checkout path changes. The kit README and diagnostic script
describe the exact check; they are not a training launcher. On extraction,
use ordinary `scripts/no_kl_week_four_panels_v1.py check` rather than the
compact adapter (which requires the legacy database).

Historical evidence is separately archived under
[uncertain-history](https://drive.google.com/drive/folders/1Qs04wLKPfWYZR_HMBESFms92aM36qmwn).
The first three metadata archives cover 27.20 GiB and 6,206 original files;
all members and remote parts were hash-verified. 6,186 original files were
then removed locally, with 20 protected/current files initially retained.
The remaining historical archives were also fully hash-verified on Drive:

| Cold archive | Parts | Status |
|---|---:|---|
| [Compact store v31](https://drive.google.com/drive/folders/1uegdpKxxo7MTc6KmknL9fbgz49DzUd2f) | 62 | Verified complete, local 11 GiB database removed |
| [MAIN/random search and source evidence](https://drive.google.com/drive/folders/1q31jyy_Yeok7m5x5N5fFAMnHJg5-NEt-) | 24 | Verified complete, local originals removed |
| [Other historical experiments](https://drive.google.com/drive/folders/1lHJJE4u-slyPnizVsGZdN89SDlanLBja) | 47 | Verified complete, local originals removed |

The [migration index and README](https://drive.google.com/drive/folders/1fL6jFRTLRfVA9023JNnIo1iX6b17JBDY)
link to all complete archive receipts, inventories and instructions for joining
parts. The old `artifacts/` tree is now **28 MiB**, 45 files (small checkpoint
and stop evidence copies, tracked protocol files, old CAS metadata). Exactly
279,732 cloud-verified original files, 73,593,597,952 allocated bytes, were
removed. Free space measured after cleanup: 94 GiB. The old training runtime
must not be relaunched against this intentionally cleared tree. The original
69 GiB historical tree can be reconstructed only from the cold archives,
not by `rsync` from the old Mac.

The [UnknotDB local evidence and Q254 model archive](https://drive.google.com/drive/folders/12MrhbV7NXMcZdlrmkRXgQQ5EjPapDaa8)
is separately verified complete (8 parts). With user authorization, 4,548
cloud-verified ignored local output files were subsequently removed; 55
Git-tracked reports and the local Q254 model were retained.
The independent [pgx-mcts-bench source patch](https://drive.google.com/drive/folders/1AdV85yPA5lE2KWdorCQQTdoMUMMbbGM-)
preserves 43 uncommitted tracked modifications from 9aff7f7; it passed
`git apply --check` in a clean copy. The complete approximately 8.3 GiB PGX
artifact tree and obsolete `archive/pre-semantic-moves-v1` payload are now
separately archived in [pgx-historical-artifacts](https://drive.google.com/drive/folders/1H0ntKOZxRCdDNTm1LMfQOb-3vI-a3nt2),
with README, inventories, SHA-256 and verified completion/removal receipts.
The two original ignored payloads (44,869 files) were removed after exact
local and Drive verification; the seven small tracked historical files and
all 43 previously modified PGX source files are unchanged. The local Python
virtual environments and UnknotDB Rust build caches were removed as
reproducible files, not as source data. After this additional cleanup the
old Mac had 101 GiB free. Recreate the environment on the destination.

**Additional PGX runtime dependencies:** the four original focused-successor
files requested by the receiving Mac are now separately packaged in
[pgx-resume-dependencies](https://drive.google.com/drive/folders/1e2tTzXGrso-c9_4qhENYMvEU22DSww9r).
The archive `pgx-focused-successor-resume-inputs.tar.gz` is 14,585,922 bytes,
SHA-256 `bec335038a7b934ef89f90dcbd9bfcb6bde0b9fa81234bbb9e3f5d188f554f5e`.
Download and verify it, then extract at the **pgx-mcts-bench** repository root;
all four paths and hashes are preserved in the accompanying `SHA256SUMS`.
This is a targeted runtime-input archive, not the full historical PGX tree.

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
carry the historical data tree. The original full archival tree was
approximately 69 GiB and is now partly stored in the verified cold archives.
The materialized resume kit above is the preferred transfer for current
training. If reconstructing the old full research tree, keep paths
relative to the repository root unchanged; in particular preserve
`artifacts/compact-storage-v31/store.sqlite3` and its committed
metadata, frozen banks, protected registry, source specs, native
manifests, and old completed experiments. Do not export a live SQLite
snapshot; the relevant training processes have stopped. The compact
store is approximately 11.8 GB by itself and is necessary to reconstruct
historical virtualized artifact paths through its common reader. A small
checkpoint-only archive is **not** enough for a training restart; use the
separate verified materialized resume kit. No destination installation or
training restart has yet been performed.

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
  The smaller kit passed an isolated read-only check on the old host;
  repeat verification on the destination before launching recovery.

For archival recovery only, the remaining local artifacts may also be copied
from the old Mac over SSH (replace the placeholder with its login/hostname).
Combine the verified Drive archives to reconstruct the removed history;
the following command alone is no longer a full historical transfer:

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
   sibling `pgx-mcts-bench/src` on PYTHONPATH. For the materialized kit use
   ordinary reads; for a legacy CAS restore use the common compact reader,
   not a destructive migration or mass restore.
3. After data transfer, run the existing read-only input and full-state
   preflight:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/no_kl_week_four_panels_v1.py verify-inputs
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts:../pgx-mcts-bench/src \
  .venv/bin/python scripts/no_kl_week_four_panels_v1.py check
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
