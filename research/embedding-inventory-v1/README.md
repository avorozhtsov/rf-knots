# How many knots did the contextual policy see?

Each of the 128, 256 and 512 models trained on 2,560,000 different tasks.
Inputs are cyclic signed four-strand words of length eleven. Each task has
one start A, four target views of B, and the legal successors X. This
inventory excludes the held-out component from the training counts.

| Training input | Distinct words | Knot type lower bound | Upper bound from simplifications | Reduced to the unknot |
| --- | ---: | ---: | ---: | ---: |
| A | 780,955 | 147 | 312 | 282,960 |
| B | 10,296 | 148 | 185 | 3,399 |
| Either endpoint | 788,258 | 234 | 427 | 284,460 |
| X | 3,902,867 | 378 | 841 | 1,380,161 |
| All inputs | 3,919,598 | 391 | 865 | 1,388,735 |

These are unoriented knot types in oriented space. A mirror is counted
separately when distinct. Deduplication is within each row. [Counts](../../artifacts/embedding-inventory-v1/bounds.json)
and [class sizes](../../artifacts/embedding-inventory-v1/classes.json).
Five Jones and signature groups comprise 636,874 of 788,258 endpoint words.
60 of the 234 groups have at most ten endpoint words. Ten ordered pairs
of Jones polynomials alone cover 1,292,246 of the training tasks.

[Collect](collect.py) checks pinned data and checks that all occurrences
of each A have identical legal successors. [Braid reductions](reduce.rs)
use cyclic rotation, generator index reflection, braid relations including
mixed signs, cancellation and destabilization. [Diagram reductions](pd.py)
use signed Gauss visits, forgetting starting point and traversal direction.
Exchanging all over and under visits at fixed crossing signs corresponds
to viewing the diagram from the other side. Connect diagrams by monogon
and bigon deletion and legal triangle slides. [Extra simplification](simplify.py)
uses Spherogram 2.4.1. Its choices may vary with iteration order and affect
how many upper-bound representatives remain. The deterministic reduction
alone gives upper counts of 499 for A or B and 1,075 for all inputs.
Lower counts use pairs of Jones polynomials and half-signatures. Distinct
pairs distinguish knots, equal pairs leave ambiguities. Invariants agree
within every merged class. The Jones calculation also checks a seeded
sample of 1,200 original words against their reductions.

## Does the goal influence the action?

[Exploratory learning curve](../../artifacts/embedding-inventory-v1/curve.json)
on 3,200 e18 tasks, L1000. Hold the start, legal actions and reference
answers fixed. Replace the four target views by those of the next group
cyclically within the eight zero or sixteen other target sets. This tests
use of the specified target including presentation, not knot classification.

| Width | 640k | 1.28M | 1.92M | 2.56M | 2.56M with substituted target |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 2306 | 2473 | 2528 | 2503 | 1391 |
| 256 | 2333 | 2453 | 2512 | 2522 | 1436 |
| 512 | 2320 | 2493 | 2475 | 2535 | 1445 |

These are counts of optimal first actions using the dense histogram
implementation. They differ by one per width from the original search
implementation, which averages token vectors. Full-path results are in
[the original evaluation](../context-width-v1/README.md). This retrospective
comparison uses the same trajectories with learning rate and update count
changing along with coverage. One seed and one held-out graph cannot
identify a universal optimum width or a minimum dataset size.

## Reproduction from the RF Knots workspace

Use Python 3.12, NumPy 2.5.1, PyTorch 2.13.0 and Spherogram 2.4.1.
The original set-direction-v1 input receipts and context-width-v1
checkpoints are required.

    e=research/embedding-inventory-v1
    h=artifacts/embedding-inventory-v1
    mkdir -p "$h"
    .venv/bin/python -I "$e/collect.py"
    shasum -a 256 -c "$h/checksums.txt"
    rustc --edition=2021 -O "$e/reduce.rs" -o "$h/reduce"
    "$h/reduce"
    .venv/bin/python -I "$e/stats.py" reduced.i8
    .venv/bin/python -I "$e/pd.py" extend
    .venv/bin/python -I "$e/curve.py"
