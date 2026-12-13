# Cyclic cross-attention improves routing to specified presentations

[Training protocol](protocol.md) · [Independent starts](holdout.md) ·
[Single-target challenge](exact.md) · [Transfer](transfer.md)

**Prefer the alignment network for fixed targets on these four-strand
panels. Retain Zero Graph for unconstrained unknotting.** F remains
separate. No new unrestricted upper bound in the 746 strict attempts.

## The change

The raster, two graph passes and context-dependent direction and
milestone heads remain. Before pooling away the site detail, each
current or successor word independently scores the 44 possible
alignments to four targets. We take a weighted average of their
rotated site states, compare it to the query site by site and add
the pooled comparison to the original 256-dimensional code. Attention
weights remain differentiable through the entire network. Each
comparison sees the same target set in its own circular frame.

Model 256 has 562,257 parameters, versus 533,329 for base. Training
from scratch on Apple Metal took 719 seconds, 2,500 AdamW steps.
All 2,560,000 distinct task contexts gave positive legal-logit
gradient. They include 780,955 distinct starts and 2,587 unordered
goal sets. There is only one seed per architecture. The extra
parameters and compute prevent attributing all the gain to alignment.
The first launch stopped during the first backward pass because
deterministic indexed accumulation was unavailable on Metal. The
successful run uses a fixed matrix of permutations with deterministic
algorithms enabled.

## Four-view routing

| Panel and metric | Base optimal | Cyclic optimal | Out of |
|---|---:|---:|---:|
| Primary L1000 | 1,805 | 2,279 | 3,200 |
| Primary L10 | 1,835 | 2,285 | 3,200 |
| Fresh L1000 | 1,833 | 2,336 | 3,200 |
| Fresh L10 | 1,845 | 2,333 | 3,200 |

At L1000, the primary gain of 474 combines 573 newly optimal and 99
lost optima. Omitting any one target group gives a gain of 410 to 495.
The model solved 2,652 versus 2,215. Among 2,174 joint successes it
saved 299 changes and 299,569 price units. There were 216 routes
with fewer changes and 95 with more. At L10 the total savings on 2,185
shared solutions were 234 changes and 2,797 price units. L1000 optimal
routes rose from 576 to 824 to zero, 676 to 756 from zero and 553 to
699 between nonzero goals. Both prices have the same optimal first
moves on the primary panel. Their gains are dependent.

The fresh panel uses 3,200 new starts and 96 new target presentations.
Both panels are on the e18 graph, which is absent from training. The
fresh panel includes five additional held-out source determinants.
These are different words, with possible overlap in knot types.
All optimal lengths refer to this finite graph with free cyclic
rotation, distant commutations, same-sign braid relations and switches.
The measured costs exclude the common seven moves to the empty braid
when a specified trivial endpoint is used. Beam four, 64 expansions
maximum, 17 layers. Search time is not equalized.

The first-action diagnostic on fresh starts at L1000 selected 2,797
optimal actions. Swapping targets within the same broad target class
reduced this to 1,561. Zeroing the alignment contribution gave 1,868.
These are inference perturbations of the fitted network.

## Single targets and limitations

The [reference collection](exact/README.md) has 1,200 matched pairs
at certified Gordian distances 2 through 5. Only 55 distinct pairs
of determinant and signed signature descriptors occur after symmetry
reduction. Ten account for 936 pairs. Do not use this selected panel
to infer broad generalization. With L1000, 784 pairs achieved minimum
CC both ways versus 532 for base. The new model achieved minimum CC
on 1,826 directions versus 1,423. At L10 this was 1,827 versus 1,430.
[Actual trajectories](exact/NEURAL.md) include 1,755 L1000 traces
different from the corresponding enumeration witness. Examples with
all intermediate words are in exact/examples.json.

Free choice of any of 227,456 reducible presentations changes the
task. On 960 starts, base and cyclic with four retrieved hints achieved
199 and 197 optimal routes at L1000 and 207 and 200 at L10. The
separate Zero Graph achieved 833 and 821. The two contextual networks
solved 125 and 113 of 1,731 named controls of length 13 or 15.
The zero-logit control solved 95. No arm improved any of 746 historical
open intervals. The next transfer test needs training at varied lengths
and a separate mechanism to select targets for unrestricted unknotting.

## Reproduction from rf-knots-cyclic-attention-v1.zip

Run from the extracted root. Use Python 3.12.13, PyTorch 2.13.0,
NumPy 2.5.1 and Rust 1.100.1. The first four Python scripts require
only the standard library. These replay the successful moves and
check all results. To check measured failures and rankings run the
search commands too. The separate UnknotDB verifier can be run with
the checkout path as the argument to exact/neural.py.

    shasum -a 256 -c SHA256SUMS
    python3 -I report.py
    python3 -I summary.py
    python3 -I verify_named.py
    python3 -I examples.py
    python3 -I weights.py
    python3 -I consistency.py
    python3 -I emit.py
    python3 -I export_pairs.py

Recompute shortest distances in the finite graph, masks, K-nearest
zero hints and all search ledgers. The rebuild uses several GB of
scratch space. The inference comparisons use CPU and exact ledger
equality, which can be sensitive to floating-point ties. The free
Zero Graph ledger is included for replay, with inference in the
separate rf-knots-zero-graph-v1.tar.gz kit.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    sh rebuild.sh
    sh retrieve.sh
    sh fresh.sh
    sh exact.sh
    sh other.sh base 256 hamming base-hybrid 256-hybrid
    for arm in base 256; do
        python3 -I evaluate.py "$arm" --free
        python3 -I named.py "$arm"
    done
    python3 -I diagnostic.py

For training use a separate extraction. Unpack rf-knots-width-data.zip
in the root (SHA-256 c193dae750f6305dd6225d20c71bc850c3ac4f9e7bc1f9fc15ef4cbfb06b649d).
Train on Apple Metal. The archive contains the final optimizer state,
all per-step gradient diagnostics, intermediate checkpoint digests and
the exact inference weights used for reported results. Run export.py
from this folder with local imports enabled.

    python3 -I audit_inputs.py
    python3 -I -u train.py
    mkdir -p artifacts/cyclic-attention-v1/study
    python3 export.py 256
    python3 -I capture.py

## Matched controls

On the fresh panel the L1000 advantage persists at 439 to 501 after
removing any one target group. Out of 2,301 joint successes the new
policy used fewer CC on 337, more on 72 and saved 814 changes overall.
At L10 the cost saving is 8,177 units on 2,277 joint successes.

| L1000 optima | Hamming | Base | Base + Hamming | Cyclic | Cyclic + Hamming |
|---|---:|---:|---:|---:|---:|
| Primary | 832 | 1805 | 1997 | 2279 | 2242 |
| Fresh | 957 | 1833 | 2043 | 2336 | 2329 |
| Single | 501 | 1340 | 1399 | 1758 | 1660 |

Hamming means the smallest mismatch count over target rotations.
Adding this heuristic to the neural priority helped base on all three
panels. For cyclic alignment the raw logits worked better on all three.
