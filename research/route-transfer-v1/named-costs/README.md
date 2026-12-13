# Exact costs on 321 four-strand braid presentations

Run `python3 -I -B check.py` from this folder with Python 3.10+.
Add a name such as `13n_350` for the full move trace. The standalone
proofs in [paths.json](paths.json) apply to the literal input words.
The names follow the frozen [KnotInfo workbook](https://github.com/knotinfo-org/assets/tree/21268f58a85eb059722b8fb2258362b634fc75df).
The checker does not verify the name assignment.

The RF four-strand test had 1,295 named controls. Of 489 with a verified
signature-tight witness, 321 had paths within five moves of the elementary
floor after the first refinement. These are all 321, selected after search.
The previous unsigned test certified 146 of them. The signed test below
also covers the other 175, including two paths we shortened by one step
using insertions. An insertion also occurred in both previous paths.
These are search costs for these words. Their unknotting numbers were known.

| Word | CC | Prior moves | Minimum moves at this CC | L10 | L1000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 13a_2538 | 4 | 18 | 17 | 57 | 4017 |
| 13n_350 | 2 | 15 | 14 | 34 | 2014 |

## Proof

Use cyclic Artin words. Rotation is free. One step permits cancellation of
a neighboring inverse pair or its insertion, a far commutation, a same-sign
braid relation, a top stabilization of either sign or its inverse, or a
crossing change. The latter pays an additional w units. The top inverse
requires exactly one letter of highest generator index. The checker permits
growth at any seam and assumes no capacity limits.

The checker calculates the ordinary signature from both checkerboard
forms using rational arithmetic. A crossing change changes signature
by at most two, from the rank-one update of the symmetrized Seifert
matrix in [Livingston, Theorem 9](https://arxiv.org/pdf/1710.10530#page=5).
The displayed k switches attain the absolute half-signature lower bound.

Reducing an m-letter word on four strands to the one-strand empty word
requires at least (m+3)/2 reductions. Write the cost as

    (m+3)/2 + (w+1)k + b

where b counts commutations and braid relations once and growth twice,
since each growth needs one compensating reduction. For all witnesses
b is at most five. One further crossing change costs at least 11 before
any saving in b. It therefore suffices to exclude all smaller b at k.

[bounds.py](bounds.py) enumerates those possibilities. Carry each switch
with its letter until a sign-sensitive operation first reads it. Switches
on a letter cancel in pairs. A switch preceding removal of the sole top
letter can be omitted. A cancellation needs exactly one switch for equal
signs and none otherwise. A braid relation needs three equal signs, and
both choices are enumerated. Insertions generate both initial sign orders.
These rules realize any feasible operation sequence with no increase in
switches. Commutations, insertions and reductions at all seams are included.
The recursion strictly decreases either b or the number of letters.

If n strands, c switches and budget b remain, absolute writhe cannot
exceed 2c + n − 1 + 2 floor(b/2). Each switch changes it by two, and
at most floor(b/2) stabilizations and n−1 plus that many destabilizations
can change it by one each. All other operations preserve it. This pruning
also covers growth. The decision test finds no cheaper path. For the
two replacements, it additionally finds a path at the displayed budget.

## Provenance

The solver selected paths from the heldout-braids-v1 width-256 run.
The two new witnesses came from a separate search that allows inverse
pair insertions and delays switches. A second implementation in RF
replayed all paths and recomputed the Seifert signatures. The three
SHA-256 pins below identify the source workbook archive, the refinement
and the attached proof data in that order.

```
4abb74bccddfa4d5d675294d9f6c3326fb16da5f4e7b829b7400890bff9f7ffd
7c27f80c2147c2b23c32a4454a017c3f28c95171ad0afbc15f31007d4795c2a9
643c9ac648e274b49ed4a228984958b0d3deb1e4afa0296db779bc0926e9abf0
```
