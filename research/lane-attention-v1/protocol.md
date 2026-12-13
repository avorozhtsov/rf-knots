# Variable length routing with a single target

Primary transfer test from the pinned 232 mixed-sign cases on five
to eight strands in goal-long-v1. Preserve the endpoints as knot
types, scramble both diagrams independently with up to five distinct
cyclic braid relations and far commutations each. Require a change in
unsigned circular pattern. Reverse the initial scramble, use the given
CC switches and apply the goal scramble. Test both directions. Every
path certificate must meet the absolute signature difference divided
by two to count as minimum CC. Do not use lower bounds or reference
moves during search. Search to a specified word up to cyclic rotation.
Matched beam four, 64 parent expansions, up to 17 layers. Search
for L1000, reprice successes at L10, call a path feasible rather than
shortest in moves unless separately proved. Compare a frozen four-lane
CNN with clipped local three-letter rasters and full strand adjacency,
cyclic Hamming, and a new learned policy. Primary count is achieved
minimum CC, misses included. Also report solution count and paired
differences on common successes. Whole-system comparison, unmatched
inference time. Further experiments must include an actual free-unknot
test. No changes to F or UnknotDB training inputs.

Train once on 1,228,800 different ordered pairs from 15 length/strand
bins. Each route consists of 2 to 5 switches plus at least two zero-CC
moves. These are witnessed upper bounds. They can contain shortcuts.
Assign 30 percent toward a known reducible target and 30 percent from
one. Require non-unit determinant on all remaining endpoints. Exclude
all literal test endpoint words up to rotation. This guards word
identity, not knot identity. Hold out lengths and endpoint families
only where explicitly reported. No neural checkpoint selection on
test outcomes. Deterministic one pass, final weights only, AdamW with
no KL and positive legal score gradients on every example. Recheck
all recorded moves independently. No result in this study alone
establishes a new catalogue bound.
