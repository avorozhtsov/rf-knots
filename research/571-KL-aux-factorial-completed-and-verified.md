# 571 — KL/auxiliary factorial experiment completed and independently verified

2026-11-22T01:11 scheduled check: original four128update arms completed from F4506280. Worker8840/parent8790 actualwaitpid raw_wait_status0/actual_exit_code0 in OS_EXIT-v2.json. No native/G training, model adoption/export, source or frozenF changes.

Independent persisted-data verifier exec actualexit0 (0.169189CPU seconds), no model forward/search/update. Exact plan/input hashes, protected F/REF/native/MAIN manifests, four128draws, all64baseline scores equal, both32/128horizons, all16factorial strata independently checked. All four arms have101verified-intermediate updates; noKL arms have exactlyzeroKL and no teacherforward. All512updates preserve oneAdamW and full-vector50:50 with original absolute balance phase. Arithmetic contrasts independently recomputed from raw per-context scores. Report2854.170777CPU seconds<7200, peakRSS2482765824bytes<8GiB.

## Interpretation

Removing KL is not uniformly helpful in this small fixed-stream experiment. At128updates, random/L1000 root NLL improves by0.0243398994 relative to KL (auxiliary retained), while random/L1000 intermediate NLL worsens by0.0194804259. MAIN/L1000 effects are small and worsening at both root(+0.0018293766) and intermediate(+0.0005997177). Under no auxiliary the signs are the same. At32updates, several signs differ; do not select the nicest horizon.

Auxiliary removal is also not a universal fix. On random/L1000 probes it worsens rootNLL by0.0125906169 and intermediateNLL by0.0070979297 with KL; signs remain worsening withoutKL. MAIN effects are mixed/smaller. At128, observed interaction magnitudes are at most0.0014337003NLL across these strata, descriptive only. No significance or universal negligible-interaction claim.

These are single witnessed-action probabilities on TRAIN probes, not search-solved L1000, validation gain, global optimality or proof of which loss caused long-run stagnation.64contexts/16groups, one startingF/one fixed128update stream, MCTS-draw-group-disjoint but not independent heldout or guaranteed historical/F-objective-disjoint. Unknown alternative actions are not failures. Root-versus-intermediate redistribution remains a plausible mechanism requiring actual search validation. The existing noKL implementation remains available; no automatic weekly/native launch or score-based model selection follows.

Human seven-day validation acceptance scheme and B/F weekly baseline require a concrete prospective validation/search and compute protocol; no new scientific attempt is inferred from this completion heartbeat. NativeF remains intentionally paused, all old comparisons consumed. Same ACTIVE3h/chat/preferences savedprompt must transition to VERIFIED_COMPLETE and notify this result once; no rerun evaluator/arms/verifier.

## All prespecified contrasts (NLL; negative is better)

| Horizon/source/weight/context | RemoveKL withaux | RemoveKL noaux | Removeaux withKL | Removeaux noKL | Interaction |
|---|---:|---:|---:|---:|---:|
| 128/random/L10/intermediate | +0.007554136 | +0.007826522 | +0.008738820 | +0.009011205 | +0.000272386 |
| 128/random/L10/root | -0.032911330 | -0.033874802 | +0.019189887 | +0.018226415 | -0.000963472 |
| 128/random/L1000/intermediate | +0.019480426 | +0.020914126 | +0.007097930 | +0.008531630 | +0.001433700 |
| 128/random/L1000/root | -0.024339899 | -0.024746507 | +0.012590617 | +0.012184009 | -0.000406608 |
| 128/retained/L10/intermediate | -0.002207507 | -0.001306322 | -0.000454391 | +0.000446794 | +0.000901185 |
| 128/retained/L10/root | -0.005248792 | -0.004931600 | -0.000480706 | -0.000163514 | +0.000317192 |
| 128/retained/L1000/intermediate | +0.000599718 | +0.000901982 | -0.001473736 | -0.001171472 | +0.000302264 |
| 128/retained/L1000/root | +0.001829377 | +0.001916262 | +0.001401978 | +0.001488863 | +0.000086885 |
| 32/random/L10/intermediate | +0.001026142 | +0.000770289 | +0.002663109 | +0.002407257 | -0.000255853 |
| 32/random/L10/root | -0.000212498 | -0.000142507 | +0.002060287 | +0.002130277 | +0.000069991 |
| 32/random/L1000/intermediate | -0.000777192 | -0.001117300 | +0.001544856 | +0.001204748 | -0.000340108 |
| 32/random/L1000/root | +0.002691157 | +0.002722763 | +0.002075583 | +0.002107188 | +0.000031605 |
| 32/retained/L10/intermediate | +0.000296311 | +0.000220788 | -0.000227553 | -0.000303076 | -0.000075523 |
| 32/retained/L10/root | +0.000582000 | +0.000624334 | -0.001211937 | -0.001169603 | +0.000042334 |
| 32/retained/L1000/intermediate | +0.001681525 | +0.001567736 | -0.000528768 | -0.000642557 | -0.000113789 |
| 32/retained/L1000/root | +0.004949693 | +0.005175246 | -0.001235196 | -0.001009643 | +0.000225553 |

## SHA256

Namespace artifacts/F-KL-aux-effects-v1.

- `PLAN-v2.json`: `652d4074138c7f44b20abd06dc8729fc6cd395c9cdd3937974df363d15ecc398`
- `OS_EXIT-v2.json`: `5d8baea65e89846cbe6ef6706ecb1e44879ef57055e0c875c09865f0eb1b9e3c`
- `COMPLETED.json`: `8a3a0951f0bd2c599de53cad8e86b3a0285cd8d126aeaa9763c072634c41cb47`
- `report.json`: `bd86ec2b194e8ca7467b1490c95b6d7cc56caab2645ea06bfebc7f2dc97721ee`
- `VERIFIED.json`: `2f901e60207a9f1245067d7d36486584cc3ea4ad63e699f35b8bc1aeeea1e4e9`
