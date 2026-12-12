# Independent review: isolated fixture metadata freeze

2026-11-03. Narrow addendum to511, whose immutable SHA is
`b2da8cc3d75dd50b6fedc7514f85a5cfecf31fe31b3a505eb7078ebce779ef8a`.
The reviewer performed static/read-only inspection, not RF searches, replay,
model updates, process control, STOP/origin/native writes or a cutover. Only
this new review document was written;511 and failed V1 evidence are unchanged.

## Actual V1 failure and repair scope

The preserved V1 log reports330 passed and2 failures, both disposable bootstrap
tests. The traceback points to the bootstrap's actual line44 assertion that
RF_KNOTS_COMPACT_ROOT equals its disposable root. Existing common-v31a
CompactPythonChild copies the parent's three RF opt-in environment values into
Python children, overriding the fixture's environment. Thus a pytest process
started with the production archive bridge could not give these disposable
children their intended separate roots. This explains the observed assertion;
it is not evidence of failed RF collection, native training or a transaction.

V2 changes only the metadata-test runner: a separate -S interpreter removes
RF_KNOTS_COMPACT_V31/ROOT/WRITE before site.main(), then invokes pytest. Even if
the launching parent reapplies those values, removal occurs inside the new
test interpreter before site/archive installation. Production reader, runtime,
collector bootstrap, guard policy, native model/objective and controls are not
changed. STARTED schema identifies the separate isolated-fixture review version;
V1 FAILED/tests.log/input map must remain preserved. This is not an RF collector
retry or permission to clear an RF transaction.

The source binding additionally requires the V2 preparer and its test in the
externally reviewed closure. Static comparison against511 found exactly one
changed previously listed file: this source binding. All other32 snapshot
entries remain byte-identical. Its code change is the two required file names.

## Verdict and validation limits

No unresolved concrete blocker identified in this narrow repair.511's scoped
implementation findings/limitations still apply, with the source-binding hash
superseded below and V2 freezer/test added. Parent reported the isolated selected
suite actually passed334 tests in4.96s; the reviewer did not rerun it. The
exclusive V2 metadata freeze must retain its own actual log/exit and revalidate
all externally pinned inputs before any writer-driver action. A passing metadata
review is not a native release, successful transition or source-health proof.

Parent supplied the new217-entry map at
`artifacts/v33-source-cutover-inputs-v2.json`, SHA
`0389f42abad872309bb9165865ccfdf9ac3af0eeb13ef0871fcd996fcb4a858f`.
Its actual content is independently checked by the metadata freezer; this
document does not replace that verification or any live/barrier requirement.

## Exact review bindings (SHA256)

```text
9ef87c3db821156806b9a27cb703689118668e2506536532220e14772d60b1d3 scripts/prepare_v33_source_cutover_v2.py
b8cdcd13c5c709c465252111202d51e3604fda99d822dcf145bb6336652b0dec tests/test_prepare_v33_source_cutover_v2.py
dd3f64a34a5761a2f7a58ca7ba5a879a15a129d84c434a36a67245125102a17d scripts/v33_source_binding_v1.py
b2da8cc3d75dd50b6fedc7514f85a5cfecf31fe31b3a505eb7078ebce779ef8a research/511-v33-source-cutover-independent-review.md
66e5a2f448a40c4ac535ae993402964c0c8c018f9e56526c96ef5051d301b2f1 artifacts/v33-source-cutover-review-v1/tests.log
81bfbca7939d2e33177085670adecd34e31d69a0a5994941d9caa14bc9daf906 artifacts/v33-source-cutover-review-v1/FAILED.json
0389f42abad872309bb9165865ccfdf9ac3af0eeb13ef0871fcd996fcb4a858f artifacts/v33-source-cutover-inputs-v2.json
```
