---
issue: 18523
summary: "Add population-scaled segment inertia alternatives and partition checks"
---

Record `body_segment_parameters/segment_solids.py` as UD-only in the generated
seam inventory against the unchanged Tools pin. Reproduced the missing-path
failure before generating the single fragment; the inventory and seam checks
then passed. All six unit-test-gate shards passed at the incoming PR head.
Independent review of the updated head remains the next step.

Synthetic segment/seam regressions and the local DbC/core/utils subset passed.
The sparse checkout omitted the fixture-dependent canonical-float, gravity-guard,
and subject-handedness core modules from that passing subset. Repository lint
and formatting passed; `scripts.pre_pr` remains absent at this PR head.

## Review Repair for PR #18526

Validate the bilateral feet mapping before loading any segment rows. Six new
synthetic regressions first reproduced the missing/incomplete mapping failures;
they now require descriptive TypeError/ValueError and no segment generation.
A read-only mapping produces the same segment records as a dictionary.
Document the fixed foot taper that makes the toe-side cut endpoint shallowest.

All 28 body-segment unit tests, repository Ruff lint/format, the seam inventory
check and design-manual governance pass. The pre-PR module remains absent.
Branch: `dwight-cx-fix18526`, pushed to `dwight-cx-inertia18523/fix` in PR #18526.
The repair commit is recorded in the PR handoff. Independent exact-head review
is next; no approval, arming or merge is performed.
