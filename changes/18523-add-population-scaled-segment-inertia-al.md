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
