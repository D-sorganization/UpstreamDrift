---
issue: 17167
summary: "Adds the three discriminating survivor tests that no open PR pins for the spatial inertia gate: the verifier schema_version re-check against a re-sealed v2 receipt, the math.isfinite(inv_tol) clause with an overflowed tolerance bound, and each non-empty audit clause of the recomputed epic_ready_to_close verdict. Test-only, module skips until 16900 lands; each of four mutations turns exactly its own refusal tests red and every control green."
dl_state: "in_review"
next_step: "Merge after 16900 lands the gate runtime; items 5 and 6 of 17167 stay on that branch"
title: "Test(Physics): Pin Spatial Gate Verifier and Readiness Survivors (#17167)"
branch: "feat/upstreamdrift-17167-slice-12231120"
paths: "tests/unit/physics/test_spatial_gate_survivor_hygiene_17167.py"
---
