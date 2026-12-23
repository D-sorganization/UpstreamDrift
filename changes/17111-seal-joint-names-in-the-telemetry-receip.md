---
issue: 17111
summary: "The warm-start step-schedule telemetry receipt now seals the ordered joint names, so a renamed or re-ordered skeleton can no longer reuse another run's self-verifying receipt"
dl_state: "in_review"
next_step: "independent exact-head review, then merge-queue arm by a non-codex reviewer"
branch: "feat/upstreamdrift-17111-slice-12221917"
paths: "src/shared/python/impact_optimization/warm_start_telemetry_gate.py,tests/unit/impact_optimization/test_warm_start_telemetry_gate_14561.py"
---

Pre-fix receipts (payload without the joint_names key) no longer verify by design; no persisted receipt fixture exists in the repo, so nothing needed regeneration.
