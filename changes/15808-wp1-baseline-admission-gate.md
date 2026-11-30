---
issue: 15808
summary: "Add canonical-v2 MuJoCo baseline admission contract and fail-closed gate (WP-1)."
dl_state: "in_review"
next_step: "Independent review; leave PR unarmed per owner"
branch: "ag/15808-wp1-baseline-admission-gate"
---

Added `src/shared/python/optimization/canonical_baseline_admission.py` implementing `BaselineAdmissionThresholds`, `TorqueChannelDecomposition`, `AdmittedIntervalRecord`, `BaselineAdmissionInput`, `CanonicalBaselineAdmissionResult`, and `evaluate_canonical_baseline_admission` (Refs #15808, Refs #15493).
