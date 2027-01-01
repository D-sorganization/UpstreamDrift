# Swing Family Dynamics Admission

Use `swing_comparison.family_admission.admit(record, bundle, evidence)` for
a completed, unverified WP-11 attempt and a loaded WP-1 solver trajectory.
The producer supplies both canonical digests, its allocation model, the WP-20
halving report and the constrained solution on the original sample clock.
The report must resolve the retained frequencies and meet the 0.05 mph,
2% strain and 3% per-joint change limits. Requested speed allows 0.1 mph.
Halving limits are inclusive with WP-20's floating-point convention
(`math.isclose` at `rel_tol=1e-12`), so a computed boundary ratio is not
rejected through rounding. The bundle `spec_hash` may be the WP-11
`SwingFamilySpec` digest or the WP-1 `SwingVariationSpec` digest for the
same speed/tempo and arc request. The WP-1 digest is accepted only when
`plane_tilt_deg`, `lag_delta_deg`, `face_rotation_scale` and
`lateral_shift_scale` are at their defaults, because WP-1 cannot express them.

A passing evaluation promotes to `verified` only for evidence sealed at the
trusted admission-producer boundary with `seal_evidence(payload, key=...)`
(HMAC-SHA256 over the canonical payload; `admit` verifies it against the
`UPSTREAMDRIFT_ADMISSION_RECEIPT_KEY` environment variable) and carrying no
synthetic provenance markers (`fake`, `test-only`, `synthetic`, `fixture`) in
the producer, allocation-model or calibration identifiers. Unsealed,
tampered, unkeyed or synthetic-marked evidence that otherwise passes stays
`unverified` with no receipt; caller-assembled payloads alone never verify.

Use right-handed Z-up SI coordinates with ground at z = 0. Both ground
wrenches act on the body about the same world origin. Sum each pair and
compare to the independent floating-base demand after other external loads.
Each Euclidean residual must be at most 1e-6 N or 1e-6 N·m per WP-6.
Inactive or zero-normal contacts require zero wrench. Loaded soles require
positive compression and a circular Coulomb cone. For positive solver
forces, project (−My/Fz, Mx/Fz) relative to the sole centre into its yaw
frame and require both coordinates inside the supplied support rectangle.

Supply all body-coordinate bounds in native order. Each actuator maps to
one body coordinate. Use active torques with passive and grip terms
accounted for separately. Compare to [measured strength surfaces](../development/strength_surface.md)
at the solver angle and signed angular rate. Never extrapolate.

Invalid or misaligned evidence raises. Infeasible attempts retain the first
limiting constraint. Only a full pass on trusted sealed evidence yields a
new verified record with the canonical evidence digest. Retain the inputs
to reproduce the decision. The digest binds the data; the producer MAC
authenticates the sealing boundary.
Run `python3 -m pytest tests/unit/swing_comparison/test_family_admission.py`
for synthetic checks. Live kinetics and calibration remain unqualified.
