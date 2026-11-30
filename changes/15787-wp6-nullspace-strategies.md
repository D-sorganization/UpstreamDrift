---
issue: 15787
summary: "Add shared null-space body strategies with an independently audited constraint residual, singular-Jacobian refusal, and per-joint observability (T2-WP6)"
dl_state: "in_review"
next_step: "Independent exact-head re-review of the live constraint gate and the projector audit, then consume in T2-WP5 closed-loop replay"
branch: "ag/15787-wp6-nullspace-strategies"
---

## Review Resolution (FIX-NEEDED@d0118b5b38)

**The constraint residual is live and scale-free.** `shared_constraint_residual` reports the
relative row-space leak `||J*dq|| / (||J||_2 * ||dq||)` instead of an absolute newton-metre number
that the construction forced to rounding zero, so `constraint_tol` means the same thing for any
Jacobian units and is validated to lie in `(0, 1]`. The branch is now reachable: a caller (or a
test) can seed `strategy_directions`, and a direction outside `ker(J_shared)` is rejected with
`shared_constraint_tolerance_exceeded` rather than being trusted. `test_constraint_gate_is_live_for_an_out_of_kernel_direction`
drives that branch with a row-space vector and asserts the envelope stays empty.

**Observability is audited against an independent projector.** `_obs_from_analysis` now compares
`diag(B * B.T)` against `diag(I - J+ * J)` from `np.linalg.pinv`, a different code path from the
`vh[rank:].T` slicing that builds the basis, and raises when they disagree. The report carries
`null_projector_diag` and `basis_projection_deviation` so a reader can recompute the claim, and
`row^2 + null^2 == 1` is no longer the suite's evidence for it. This also pins the boundary the
review flagged: the module ranks with an absolute `singular_tol` while `pinv` ranks relatively, and
the two now fail closed instead of silently disagreeing.

**No clamp that launders a broken basis.** The projector agreement check runs _before_ any clamping,
so an out-of-range basis raises — which is what `nullspace_proposals` consents to ("fail closed
instead of inventing a closure"), and what `test_broken_basis_raises_instead_of_clamping_into_a_valid_score`
drives with a basis scaled by 2. The `min(1.0, max(0.0, .))` on the null fraction is deliberately
**kept**, because it is numerically required rather than a cover-up: once the deviation check has
passed, `diag(B·Bᵀ)` is within `basis_tol` (1e-9) of a true projector diagonal, so it can still be
fractionally outside `[0, 1]`, and taking `sqrt` of that yields `nan` and an opaque
`invalid joint observability entry` instead of the projector message. It can now move a value by at
most `1e-9`; before this change it could move an arbitrarily wrong basis to exactly `1.0`.

**The sibling module's rank-deficiency refusal is restored.** `analyze_grip_jacobian_nullspace`
raises on `is_singular` in `propose_nullspace_offsets`; this module dropped that check. Both
`compute_joint_observability` and `generate_and_qualify_nullspace_strategies` now refuse a
rank-deficient shared Jacobian by default, and `allow_singular=True` surfaces the flag on
`NullspaceStrategyReport.is_singular` with the "not a global feasibility proof" caveat.

**Amplitudes are bounded by the preregistered replay budget.** The default is now `(-0.02, 0.02)`
and `amplitude_budget_rad` defaults to `admission.PREREGISTERED_TOLERANCES["replay_joint_rms_rad"]`
(~0.0349 rad); the previous `+/-0.05` default and the `+/-0.10` test amplitudes exceeded the whole
recorded budget and now raise.

**Trunk DOFs share one definition with WP4 #15886.** `_TORSO`'s substring list, which counted
`pelvis_*`, `spine_*` and `chest_*` as trunk while WP4 did not, is gone. The predicate is now
`full_body_v2.is_trunk_coordinate` — a single function in the module that declares `V2_TRUNK`,
imported by both work packages rather than re-declared in each, so the trunk DOF set cannot drift
between WP4's torque ceiling and WP6's strategy weights. `test_trunk_rule_is_the_shared_authority_not_a_wp6_copy`
asserts identity with the authority object. `_infer_weights` no longer falls back to a positional
half-split that would label arbitrary coordinate blocks as `torso_led`; it raises when no trunk or
arm DOF is present.

**Envelope exclusion, unchanged.** The filter on `c.passed` before building bounds was already
correct and is untouched; the test now additionally asserts the rejected amplitudes are absent from
the envelope bound rather than only comparing counts.

## Follow-Up: Declared Weights Must Not Run the Default Inference

Re-auditing this head by execution found one defect that the review fixes themselves introduced. The
entry point called `_infer_weights` before looking at `strategy_weights`, so a caller that declared
its own weights still ran into the inferred defaults' guards: a joint set with no arm DOF aborted
with `no arm/wrist coordinate in joint_names; arm_wrist_led is empty`, and one with no trunk DOF
with `no V2_TRUNK coordinate in joint_names` — even though the inferred map was discarded by the very
next statement and neither default strategy had been requested. A guard on a value the caller
overrode is not a contract, it is a spurious failure at a public boundary, and it would have bitten
the first WP5 caller that named its own strategies.

The inference is now the `else` branch of the override, so its refusal only applies to the
`torso_led` / `arm_wrist_led` pair it actually produces.
`test_declared_weights_do_not_run_the_default_inference` drives both name sets (no arm DOF, no
trunk DOF) through declared weights and asserts the report carries exactly the caller's strategy;
the inferred-path refusal is still pinned by `test_infer_weights_refuses_a_positional_guess`. No
other behaviour, error text or budget changed.

## Guard: The Scale-Free Residual Is Now Pinned by a Test, Not Only by a Probe

Merging main and re-auditing by mutation rather than by reading showed that the repaired residual
had no regression guard. Replacing `shared_constraint_residual(j_shared, dq, j_norm=j_norm)` with
the original `np.linalg.norm(j_shared @ dq)` — the exact defect item 1 of the change request at
`d0118b5b38` was about — left the whole suite green. The reason is arithmetic, not oversight: for a
vector inside `ker(J)` both formulas are floating-point rounding, and on this fixture they differ by
at most 7.2e-17, far inside the `abs=1e-12` the existing test compares with. So the assertion that
looked like evidence for minimum 1 could not distinguish the relative leak from the absolute figure,
and the scale invariance that does prove it was only ever run as a throwaway probe.

`test_constraint_residual_is_relative_not_an_absolute_figure` closes that. A seeded pure row-space
direction has a relative leak of exactly `1.0` in any units, because
`||J*v1|| / (||J||_2 * ||v1||) = sigma_1 / sigma_1`, while an absolute figure would report
`||J||_2 * ||dq||` and move with the scale factor. The test runs the same constraint geometry at
`1x`, `1e6x` and `1e-6x` Jacobian units, asserts the seeded `torso_led` residual is `1.0` at every
scale, and asserts the unseeded kernel strategy still reports inside `constraint_tol`. Verified
red then green: against the absolute revert it fails at the first scale (`AssertionError: scale 1:
a row-space direction must leak the whole constraint`); against this head it passes, and all five
reverted fixes now fail the suite instead of four of five.
