---
issue: 15787
summary: "Add the canonical-v2 dynamics feasibility gate over solver output, with contract-derived budgets, a cited lumbar:thoracic split check, and capped repair (CO-10 T2-WP4)"
dl_state: "in_review"
next_step: "Independent exact-head re-review of the contract-derived budgets and the live CoP/GRF branches, then wire T2-WP5 closed-loop forward replay"
branch: "ag/15787-wp4-canonical-v2-dynamics-grf"
---

## Review Resolution (FIX-NEEDED@9f0297ee42)

**Budgets are no longer free literals.** `DynamicsFeasibilityThresholds.from_pinned_contract`
is the supported constructor. It reads the SHA-pinned
`src/config/club_only_canonical_v2_thresholds.json` (`governing_issue: 15787`) through the
existing `canonical_v2_trial.load_canonical_v2_thresholds`, and takes the shared physical
ceilings from `AcceptanceGates` instead of re-declaring them:

| quantity             | now                           | source                                                           |
| -------------------- | ----------------------------- | ---------------------------------------------------------------- |
| actuator torque      | 200 N.m                       | `AcceptanceGates.max_actuator_torque_n_m` (was 250)              |
| friction             | 0.8                           | `AcceptanceGates.max_friction_coefficient`                       |
| peak normal force    | 3.0 x bodyweight              | `AcceptanceGates.max_normal_force_bw_multiplier` (was unbounded) |
| CoP support          | 85 % of frames inside         | `AcceptanceGates.min_inside_support_polygon_fraction`            |
| root force / moment  | 0.02 x BW, 0.02 x BW x height | pinned contract `max_root_*_bw_*`                                |
| GRF vertical balance | 0.05 x BW                     | pinned contract `max_grf_residual_bw_fraction`                   |
| tracking / closure   | 0.04 m, 0.005 m               | pinned contract                                                  |

Body mass and height are **required arguments**, because the contract states its root budgets as
bodyweight fractions; the previous absolute 15.0 N happened to equal `0.02 * 78 kg * g` for one
unstated athlete and would silently desynchronise for any other.

**Deliberate divergence, stated explicitly.** `AcceptanceGates.max_root_residual_n_m` is 1e-3 N.m
and governs a full-body Newton-Euler closure residual. This gate audits the canonical-v2 root
residual, which the pinned #15787 contract budgets as bodyweight fractions
(`max_root_force_bw_fraction`, `max_root_moment_bw_height_fraction`), so it follows the pinned
contract rather than the 1e-3 figure. The two CoP verdicts are no longer inconsistent: WP4 used to
fail a trajectory on a single excursion while `acceptance.py` allows 15 % of frames outside, and it
now applies the same 85 % fraction rule, so one trajectory cannot get two answers from the two
gates.

**The gate can no longer switch itself off.** `min_loaded_fz_n` is bounded to a quarter of body
weight, so a raised floor cannot silently drop support-polygon enforcement; a contact below the
floor records `cop_unresolved_below_load_floor`. A trajectory with no loaded contact now reports
`insufficient_ground_contact` instead of collapsing `inf` to `0.0` and passing. The inert
`is_loaded` flag is gone.

**ADR-0059 attribution corrected.** That ADR decides free-versus-coupled from marker observability
and states no torque ceiling in N.m, so the torque gate no longer cites it. What remains is the
ADR's actually-testable content: the cited regional split is evaluated from the frame's trunk
angles through `RegionalPrior.split_matrix(V2_TRUNK)`, whose `D * phi = 0` holds exactly when each
axis splits as `bruno2015_regional`. This replaces the caller-supplied `trunk_coupled` boolean that
defaulted to `True`; absent evidence now yields `trunk_coupling_evidence_missing` instead of a free
pass.

**Trunk DOFs share one definition with WP6 #15888.** The predicate is
`full_body_v2.is_trunk_coordinate` — one function in the module that declares `V2_TRUNK`, imported by
both work packages instead of re-declared in each, so `pelvis_*`, `spine_*` and `chest_*` are no
longer trunk in one WP and not the other, and the two cannot drift apart again.
`test_trunk_rule_is_the_shared_authority_not_a_wp4_copy` asserts identity with the authority object.

**Cross-checked quantities, not parallel norms.** `grf_vertical_balance_breach` compares the
foot-force sum against bodyweight, and `joint_tau_max_nm` is populated and exercised so a per-joint
capacity can reject what the global ceiling accepts.

**Honest naming.** The module audits the output of an inverse-dynamics solver; it is not itself a
dynamics computation, and the docstring now says so.

## Review Round 2 (Open Items From the Audit at `de01d0ca98`)

**The CoP fraction now counts frames, which is the unit its budget is stated in.** The round-1
resolution adopted `AcceptanceGates.min_inside_support_polygon_fraction` and claimed "one trajectory
cannot get two answers from the two gates", but the accumulator divided by
`(frame, foot)` pairs instead of frames. With both feet checked, a frame whose left CoP leaves its
patch was credited as a half-success, so the fraction was pulled toward 1 and was **more lenient**
than the gate it claimed to match. Measured on the new fixture: 3 of 12 frames with one foot outside
reported `21/24 = 0.875` here (pass) against `9/12 = 0.75` for `receipt_dynamics` (fail). A frame is
now supported only when every foot checked in it is inside its own patch, which is strictly
conservative — no trajectory that passed before can pass now that should not.
`test_cop_fraction_counts_frames_not_foot_checks` pins both the value and the verdict flip.

**The coupling opt-out is now legible from the result.** `require_trunk_coupling=False` remains the
caller's explicit way to switch the channel off, but it left no trace: a reader holding only an
`InverseDynamicsGateResult` could not distinguish "coupling verified" from "coupling never asked
for", which is the objection that removed the `trunk_coupled` claim boolean in round 1. The result
carries `trunk_coupling_checked`, and `peak_trunk_split_residual_rad` stays 0.0 when nothing was
measured rather than reporting a number that was never computed.
