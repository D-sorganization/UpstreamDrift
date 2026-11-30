---
issue: 16066
summary: "Add Stage B3 PR 3 physics conservation and sign-check QC gates; the early-downswing window and the face-ball interpenetration bound are mandatory, trend verdicts use distributed statistics, and every threshold bound must be finite, non-negative, and strictly positive wherever the metric cannot go negative"
dl_state: "in_review"
next_step: "Independent exact-head re-review by a provider other than Qwen or Gemini at the repaired head, then squash auto-merge"
branch: "ag/16066-pr3-physics-conservation-gate"
paths: "src/tools/qc_gates/physics_conservation_gate.py, tests/unit/tools/qc_gates/test_physics_conservation_gate_16066.py, changes/16066-pr3-physics-conservation-gate.md"
---

Adds `src/tools/qc_gates/physics_conservation_gate.py` with three fail-closed gates
for epic #16066 Stage B3: force-plate lead/trail loading with early-downswing CoP
migration, clubface-ball contact geometry, and post-impact ballistics with an
impulse-momentum internal-consistency check.

The review at `8e54d2ce89` found two fail-open behaviours, both repaired here:

- `check_lead_cop_and_grf_shift` defaulted `window_start_s`/`window_end_s` to `None`,
  so the documented early-downswing claim was satisfied by the whole swing whenever a
  caller forgot to name an interval, and both trend metrics were two-point endpoint
  differences that a single outlier sample could manufacture. The window is now
  mandatory (finite, `window_end_s > window_start_s`, at least `MIN_WINDOW_SAMPLES`
  in-window samples), `times_s` must be strictly increasing, and the verdict uses
  median-half deltas; the endpoint deltas stay published as diagnostics.
- `check_clubface_ball_contact` bounded the surface gap only above, so a face centre
  sitting on the ball centre reported verified contact at
  `min_surface_gap_mm = -21.335`. The gap must now stay within
  `[-max_interpenetration_m, max_surface_gap_m]`. The lower bound is caller-declared
  rather than defaulted: how much overlap is physical depends on whether the producing
  solver models compliant contact and the repo holds no governed value for it, so
  omitting it fails closed instead of the gate inventing one.

The follow-up bound in that review is closed at `aa027e009b`'s successor: the four
remaining verdict thresholds (`min_cop_shift_m`, `min_lead_share_rise`,
`min_displacement_m`, `min_apex_rise_m`) carried no validation at all, so a non-finite
or sign-flipped bound silently deleted the criterion it configures, because
`measured < float("nan")` is always False. Measured on `aa027e009b`: flat CoP with
constant plate forces returned `passed=True` on the NaN bound and on `-1e9`, and a
stationary ball with a matching zero-impulse report was certified airborne. All eight
bounds now pass through one `_threshold_failure` helper requiring a finite,
non-negative value, which also replaces the three duplicated hand-written checks. No
default changes, so a valid caller sees identical verdicts and identical reason text.

`check_post_impact_ballistics` compares the _reported_ velocity change with the
_reported_ impulse, so its residual is now documented and worded as an
internal-consistency check on the exported record rather than independent evidence of
conservation; that would need an impulse measured separately from the velocities.

`GOLF_BALL_RADIUS_M` / `GOLF_BALL_MASS_KG` are now re-exported from the governed
`src/shared/python/core/physics_constants.py` instead of duplicated as literals; the
values are bit-identical, so no measured behaviour changes. A single clubface sample
now broadcasts across a multi-sample ball trajectory, matching the existing
single-ball case.

A third fail-open of the same class survived the non-negative rule and is closed at
`0632a05778`'s successor. Requiring only non-negativity still permits `0.0`, and on a
metric that cannot go negative a zero bound is unfailable for exactly the reason a NaN
bound was: `0.0 >= 0.0` always holds. Measured on `0632a05778`, `min_displacement_m=0`
with `min_apex_rise_m=0` reported `passed=True` and "Post-impact airborne motion
verified" for a ball whose every sample is identical. Displacement is a norm and apex
rise is measured against a sample that the maximum already contains, so neither can
fail a zero bound; both motion bounds must now be strictly positive. The two signed
trend bounds deliberately keep accepting `0.0`, because there a zero bound still means
"must not move the wrong way", which is the sign check this gate is for. No default
changes, so a valid caller sees identical verdicts and identical reason text.
