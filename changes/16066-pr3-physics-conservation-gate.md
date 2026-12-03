---
issue: 16066
summary: "Add Stage B3 PR 3 physics conservation and sign-check QC gates; the early-downswing window and the face-ball interpenetration bound are mandatory, verdicts use outlier-resistant statistics, every threshold bound must be numeric, finite, non-negative, and strictly positive wherever the metric cannot go negative, the impulse tolerance must stay below the record's own momentum change, and a lone first sample is not the ballistics launch baseline"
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

A fourth fail-open of the same family survived all three bound repairs, because it is
in the verdict _statistic_ rather than in its bound: `check_post_impact_ballistics`
judged `apex_rise_m = max(z) - z[0]`, an extremum, so one anomalous altitude sample was
enough to reach the required rise. Measured on `d83ec6c7bf`, a flat 3 m roll at constant
height whose third sample carried a single 0.17 m glitch returned `passed=True` with
"Post-impact airborne motion verified" while clearing displacement and the residual by
construction. Flight is continuous, so a height present at exactly one instant and absent
at both neighbours is a spike, not an apex; the verdict now uses the largest rise the
record holds across two consecutive samples, which can only ever be lower than the
untrimmed peak. `apex_rise_m` stays published unchanged as the peak diagnostic and
`apex_rise_sustained_m` records what was judged, mirroring how the force-plate trends
already publish `cop_shift_endpoint_m` beside the median-based verdict. No bound or
default moved.

The bound guard also refused to run on the failure mode it names. Its stated source of a
bad threshold is "a missing cell in a config or an export", which for YAML decodes to
`None`, not NaN; `math.isfinite(None)` raised `TypeError` straight out of all three gates
instead of returning the `PhysicsGateResult` their callers inspect. A non-numeric bound is
now reported with the same wording as a non-finite one.

A fifth fail-open of the same family survived all four earlier repairs, and unlike the
two left for the owner it needs no number invented by a lane. `impulse_tol_ns` bounds the
residual, but the residual of an export whose impulse channel is missing or zero-filled
is exactly the reported momentum change, so a tolerance reaching that magnitude agrees
with such a record by construction. Measured on `627e3c93b6`, a sampled arc given
`np.zeros(3)` in place of the impulse and `impulse_tol_ns` set to the momentum change it
is supposed to explain (2.1391 N\*s) returned `passed=True` with "reported impulse agrees
with the reported momentum change". The budget is therefore taken from the caller's own
record instead of capped by a constant chosen here: the tolerance must stay below
`momentum_change_ns`, which is now published in `metrics` beside the residual it bounds.
A zero momentum change is left to the residual comparison, where a zero tolerance still
means "report no impulse" rather than certifying anything.

A corrupt first sample is not left to a new length constant. When that sample
sits at least `min_displacement_m` from sample 1 and sample 1 sits within that
same floor of sample 2, displacement and the sustained apex are measured from
sample 1. The floor is the caller's existing motion bound. A stationary ball
whose first sample is a dropout or a zero-fill no longer clears either motion
verdict. A coarse arc that never repeats a point is still measured from sample 0.

One measured fail-open stays with the epic owner: `max_surface_gap_m` is
validated but uncapped, so `max_surface_gap_m=1e6` still reports contact at a
978.7 mm face-ball gap. Capping it needs a budget registered in
`src/config/parity_tolerances.yaml`, not a number invented here.
