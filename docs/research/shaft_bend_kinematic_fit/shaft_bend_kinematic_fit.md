# Shaft Bend Kinematic Fit — Calculation Reference (C10 Standalone Slice)

This record describes the **kinematic** shaft-bend least-squares fit in
`src/shared/python/motion_matching/shaft_bend_fit.py`. It satisfies the
calculation-level reference asked for in the #15464 independent review, with
an explicitly **narrow** acceptance scope. End-to-end hand-model validation
(#15150 C13, impact-card and flight comparison, bent-shaft bundle) remains on
the hand-model track and is **not** claimed here.

## Assumptions

- The emitted `club_shaft_chain` lumped model and MJCF primitive order (Rx
  then Rz about club x and z) are the kinematic truth for marker propagation.
- Twist is not fitted; head roll is confounded with face-roll calibration.
- Targets are club-frame marker positions after rigid removal via shaft markers
  (`club_frame_targets`).
- Bend is a sum of static beam shape amplitudes per plane (`shape_basis`), with
  `max_tip_slope_deg` limiting the **combined** tip slope (sum of amplitudes per
  plane), not each amplitude independently when `shapes_per_plane = 2`.

## Method

Whole-trajectory `scipy.optimize.least_squares` over shape amplitudes with
marker residuals, second-difference smoothness, ridge toward straight, optional
contact breaks, and box bounds. With two shapes per plane the solver uses
variables `(t, u)` per plane with amplitudes `(u, t - u)` so the box bound on
`t` enforces the documented combined tip-slope limit.

## Impact Weighting Near Contact (#15443 F9)

`fit_shaft_bend(..., frame_weights=...)` scales each frame's marker residual
rows by a non-negative weight; the reported `rms_m` and `marker_rms_m` stay
unweighted. `impact_frame_weights(frames, contact_frame, sample_rate_hz,
weighting)` gives the profile

`w(t) = 1 + (g - 1) * 2 ** -((t - t_contact) / h) ** 2`

with `g = impact_weight_peak_gain` (4.0) and `h = impact_weight_half_width_s`
(0.01 s, about 3.6 samples at 360 Hz) from `shaft_bend_fit_settings.json`.
Both values are chosen, not measured; their rationale is in the file's
`sources`. `w` is the marker-residual row multiplier, so the frame's squared
cost carries `w ** 2` (a gain of 4 is 16 times one frame in the cost).
Without `frame_weights` the fit is unchanged (unit weights give an identical
result, tested). At least one frame with markers must carry a positive
weight, and the profile must be a validated `ImpactWeighting`.

Why: the F3 delivery audit attributed about 0.9 deg of lost spin loft and
1.5 deg of attack to fit error at contact, where the head turns on the shaft
within a few samples and the smoothness term flattens the turn. On a synthetic
driver load with a one-sample-wide 4 deg lead kick at contact, the weighted
fit recovers the contact tip slope more closely than the unweighted fit
(`tests/unit/motion_matching/test_shaft_bend_impact_weighting_15443.py`).

Not claimed: the effect on the captured delivery (spin loft, attack) and on
flight. That rerun is #15443 F10 and needs the private capture.

## Acceptance Criteria (This Slice Only)

Software acceptance for the standalone solver is **only** the unit suite:

```bash
python3 -m pytest tests/unit/motion_matching/test_shaft_bend_fit.py \
  tests/unit/motion_matching/test_shaft_bend_impact_weighting_15443.py -m unit --timeout=120
```

That suite covers synthetic recovery, MuJoCo kinematic parity, identifiability,
contact breaks, contracts, and the #15464 two-shape combined tip-slope bound
regressions. A green run is necessary and sufficient for this slice; it is **not**
physical acceptance of a captured swing fit.

## Out of Scope (Deferred)

- Real-swing bend fit with rigid-club double-counting resolved (C23 club-root
  refit). The spec half of C23 is done: `apply_shaft_chain` now attaches the
  shaft markers (the club cluster outside the head triad) to chain link 0
  through the `ClubheadShaft` frame, so in the engine a bend past joint 0 moves
  only the head markers (`tests/unit/motion_matching/test_shaft_chain_markers.py`).
  The refit of the lead wrist and closure with the club root following the
  shaft markers still needs the private capture and is not run here.
- Bent-shaft bundle, impact-card, or flight before/after comparison (#15150 C13).
- Any Explorer or live playback integration.

## Limitations

Kinematic only; no shaft elasticity dynamics, no contact forces, no
cross-engine replay receipt.