# Direct Wrist Angles From Calibrated RW3 Poses

Use `src.shared.python.anatomical_angles.rw3_wrist.rw3_wrist` with the original
`RW3Adapter.load()` result. Generic marker filtering discards the rotations.
The output keeps input order and uses radians. Serialize with
`json.dumps(asdict(result), allow_nan=False)`. Keep the source timestamps.

## Input and Calibration

Supply the upper-arm and hand sensor keys, side `L` or `R`, and named world
digitizations in metres from the neutral pose. For each of the elbow
epicondyles (`ELa/b`), wrist styloids (`WRa/b`) and metacarpals (`MCa/b`),
a is on the radial side and b on the ulnar side. Establish correspondence
independently. An unlabelled point array alone cannot establish this order.

Only use `mount_convention="sensor_in_neutral"` after confirming the file's
direction convention. Each stored sensor pose S maps sensor to neutral
coordinates. The neutral transform N maps neutral to world coordinates.
The moving pose P maps sensor to world coordinates, with axes as columns.
For each sensor the rigid motion from digitization to sample is

`D = P (N S)⁻¹`.

An all-zero sensor record is missing calibration. The calculation rejects
missing mounts, occlusion and degenerate axes. Never substitute an identity
mount or interpret the first dynamic sample as anatomical neutral.

Move the elbow midpoint and epicondylar line with the arm. Move the wrist
midpoint with the hand. The ulna proxy has proximal Y from wrist to elbow.
Project ELa − ELb normal to Y for Z, reversing that line on the left.
Build the neutral hand frame with Y from metacarpal to wrist midpoint.
Use the sum of the unit WR and MC transverse directions for its projected
Z, again reversing on the left. Normalize axes and take X = Y × Z.
Apply the hand motion's rotation to that calibrated frame. Reject norms
below 1e−8 in metres for lengths or dimensionless for normalized directions.

## Wrist Angles Derived From Digitized Landmarks (#18583)

The inspected RW3 captures have no wrist-angle channel and no forearm sensor.
`inspect_rw3` reports `wrist_angle_channels` and `has_digitize_points`. Their
upper-arm and hand sensor mounts are all zero, so `rw3_wrist` above cannot run
on them. `[Digitize Points]` holds, per segment, pairs of triplets: a digitized
position, then the same landmark in the sensor frame. The units are the file's.

`load_digitize_points` returns the sensor-local triplets in metres.
`anatomical_angles.rw3_wrist_landmarks.rw3_derived_wrist` places each one at
`p(t) + R(t) l` from the `UprArm` and `Hand` poses. Then it applies the frames
and YZX decomposition of this page. The result is labelled
`derived_from_digitized_landmarks`. Pronation stays
`inferred_model_dependent`: it is hand roll relative to the epicondylar line.

The file stores no landmark names. The reading used is upper arm
`ELa, ELb` and hand `WRa, WRb, MCa, MCb`, with `a` radial. This order is an
assumption from the point layout, not a recorded fact. If `a` and `b` are
swapped the angle signs and neutral change, so confirm it before interpreting
absolute values. `forearm_length_m` is not used for the angles. A large spread
within one capture shows a wrong reading or a moving sensor.

`wrist_difference_rms` gives wrapped per-channel RMS differences in radians.
To compare a matched motion, build the same two poses from the model's predicted
sensor positions and rotations (`SensorFit`) and pass them to `derived_wrist`.
The matcher does not yet use these angles as a fit target, and no held-out
accuracy is claimed. Run
`python3 -m pytest tests/unit/anatomical_angles/test_rw3_wrist_landmarks.py`.

## Decomposition and Sensitivity

For ulna frame U and bore-sighted hand H, solve the principal intrinsic
`Uᵀ H = Ry(p) Rz(f) Rx(d)` using the shared rotation converter. Following
the Wu frame axes in `wrist.py`, apply `SIDE_SIGN` to (f, d, p), then negate
the second value to make radial deviation positive. Flexion is positive.
This YZX model differs from the existing ISB ZXY readout. Twist p is
`inferred_model_dependent`. It has no acceptance gate.

Supply nonnegative limits below π/2 for neutral orientation error δ
(`neutral_rad`, arbitrary rotation axis) and projected epicondylar direction
error ε (`epicondylar_rad`, twist about Y). These are user-supplied bounds
at fixed joint centres. They exclude translation error and soft tissue motion.

The middle angle is latitude, so its half-width is δ. The first column
and second row of the relative rotation encode the two outer longitudes.
Each unit vector moves within a spherical cap of radius δ. A tangent
meridian gives the maximum longitude shift b = asin(sin δ / cos f).
The elbow twist changes only p, by at most ε. The three reported half-widths
are (δ, b, min(π, b + ε)). Use circular differences for the outer angles.
If the cap reaches a pole, b = π. Flag samples within 2° of a pole or whose
cap reaches it. At numerical lock (|cos f| ≤ 1e−7), both outer estimates
are null. Inspect `flagged_fraction` before interpreting a series.

## Reproduction and Limits

Run `python3 -m pytest tests/unit/anatomical_angles/test_rw3_wrist.py`.
The tests check mirrored signs, neutral recovery, a 400-rotation perturbation
sample across the angle wrap, missing calibration and singular frames.
Boolean coordinates and duplicate timestamps initially escaped validation.
The regression cases require rejection even under optimized Python.

For each public CMU 64 trial, use the elbow to wrist-bar midpoint line
(proximal Y). Compare projected FRM − ELB with the reduced SHO − ELB proxy
when hiding FRM. Remove the first-frame twist offset per trial and take the
signed angle about Y. Over 6,975 samples per side the pooled RMS discrepancy
is 16.09° left and 14.32° right. The test reproduces the RMS within 1e−6 rad.
This separate kinematic-model discrepancy includes marker placement and
skin motion. It provides neither anatomical ground truth nor an RW3 mount
uncertainty. The calculation performs no IK or dynamics simulation.

## Bilateral Wrist and Bushing Limits

Use `anatomical_angles.wrist_rom.evaluate_rom` on one calibrated series of
flexion, radial deviation and inferred pronation in radians, one row per frame.
For raw proximal-Y angles (p, f, d), `rw3_wrist.radial_positive_angles` maps
left to (f, d, −p) and right to (f, −d, p). Skip this conversion for
`WristSample.angles_rad`. Resolve missing or singular samples before scoring.
The raw angle conversion and trajectory audit reject masked samples before
NumPy can substitute the values stored underneath the mask. The engineering
defaults from #17982 leave the canonical solver unchanged.

| Angle (degrees)  | Hard interval | Independent penalty-free interval |
| ---------------- | ------------- | --------------------------------- |
| Flexion          | [−70, 80]     | [−55, 65]                         |
| Radial deviation | [−35, 20]     | [−28, 15]                         |
| Pronation        | [−85, 80]     | [−70, 65]                         |

For each axis, cube the positive distance outside its free interval divided
by the distance from that edge to its hard bound. For the coupled term divide
flexion and deviation by their respective hard magnitudes to obtain f and d.
A direct switch of denominator at zero caused a slope jump with 78° flexion.
Within ±1° blend the negative and positive magnitudes using the quintic
weight 10t³ − 15t⁴ + 6t⁵, where t goes linearly from 0 to 1 across this band.
The weight has zero first and second derivatives at both endpoints.

Set Q = f² + d² + 0.6fd. Add max(0, (Q − 0.8)/0.2)³ to the three axis
costs. This term has zero value, slope and curvature at activation. Require
Q ≤ 1 separately, even when every angle lies inside its hard interval.

`audit_trajectory` takes both wrists, left/right bushing deflections and
clubhead residuals on the same time grid. Compare peak Euclidean displacement
and absolute rotation in native units against 0.003 m and π/60 rad.
Report clubhead peaks in mm and degrees separately for the refit in #17983.

Run `python -m pytest tests/unit/anatomical_angles/test_wrist_rom.py`.
The synthetic 654-frame series has zero angular excess. It tests the gate
at both bushing limits and reports injected clubhead residuals. It provides
no evidence of measured wrist accuracy, subject calibration or forward dynamics.

## Sourced Limits and Passive Tissue Torque (#18297)

`anatomical_angles.wrist_passive` reuses the coupled envelope above and tags
every limit with a `SourceTag`. The axis intervals, coupling `0.6` and onset
`0.8` are the #17982 engineering defaults from panel `th_02079bb7e437`, not
measured or literature values. The matcher's `*WInput*` bounds in
`motion_matching.wrist_scapula_rom` are derived from the same table by
`wrist_rom.matcher_box_deg` (see "One Range Table" below).
`engineering_envelope().labelled_limits()` returns all fourteen limits with
that source. Every interval must straddle neutral
(`hard_low < free_low < 0 < free_high < hard_high`), matching the sign-split
magnitudes used by the torque and the coupled ellipse. Stiffness and damping
have no default (`estimation.dime_contracts`:
ROM priors do not supply an unmeasured passive stiffness law); callers pass
`PassiveWristParams` with their own `SourceTag`.

`passive_wrist_torque(angles_rad, rates_rad_s, envelope=..., params=...)`
returns the `(N, 3)` generalised passive torque (N m) MuJoCo adds to
`qfrc_passive`: `-dU/da - b*w` for `U = Σ_i (k_i gap_i / 4) u_i^4 + (k_c (1 -
Q_on) / 4) s^4`, with `u_i = max(0, |a_i| - free_i)/(hard_i - free_i)` (sign-
matched magnitudes), `gap_i = hard_i - free_i`, `s = max(0, (Q - Q_on)/(1 -
Q_on))`. Torque is `-k_i sign(a_i) u_i^3` per axis plus `-k_c s^3 dQ/da` on
flexion and deviation, with `Q` evaluated from the envelope's own `hard_deg`
and `coupling`: zero value, slope and curvature at activation, C2
across the ±1° blend, restoring and cubic beyond the bound or ellipse. `k_i`
is the torque at the hard bound and `k_c` the scale at `Q = 1`.

`classify_sensitivity(sweep, rtol=..., atol=...)` labels a result
`limit_determined` when its range across at least two variants exceeds
`atol + rtol * max|value|`, else `limit_independent`.
`audit_envelope_violations(angles_rad, envelope=...)` flags frames outside
hard axis bounds or the coupled ellipse (`Q > 1`) with exact frame indices
and excess magnitudes without clipping inputs. `sweep_envelope_limits`,
`sweep_passive_params`, and `run_sensitivity_sweep` run sweeps over sourced
limit envelopes and caller-supplied stiffness/damping parameters (no defaults
invented), returning `SensitivitySweepReport` where each `SweepResult` reports
per-variant whole-trajectory peak magnitudes (`max |τ_i|` per axis, `max ‖τ‖`
for `total_nm`) and carries its `limit_determined`/`limit_independent` verdict,
`envelope_sources`, `param_sources`, and per-variant `EnvelopeViolationReport`
flags. Verdicts are classified from per-frame torque differences across
variants (any frame exceeding `atol + rtol * max|value|`, and for `total_nm`
also any axis being `limit_determined`), so a frame where damping dominates
cannot mask changes at other frames. Run
`python3 -m pytest tests/unit/anatomical_angles/test_wrist_passive.py tests/unit/anatomical_angles/test_wrist_rom.py`.
Tests use synthetic data and caller-labelled synthetic parameters. Nothing is
wired into a solver or MJCF; a tendon-limit backstop, measured tissue
calibration and the compliant trail-hand pivot (kept only if held-out data
improves) remain outside this slice.

## One Range Table

`HARD_LIMITS_DEG` is the only numeric wrist range. The full-body model's
coordinates use other signs and another sequence, so the matcher's box is
derived. With x = `*WInputX` and y = `*WInputY` the hand turns Rx(x) Rz(y), and
on both hands the ISB wrist read-out is

- radial deviation = asin(sin x cos y)
- flexion = −atan(tan y / cos x)

Positive x is radial and positive y is extension. Deviation bounds carry over
unchanged. At 35° ulnar, 70° of y would read as 73.4° of extension, so the y
bounds are drawn in until the worst corner meets the flexion limit:
y = ±atan(tan(limit) cos 35°), rounded inward to 0.01°.

| Coordinate | Audit-Derived Bounds (degrees) | Before #18297 |
| ---------- | ------------------------------ | ------------- |
| `*WInputX` | [−35, 20]                      | [−60, 45]     |
| `*WInputY` | [−77.85, 66.04]                | [−80, 80]     |

The cost is that a straight-sided wrist stops at 66.04° of extension where the
audit allows 70°. The box cannot state the coupled ellipse: its ulnar-extended
and radial-flexed corners have Q = 1.38 and 1.13. Score every frame with
`evaluate_rom` and report what it flags.

The mapping needs the anatomical wrist zero of `zero_wrists_on_hand_anatomy`.
On the cuff zero the same driver reads up to 88° of axial turn at x = y = 0, so
the bounds do not apply there. An excess may therefore be a zero, sign or grip
error; never clip it or widen the table for it. The limits remain engineering
defaults, not a measured range. Run
`python3 -m pytest tests/unit/motion_matching/test_wrist_range_single_source_18297.py`.

## Independent Paired Landmark Check

For a single simultaneous observation call
`anatomical_angles.wrist.landmark_wrist` with world XYZ in metres, side and
a receipt identifying landmark provenance. Supply the elbow midpoint,
radial and ulnar styloids, index and little metacarpal heads, and a
separately determined model hinge. A lone wrist marker or a fitted grip
cannot supply these observations. The existing RW3 sensor pathway is unchanged.

The origin C is the styloid midpoint. Proximal Y points from C to the
elbow for the radius and from the metacarpal midpoint to C for the hand.
The transverse vector points from ulnar to radial and from little to index
respectively, reversed on the left. Normalize Y cross transverse for volar
X, then form Z as X cross Y. This assumes coincident frames at anatomical
neutral and applies no fitted offset. Use the existing Wu intrinsic ZXY
decomposition of radius transpose times hand, including its side signs.
Axial wrist rotation cannot establish forearm pronation. Common rotation
of both frames cancels.

Flag hinge distance from C above 10 mm independently of the angles.
Screen flexion and negative ulnar deviation (radial positive, radians)
against both independent #17982 bounds and the coupled ellipse from
`wrist_rom.evaluate_rom`. Its dimensionless `coupled_q` above one sets
`range_flag` even inside the axis box. For example, 60 degrees flexion
and 15 degrees radial give 1.4625. The score uses only these two angles.
The third column placeholder never supplies a pronation observation.
Undefined flexion sets the flag and leaves the score absent.
No angle is changed. These engineering targets do not establish measured
anatomy or validate a fit. The synthetic tests require neutral within
1 degree, isolated 30 degree motions with error and cross-talk below
0.5 degrees, bilateral symmetry and invariance under common forearm roll.
Run `python -m pytest tests/unit/anatomical_angles/test_landmark_wrist.py`.

## Anatomical Neutral in Swing Bundles

Express the unit wrist-to-elbow vector in the joint base and reject an
absolute projection above 1e-6 on either hinge at neutral (numerical
orthogonality check). The native Ry roll fails this test. No saved axes change.

For skinned hands, calibrate on a copy with the middle metacarpal aligned
along the forearm and thumb side toward elbow flexion, using
`zero_wrists_on_hand_anatomy` (#18437). Use the original spec and original
radians for every posed frame. Calibrating against the original zero hid a
synthetic grip offset at zero coordinates. Other supported models retain
the declared HRG-00 thumb-up reference. See the
[Wrist and Forearm Frame Map](wrist_frame_map.md) for the chain.
The humerus-to-forearm ISB ZXY first and third angles give elbow flexion
and pronation. Radius-to-hand ZXY gives flexion then ulnar deviation.
Left-side second and third signs reverse. These estimates are inferred
and depend on the grip. They do not qualify observed bone motion,
grip closure or forward dynamics.

Reproduce the bilateral compiled-model and seated-hand checks with
`python -m pytest tests/unit/motion_matching/test_wrist_frame_audit_18293.py tests/unit/motion_matching/test_hand_anatomy_zero_18390.py`.
