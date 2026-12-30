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
The synthetic 654-frame series has zero angular excess. The archived
`driver_bushing_series_full_window.npz` fails at 26.75 mm and 37.16°.
Only its bushing channels enter the regression. It cannot verify wrist
angles or clubhead accuracy. No forward rollout or subject calibration
is implied by these checks.
