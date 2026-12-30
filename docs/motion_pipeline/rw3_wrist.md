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
