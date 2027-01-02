# Canonical SwingLab Driver Fit

The offline fit is bounded inverse kinematics in metres and radians. It uses the
v2 driver exported by the canonical builder. It does not estimate forces, prove
skin contact or identify an individual golfer's anatomy.

## Frames and Calibration

The ankle midpoint sets the horizontal origin at the existing 85 mm ankle datum.
The dominant signed head or pelvis direction defines up. The stance line crossed
with up defines forward. For each available leg and frame, divide the reference
hip-midpoint to knee to ankle polyline length by the observed length. Use the
median ratio once for the recording, or unity without a complete leg.
Remove the waist marker centroid offset in the stance basis for that estimate.
The assumption of an upright pelvis there is approximate.

Use digitized joints or paired styloids before single dorsal proxies.
For named surface clusters, average the observed subset and predict the matching
centroid as t + R mean(offset) from the driver's marker attachments. For an
unidentified head sensor, estimate its offset once from the stance shoulder
midpoint plus the reference hub-to-neck displacement. A moving sensor or an
unrepresentative first stance invalidates that assumption. Knees, ankles and
toes remain proxies. Missing data does not contribute a zero error.

## Wrist and Club Constraints

Compute wrist zero with the shared skinned-hand cuff alignment. For old and
aligned child-to-follower rotations A and B, postmultiply each wrist after both
joint rotations by B transpose times A. This keeps the original local skin
bindings and carries the shaft with the hand. Ordinary manifest replay retains
the original axes. Both wrist channels per hand are prior-dominated. Penalize
departure from neutral in radians times the reference wrist-to-grip lever in
metres, retaining native bounds. The initial trail deviation follows the
address prior in motion matching.

Multiply the X residual by 1 + (X / 0.16 rad)^4 to discourage stop
saturation smoothly. Keep X fixed in weld-only corrections. If X reaches a stop, repeat the solve once from that pose and retain the
retry only within the existing weld limit. No range changes.
The viewer removes each hand cap and bridges its perimeter to the forearm
boundary by minimum squared distance over winding and cyclic offset. Sixteen
neighbor averaging passes blend one forearm ring and five hand rings into
the seam. This visual approximation can narrow or fold under sharp flexion.

Fit the original distal cluster directly. A shaft cluster alone cannot locate
a head. Infer effective implement reach L from the median scaled lead wrist
to tip distance, falling back to the welded trail wrist if needed. With d
from wrist to flexible shaft root and u from root to tip in the reference,
solve ||d + q u|| = L for the larger positive root. Scale all link translations
relative to that root by q and render each link along local Y at the same
scale. Preserve the grip and head shape. Without usable calibration retain
native geometry. This estimates marker reach, not manufactured club length
or equipment identity. The driver head mesh is illustrative. Marker offsets
and wrist motion bias the estimate. No floor projection or tip adjustment.
Face plane orientation is adjusted when three noncollinear points exist, with
normal sign unresolved. Otherwise face orientation is inferred.

## Residuals and Reproduction

Target RMS is the square root of mean squared 3D landmark distance after
stance normalization. Per-segment distances and hand-site separation are in model metres,
weld angle in radians. Residual multipliers are 8 for tip and head, 7 for lead elbow,
4 for hips and shoulders, 3 for trail elbow and wrists and unity elsewhere.
These empirical IK priorities trade wrist position for elbow and tip accuracy.
A single warm start can lock onto a poor arm branch. At initialization and
every tenth sample with score at least 0.25, try three additional 40-step
starts with alternate shoulder, forearm and wrist rotations. Minimize the
norm of segment distances augmented by three times lead elbow and tip errors,
40 times weld distance and four times weld angle. Switching can cause jumps. After the normal fit, increase the translation and rotation-matrix
residual multipliers from 8 and 0.35 to 40 and 4 for two steps. Starting stiff
can trap the arms in the wrong branch. If separation still exceeds the 2 mm
refit gate, allow six more steps then four weld-only corrections. Report any
remaining excess. These are numerical penalty weights and iteration caps.
Translation alone cannot certify rotational closure.

Run the synthetic and native checks below. Require agreement with aligned native
sites, known scale recovery, wrist bounds, gap holding and synthetic address
closure below 2 mm and one degree. Inspect real data locally for elbow, cuff and
club errors before accepting a fit.

```sh
node --test tests/unit/motion_capture/swinglab_canonical.test.mjs tests/unit/motion_capture/swinglab_fit.test.mjs
python -m pytest tests/unit/motion_capture/test_swinglab_kinematics.py
```
