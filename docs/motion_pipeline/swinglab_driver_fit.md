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

Use the distal cluster directly. A shaft cluster alone cannot locate a head.
Retarget the observed wrist-to-tip direction to the canonical straight driver
reach, using the trail wrist transferred through the weld when the lead is
missing. For a downward ray reaching below z = 0, preserve azimuth and reach
on that plane when defined. This is an adjusted driver target. The displayed
tip discrepancy compares the original observation and fitted head in capture
metres. Different club lengths and sensor origins can cause large discrepancies.
Face plane orientation is adjusted when three noncollinear points exist, with
normal sign unresolved. Otherwise face orientation is inferred.

## Residuals and Reproduction

Target RMS is the square root of mean squared 3D landmark distance after
retargeting. Per-segment distances and hand-site separation are in model metres,
weld angle in radians. The existing damped solve weights the head of the club
twice. After the normal fit, increase the translation and rotation-matrix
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
