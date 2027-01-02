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
the original axes. Wrist angles carry no penalty inside the native range
except within 2 degrees of a stop, where the residual is the angle's excess
past that margin in radians times the reference wrist-to-grip lever in metres.
A wider prior returned about -10 degrees for a true lead wrist X of -25 degrees
with marker errors near 1 mm, so it hid frame, sign and grip errors. Native
bounds are unchanged. Every solve still has the weak damping toward the seed
pose, which holds wrist channels that the markers cannot observe. The label
reports `Wrist at joint limit` when a fitted wrist lies inside a stop margin.
If wrist X reaches a stop, the solve repeats once from that pose with the same
objective and the retry is kept only within the existing weld limit.
The viewer removes each hand cap and bridges its perimeter to the forearm
boundary by minimum squared distance over winding and cyclic offset. Sixteen
neighbor averaging passes blend two forearm rings and five hand rings.
During the first thirteen passes, rescale both boundary loops about their
current centroids to preserve each original RMS radius. Restoring radius
only at the end produced a raised ridge. The final three passes smooth
the transition. Narrowing and folding can persist at large flexion.

Both hand meshes share the club body. Transform each bind vertex into the
grip mesh frame and project interior vertices radially to the linear taper
between its two Z rims. Leave axial overhangs alone. This assumes a circular
handle and resolves vertex penetration only. It cannot articulate fingers
or certify triangle contact. The floor uses stance Z zero. Restrict the
directional shadow depth interval to 1–14 m around the model to avoid
large depth bias. Neither the soles nor the head are constrained to this
plane. Shoes can penetrate it and observed distal markers can sit above it.
Do not infer impact from a shadow.

Fit the original distal cluster directly. A shaft cluster alone cannot locate
a head. Infer effective implement reach L from the median scaled lead wrist
to tip distance, falling back to the welded trail wrist if the lead data are
missing. L must lie from 0.60 to 1.30 model metres. The upper value clears the
1.219 m (48 inch) maximum club length and the lower one the shortest putters.
Outside that range, as with a millimetre file read as metres or a mislabelled
marker, keep native geometry, do not try the other wrist, and label the frame
`Club native (inferred reach ... outside 0.60-1.30 m, ...)`. With d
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
weld angle in radians. Residual multipliers are 20 for the tip, 10 and 7 for lead and trail
elbows, 9 for head, 5 for hip and grip, 8 and 7 for lead and trail wrists,
4 for shoulders and unity elsewhere. With neither shoulder nor grip target,
use 4 for the head, 16 for the trail elbow and 6 for both wrists. This
reduces dependence on a head proxy when upper-body observations are sparse.
These empirical choices can trade grip and tip accuracy for elbow tracking.
The unweighted comparison still uses the original observations.
A single warm start can lock onto a poor arm branch. At initialization and
every tenth sample with score at least 0.25, try three additional 40-step
starts with alternate shoulder, forearm and wrist rotations. Minimize the
norm of segment distances augmented by twice both elbow and grip errors, three times tip error,
40 times weld distance and four times weld angle. Switching can cause jumps. After the normal fit, increase the translation and rotation-matrix
residual multipliers from 16 and 0.7 to 80 and 8 for two steps. Starting stiff
can trap the arms in the wrong branch. If separation still exceeds the 2 mm
refit gate, allow six more steps then four weld-only corrections. Report any
remaining excess. These are numerical penalty weights and iteration caps.
Translation alone cannot certify rotational closure.

Run the synthetic and native checks below. Require agreement with aligned native
sites, known scale recovery, wrist angle recovery, reach fallback, wrist bounds, gap holding and synthetic address
closure below 2 mm and one degree. Inspect real data locally for elbow, cuff and
club errors before accepting a fit.

```sh
node --test tests/unit/motion_capture/swinglab_canonical.test.mjs tests/unit/motion_capture/swinglab_fit.test.mjs
python -m pytest tests/unit/motion_capture/test_swinglab_kinematics.py
```
