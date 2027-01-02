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

Multiply each wrist residual by 1 + (angle / scale)^4. The empirical
scales are 0.16 rad for X and π/4.4 rad for Y. They discourage stop
saturation and sharp folds without excluding any legal angle. Keep X fixed in weld-only corrections. If X reaches a stop, repeat the solve once from that pose with twice the X penalty and retain the
retry only within the existing weld limit. No range changes.
The viewer removes each hand cap and bridges its perimeter to the forearm
boundary by minimum squared distance over winding and cyclic offset. Sixteen
neighbor averaging passes blend four forearm rings and five hand rings.
Blend the neighbor mean toward the original vertex by the fourth power of
normalized graph distance from the seam. Keep the outer ring fixed and
restore the RMS radius of intermediate forearm rings on every pass.
Stronger quadratic anchoring left a visible ledge.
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
large depth bias. For each foot below zero, use the lowest rigid sole
vertex and finite differences of its height h in metres with respect to leg
angles. Step along the feasible gradient by (0.0001 − h) / gradient norm,
capped at 0.2 rad with native bounds. Reselect the vertex up to 24 times.
The small positive margin guards against roundoff. This can change the warm
start and worsen posture. It cannot establish weight bearing or prevent
all penetration. If the observed tip is within half the maximum head
vertex radius of the floor, add the lowest scaled head vertex height
to the objective with multiplier 40, rising to 400 in closure. Freeze the
active vertex for each Jacobian. This empirical proximity prior can bias
low flights and does not imply measured ground contact.
Do not infer impact from a shadow.

Fit the original distal cluster directly. A shaft cluster alone cannot locate
a head. Infer effective implement reach L from the median scaled lead wrist
to tip distance, falling back to the welded trail wrist if needed. With d
from wrist to flexible shaft root and u from root to tip in the reference,
solve ||d + q u|| = L for the larger positive root. Scale all link translations
relative to that root by q and render each link along local Y at the same
scale. Preserve the grip and head shape. Repeat the reach calculation from
the measured grip when available and average the two positive shaft ratios
with equal weight, using either alone if necessary. This reconciles two
different estimates without moving the original grip comparison point. Without usable calibration retain
native geometry. This estimates marker reach, not manufactured club length
or equipment identity. The driver head mesh is illustrative. Marker offsets
and wrist motion bias the estimate. The observed tip stays unchanged.
Face plane orientation is adjusted when three noncollinear points exist, with
normal sign unresolved. Otherwise face orientation is inferred.

## Residuals and Reproduction

Target RMS is the square root of mean squared 3D landmark distance after
stance normalization. Per-segment distances and hand-site separation are in model metres,
weld angle in radians. Residual multipliers are 20 for the tip, 10 and 7 for lead and trail
elbows, 9 for head, 5 for hip and 8 for grip, 8 and 7 for lead and trail wrists,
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
sites, known scale recovery, wrist bounds, gap holding and synthetic address
closure below 2 mm and one degree. Inspect real data locally for elbow, cuff and
club errors before accepting a fit.

```sh
node --test tests/unit/motion_capture/swinglab_canonical.test.mjs tests/unit/motion_capture/swinglab_fit.test.mjs
python -m pytest tests/unit/motion_capture/test_swinglab_kinematics.py
```
