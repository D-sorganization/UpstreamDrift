# Forward Match Scorecard and Skinned Comparison

Use `flex_scorecard.score_match` on two synchronized `Track` records. Supply
finite floating-point samples on the same strictly increasing time grid,
with matching world axes and point and joint order. For N samples, supply
N × 3 clubhead positions and velocities, N × M × 3 body marker positions
and N × J unwrapped angular positions. Use metres, seconds and radians.
Pass the impact sample index and the N distances between grip anchors.

## Acceptance

All limits are inclusive. The head metric is the square root of mean
squared Euclidean displacement (10 mm). At impact divide absolute speed
error by target speed (2%). Compare velocity directions with atan2 of
cross norm and dot product at every target speed above 5 m/s (3° maximum).
A stopped rollout at those samples scores 180°. No fast observations or
zero target impact speed makes the evidence invalid.

Use maxima for marker distance (15 mm), absolute angular difference (5°)
and grip separation (3 mm). Count each angle outside its J × 2 bounds
and each applied torque outside its symmetric actuator cap. Both counts
must be zero. Pass `Efforts` with N × A applied and feedback arrays and A
positive caps. Include every controlled axis in cap order. Use applied
feedback after saturation. Feedforward equals effort minus feedback. Report both RMS values across
samples and actuators in N·m. Feedback share is its RMS divided by the
sum of both RMS values, or zero when both vanish. Provide measured
(wall, CPU) seconds for each stage. A PASS depends on the supplied traces.
The caller must separately verify solver provenance and absence of root assist.

## Visual Check

`render_comparison(spec, target_q, rollout_q, frames)` returns an RGB array.
Supply all coordinates in specification order, including passive bends.
The legacy driver lacks the head and shoulder layout needed by the skin.
For this rig only, map all 49 coordinates by name onto the current driver
with its three neck angles at rest. Use this view for qualitative comparison.
Score the original physical samples, never the display rig.
Select five increasing indices on the common grid. Both views use the
initial target centre throughout. On the light field, cyan shows the
target and red the rollout. Overlap is neutral. The top row is face-on
and the lower row looks down the line.

Run from the repository root with MuJoCo and offscreen GL available.

```sh
MUJOCO_GL=egl python3 -m pytest -m unit tests/unit/engines/mujoco/test_flex_scorecard.py
```

The driver fixture uses the target and recorded MuJoCo trajectory in
`evidence/trunk_visuals/driver_v2_bundle.npz` at address, top, halfway
from top to impact, impact and finish. The downswing and finish show
visible separation. The 41-coordinate fixture with eight passive bends
uses a synthetic trunk rotation to test registration. Neither check
qualifies a new flexible-shaft capture.
