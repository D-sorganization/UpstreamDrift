# Pelvis and Chest Motion

Use `compute_center_kinematics` from `src.shared.python.biomechanics` to
measure synchronized pelvis and upper torso centers. Supply positions in
metres in the same world frame. Each array has one XYZ row per sample.
Choose the zero-based address frame from the recording.

```python
from src.shared.python.biomechanics import CenterFrame, compute_center_kinematics

motion = compute_center_kinematics(
    pelvis_m=[[0, 0, 1], [0.05, 0.02, 0.98]],
    chest_m=[[-0.04, 0, 1.5], [0.08, 0, 1.51]],
    frame=CenterFrame(
        target=[1, 0, 0], toward_ball=[0, 1, 0], up=[0, 0, 1], confirmed=True,
    ),
    unit="cm",
)
ground_segments = motion.project("ground")
```

At the second sample the pelvis moved 5 cm toward the target, 2 cm toward
the ball and 2 cm down. The chest started 4 cm behind the pelvis and
finished 3 cm ahead. The final sway gap is +3 cm and its change is +7 cm.

## Frame and Signs

The caller confirms the physical directions using the capture calibration.
The rows of A are the target, ball and up unit vectors, in that order.
Every entry of A Aᵀ must agree with the identity within 1e-8 absolute error.
After that check, normalize each row to remove length roundoff without
changing its direction. A scale error of 4e-9 in the up vector otherwise
left ground projections up to 1.24e-8 m off the plane in the test fixture.
A mirror stance can reverse the ball direction while leaving up unchanged.
Deriving up by a cross product in that case would reverse the sign of lift.

For center p and address index a, compute A (p(t) − p(a)) in float64.
The components give sway toward the target, thrust toward the ball and lift
upward. Sway gap is the target component of chest minus pelvis at the same
instant. Gap delta is chest sway minus pelvis sway. Divide lengths by 1,
0.01 or 0.0254 for metres, centimetres or inches (`m`, `cm`, `in`).

## Geometry and Limits

Each plane has a point q and unit normal n. The ground passes through
`ground_point_m` (default world origin) with normal up. Each center has
three planes through its own address position, normal to the corresponding
axis. Combine `pelvis` or `chest` with `_sway`, `_thrust` or `_lift`.

`motion.project(name)` returns both endpoints projected onto the same
plane using p − ((p − q) · n) n. Index by frame, endpoint (pelvis first)
and XYZ. All coordinates use the selected output unit. A tilted lab frame
therefore needs no special ground-height adjustment.

Unconfirmed axes, missing samples, invalid shapes and nonfinite values
raise `ValueError`. Establish center definitions, synchronization and frame
provenance upstream. The calculation performs no smoothing, pose estimation
or dynamics. The signs follow the convention specified in #17940. Validation
uses synthetic geometry, without a comparison against a vendor recording.

Run `python3 -m pytest tests/unit/biomechanics/test_center_kinematics.py`
to check both stances, address offsets, units and every plane after a rigid
world transformation. Projected endpoints must lie on their planes within
1e-14 m for the rotated test fixture.
