# Bilateral RW3 Wrist Refinement

Use the rolled anthropometric v2 driver and [paired static calibration](rw3_ik.md).
Explicitly supply the proximal pose and independent club pose for each frame.
Use measured grip stations and an independently estimated positive slip scale.

```python
from src.engines.physics_engines.mujoco.python.rw3_grip import (
    RW3GripIK, grip_model, grip_slip, wrist_audit,
)

model = grip_model(driver_v2, anchors_m)
ik = RW3GripIK(model, bindings, q_static, static_stream, static_index)
q = ik.fit_wrists(seed, swing, i, covariance, slip_sigma_m=sigma)
gap_m, jac = grip_slip(model, q)
ranges = wrist_audit(model, q[None])
```

## Frames and Mechanics

For a static world point p and compiled body frame (R,t), supply Rᵀ(p−t) in metres.
Use LMCa/LMCb on LHandBody and RMCa/RMCb on RHandStandoff, with grip1 (left)
and grip2 (right) on the club. Verify station order against the subject's grip.
The zero configuration has separated hands. Pair a real address before fitting.

The v2 hand separation frees the club. Replace the remaining weld with two
MuJoCo site connects. Each gap is the world hand midpoint minus its club station.
No orientation is locked. MuJoCo 3.8 positive solref uses a 20 ms time constant
(10 default steps) and damping ratio 1. The solimp curve rises from 0.8 to 0.95
over 10 mm with midpoint 0.5 and power 2. These are illustrative solver settings.

The bounded trust-region fit appends gap/σ and its native constraint Jacobian
divided by σ to the twelve-sensor residual and derivative. This mechanical prior
is separate from the solver settings. Digitizations add no sensor observations.
Only FInput (axial), WInputX (deviation) and WInputY (flexion) vary per side.
Use radians internally. For reporting, [decompose](rw3_wrist.md) calibrated
rotations with flexion and radial positive. The raw hinge signs differ.

## Checks and Limitations

Use the driver axial range (±90°) and wrist_scapula_rom ranges from #18297
(−35° to 20° X, −77.85° to 66.04° Y). Signed margin is min(q−lower, upper−q) in degrees.
Flag margins ≤2°. Count |q| above 20° and 30° for telemetry only.

Run `python3 -m pytest tests/unit/engines/mujoco/test_rw3_grip.py`.
Two synthetic trials hold the club fixed and start from locked address transforms.
Require wrist errors below 5° from initial errors above 10°, lower total sensor
residual, unchanged clubface and a central-difference check at 1e−6 m or rad.
With 2 mm / 0.01 rad synthetic sensor uncertainty, the smaller-slip trial at
σ = 5 mm recovered both axes within 0.08°. Tightening to 1 mm reduced slip
but missed right flexion by 8.15°. The 20 mm stress case allows large gaps.
No scale here is a population estimate. This is inverse kinematics only.
It establishes neither anatomical accuracy nor force, tracking or replay fidelity.
