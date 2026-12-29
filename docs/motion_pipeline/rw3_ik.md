# Twelve-Sensor RW3 Inverse Kinematics

Use the original `RW3Adapter.load` trajectories in one registered world frame.
The profile follows the synthetic fixture in `src/motion_capture/rw3_viewer/core.mjs`.
Supply one verified model body name per sensor and an independently paired
static sample and configuration. Never infer this pairing from the first swing
sample or treat a missing file mount as identity. The native driver example in
the tests uses `separate_v2_hands` so both hands and the club can move separately.

```python
from src.engines.physics_engines.mujoco.python.rw3_sensor_ik import RW3SensorIK

ik = RW3SensorIK(model, body_by_sensor, q_static, static_stream, static_index)
fit = ik.linearize(q, swing_stream, sample_index, covariance_by_sensor)
```

## Calibration and Error

With local axes as columns, set each virtual site transform to
`T_BS = inverse(T_WB_static) T_WS_static`. Predict `T_m = T_WB(q) T_BS`.
Use named landmarks only to establish calibration or check reprojection.
For a digitization x in world metres, store `u = R_staticᵀ (x − p_static)`
in its sensor frame and compare `fit.reproject(name, u)` with the observed
point. A derived wrist or knuckle contributes no extra independent measurement.

For observation o, form `e = [R_oᵀ(p_m − p_o), Log(R_oᵀ R_m)]` in metres
and radians. Each observed-frame covariance C is a symmetric positive
definite 6×6 block with m², m·rad and rad² entries. Estimate these blocks
from separate calibration trials. Cross-sensor correlations are omitted.

## Derivative and Verification

MuJoCo gives world point and angular Jacobians Jp and Jω. The error derivative
is `[R_oᵀ Jp, Jᵣ⁻¹(phi) R_mᵀ Jω]` stacked vertically. The principal rotation
vector phi uses a quaternion log. The inverse right Jacobian uses a series
near zero and a half-angle formula elsewhere. At π it is finite on the chosen
branch. There is no two-sided derivative across that cut.

For `C = L Lᵀ`, whiten both e and its derivative by solving against L.
Let z be the whitened error, d its norm, and w the Huber weight
`min(1, delta/d)` with w = 1 at zero. Default delta is one whitened unit.
Scale z by `a = sqrt(w(2 − w))` so half the squared norm equals Huber cost.
The derivative scales radial changes by w/a and transverse changes by a.
Use `fit.residual` and `fit.jacobian` directly without another robust loss.
Update q via `mj_integratePos`. This objective evaluates IK only.

Run `python3 -m pytest tests/unit/engines/mujoco/test_rw3_sensor_ik.py tests/unit/motion_matching/club_only/test_club_frame_residual_15787.py`.
Central differences scale tolerance by column norm and √cond(C). The prior
log flipped a negative near-π axis and pooled symmetry checks hid asymmetric
blocks. Unbounded Gauss–Newton steps missed the synthetic recovery target
after eight iterations. Limiting each step to 0.1 m or rad per coordinate
recovered the known pose within 1e−10. These tests establish numerical
consistency only. Anatomical accuracy requires independent calibrated data.
