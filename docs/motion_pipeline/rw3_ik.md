# Twelve-Sensor RW3 Inverse Kinematics

Use original `RW3Adapter.load` trajectories in one registered world frame. Bind the twelve
sensors of the public RW3 viewer fixture to verified model bodies. The native driver test
uses `separate_v2_hands` to let both hands and the club move independently.

```python
from src.engines.physics_engines.mujoco.python.rw3_sensor_ik import RW3SensorIK

ik = RW3SensorIK(model, body_by_sensor, q_static, static_stream, static_index)
fit = ik.linearize(q, swing_stream, sample_index, covariance_by_sensor)
```

## Calibration and Error

Pair the static poses independently. Never substitute the first swing sample or an identity mount.
With axes as columns set `T_BS = inverse(T_WB_static) T_WS_static` and predict `T_m = T_WB(q) T_BS`.
Use landmarks only for calibration or diagnostics. For a world digitization x in metres, compare
`fit.reproject(name, R_staticᵀ (x − p_static))` with the observed point. It adds no IK rows.
For observation o, form `e = [R_oᵀ(p_m − p_o), Log(R_oᵀ R_m)]` in metres and radians.
Estimate independent SPD 6×6 observed-frame covariances C (m², m·rad, rad²) on separate trials.
Reject cond₂(C) above 1e12 to limit the whitening condition number to 1e6.

## Derivative and Verification

Stack `R_oᵀ Jp` and `Jᵣ⁻¹(phi) R_mᵀ Jω` using MuJoCo world Jacobians and principal log phi.
A quaternion log prevents the previous negative-axis flip near π. The inverse right Jacobian
uses a series near zero and a half-angle formula elsewhere. At π only a branch derivative exists.
Whiten e and its derivative with the same Cholesky factor. For whitened norm d use Huber
weight `w = min(1, δ/d)` (one at zero, default δ = 1). Scale by `a = √(2−w) √δ / √max(d,δ)`.
The radial derivative scales by a/(2−w), the transverse by a. This avoids 0/0 for underflowed w.
Use `fit.residual` and `fit.jacobian` without further robust loss. Update q via `mj_integratePos`.

Run `python3 -m pytest tests/unit/engines/mujoco/test_rw3_sensor_ik.py tests/unit/motion_matching/club_only/test_club_frame_residual_15787.py`.
Central differences scale tolerance by column norm and √cond(C). Eight unbounded Gauss–Newton
steps missed the synthetic pose target. Limiting steps to 0.1 m or rad per coordinate recovered
it within 1e−10. These IK tests establish numerical consistency only. Anatomy remains unverified.
