# Active Joint Torque Envelopes

Supply a source identifier and subject dynamometer measurements in each
model hinge's signed angle (rad) and angular velocity (rad/s) coordinates.
Rows increase in posture, columns in speed, including zero. Each cell gives
nonnegative magnitudes in N m for negative and positive effort separately.
For positive effort, positive speed is concentric. For negative effort it is
eccentric. Calibrate after separating gravity, passive and external moments.

StrengthSurface interpolates each magnitude bilinearly within a cell.
The active generalized torque must lie in the closed interval from minus
the negative capacity to the positive capacity. No extrapolation is allowed.
Passive stiffness/damping and grip contact are separate synchronized channels.
The verifier expects actuator moments directly and cannot recover them from
net moments. Bounds reflect supplied measurements, without fatigue, cross-axis
coupling or a population fallback.

Run `python -m pytest tests/unit/motion_matching/test_strength_surface.py`.
The synthetic fixture checks signs, interpolation and rejection, and is
unsuitable as physiological calibration for a real swing.
