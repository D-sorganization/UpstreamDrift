# Guarded Wrist Replay

Call `wrist_replay.replay_wrist_limits` only after the full
[grip refit](grip_refit.md) passes. Use self-contained radian MJCF with
one named direct unit motor per driven hinge, no existing drive clamps,
Euler integration and the same native coordinate order and sample period
as the refit. Supply a calibrated lower and upper angle in radians per
drive, a positive end stiffness (N m/rad) and the indices of address,
takeaway, lead-arm parallel, top and impact. Include camera `qc` and a
collocated force and torque sensor pair on each respective bushing site
(`left_force`, `left_moment`, `right_force`, `right_moment`).

Estimate velocities and accelerations with consecutive second-order
differences, using one-sided derivatives at the endpoints. Apply MuJoCo
inverse dynamics at every sample in the original model. Set symmetric motor
force limits to 1.05 times each peak absolute required torque in N m.
Only the guarded copy gets joint ranges and fixed-tendon springs. Springs
exert zero torque in the middle 80% of each range and restore linearly to
the nearest edge of that region outside it. The reserve and spring onset
are study parameters. Calibrate anatomy and strength separately.

Both open-loop runs start at the same pose and velocity. Feed identical
actuator-order torques, defaulting to the inverse solution for each interval.
Reject any active joint limit or measured excursion, including the terminal
state. Count a step once if any actuator reaches either cap. Require strictly
less than 2% saturated steps. Compare peak vector norms (N and N m) in the
inclusive impact window independently per hand and channel. No peak may
increase. Inspect all five paired camera views for pose and contact errors.
The automated image checks catch blank or frozen frames only.

Run `MUJOCO_GL=egl python3 -m pytest tests/unit/engines/mujoco/test_wrist_replay.py`.
The synthetic two-hinge fixture checks caps against inertia, damping and
spring torque at 5 ms. Driving both hinges with 1,000 N m saturated all 100
steps and activated limits. The nominal run stayed inside the passive
deadband. This bench validates the measurement procedure. A full swing
requires instrumented bushings, calibrated hinge ranges, a flexible shaft,
verified event indices and a separate visual assessment.
