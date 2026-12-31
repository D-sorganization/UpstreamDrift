# Constrained Forward Torque Retuning

Use a fresh simulator and a lazy QPStep iterator. At each measured state,
linearize the next hinge angles (rad) as d + B u for signed active joint
moments u (N m). Include passive, external and grip loads in d. Supply
current calibrated strength bounds and model-space ROM in joint order.
The task matrix A projects angles onto tracking coordinates with target y.

Minimize the squared tracking residual A(d + B u) − y plus a positive
weight times the squared torque rate (u − previous)/dt, with dt in seconds.
Only the tracking residual is free. The shared Clarabel solver (loop-nullspace
extra) receives the quadratic objective, linear ROM constraints and hard
actuator bounds. Solver failure triggers a
linear feasibility check by joint prefix. The reported joint completes
the first inconsistent prefix in input order and need not be the sole cause.
Numerical failure without proof of infeasibility is a solver error.

Advance the forward simulator with the selected effort. Check predicted
and measured states separately without clipping or relaxing limits.
Discard failed trials. This local controller alone cannot certify coupled
anatomy, subject calibration, task tolerances or a globally optimal swing.

Run `python -m pytest tests/unit/motion_matching/test_forward_qp.py`.
The isolated semi-implicit Euler check uses a 1 kg solid sphere of radius
0.1 m (inertia 0.004 kg m²), gravity off, dt 0.01 s and 0.1 N m effort.
The first displacement from rest is 0.0025 rad. The two-joint test uses
synthetic sensitivities to isolate redistribution and tracking slack.

Match B to the simulator. For a constant torque on inertia I, semi-implicit
Euler gives dt²/I and exact integration gives dt²/(2I). With B proportional
to dt², scale the rate weight by (new dt / old dt)⁶ to preserve the relative
tracking cost. Soft tracking does not enforce wrench conservation.
Reject condition numbers above 10¹² or a scaled penalty below float64 epsilon.
Clarabel needs no user-supplied starting point. HiGHS dual simplex diagnoses
failed solves. The post-check allows a 10⁻⁸ relative residual for roundoff,
scaled per joint by the largest absolute limit (rad or N m), including
measured states. The optimizer bounds are unchanged. A joint with equal torque
bounds receives exactly that effort, including zero. A solver result with a
missing, extra or nonfinite entry is rejected before that substitution.

A ROM of exactly [0, 0] is unsupported. Its relative tolerance is zero, so
roundoff in a computed or simulated angle would reject feasible steps.
`QPStep.validate` rejects it, naming the joint and phase, before the simulator
advances. Torque locks at zero and nonzero ROM locks remain supported.
