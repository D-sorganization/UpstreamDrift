# M1 Prescribed Planar Hub Dynamics

**Inertia unqualified.** This teaching model uses synthetic inputs and the
existing two rigid links in `DoublePendulumDynamics` (#18196, WP1). The
shared simulator's two-link kinematics fix the hub at the origin. Its golfer
model has additional dynamic joints. The engine extended here already
provides the composite club, relative wrist coordinate and RK4 step.

## Coordinates and Parameters

Use inertial plane axes x right and y up. Angles increase counterclockwise
from down. Supply a `PlanarHub` at each time in seconds with consistent
position, velocity and acceleration pairs (m, m/s, m/s²) and angle β,
rate and acceleration (rad, rad/s, rad/s²). Shoulder q₁ is relative to the
hub and wrist q₂ relative to the arm. Both out-of-plane fields must vanish.
Joint torques (N m) and viscous damping act on relative coordinates.

The existing default arm has mass 7.5 kg, length 0.75 m, COM at 45% and
central inertia mL²/12. The 1 m shaft has mass 0.15 kg, COM at 43% and
central inertia mL²/12, plus a 0.20 kg distal point. Combine these by the
parallel-axis theorem. The default plane tilts 35° from vertical, with
projected gravity g cos(35°) and damping (0.4, 0.25) N m s/rad. These
illustrative parameters have no subject calibration.

## Equations and Integration

Let A = β + q₁, B = A + q₂ and e(a) = (sin a, −cos a). For hub origin p,
arm length L and COM distances c₁ and c₂, the centres are p + c₁ e(A)
and p + L e(A) + c₂ e(B). Differentiating twice adds the same p″ to both.
Projecting onto the joint tangents gives the translation load, with
u(a) = p″ · (cos a, sin a) and k = m₂ c₂ u(B).

    H = ((m₁ c₁ + m₂ L) u(A) + k, k) + M(q₂) (β″, 0)
    M(q₂) q″ = τ − C(q₂, A′, q₂′) − G(A, q₂) − D q′ − H

The angular acceleration term follows from A″ = q₁″ + β″. The existing
Coriolis vector uses absolute arm speed. Uniform translation cancels.
The solve requires positive component masses, a positive-definite matrix
and determinant above the engine's existing 1e-12 singularity threshold.
Use `derivatives(t, state, hub=sample)` for one evaluation or pass
`hub_motion` to `step` for samples at t, t+h/2 twice and t+h, with h > 0.

## Evidence and Limits

Run `python3 -m pytest tests/engines/pendulum_models/python/double_pendulum_model`.
The SymPy test independently differentiates Cartesian kinetic and potential
energies and checks both torque balances at 1e-11 relative and 1e-11 N m
absolute tolerance for translation, rotation and combined motion. An initial
regrouping changed wrist torque by 1.1e-16 N m. Restoring the original
addition order recovered exact agreement for the stationary case.

This checks algebra only. Inverse dynamics is a consistency check. The
prescribed hub cannot react to changed torque or club properties. Two-hand
internal loads, ground reactions, shaft flex, out-of-plane motion and
proximal feedback are absent. No fit, tracking, trajectory replay,
full-body reduction, performance or real-time claim follows.
