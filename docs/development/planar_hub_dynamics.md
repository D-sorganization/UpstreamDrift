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

## Reduction From a Full-Body Trajectory

**Inertia unqualified.** WP2 of #18196 consumes a same-input bundle with
world +z up, a welded club and at least three uniformly timed reference
poses. Run from the repository root.

```sh
python3 -m src.engines.pendulum_models.python.double_pendulum_model.reduction source.npz m1.json
python3 -m pytest -m unit tests/engines/pendulum_models/python/double_pendulum_model/test_reduction.py
```

`reduce_bundle` supplies parameters for `DoublePendulumDynamics` and one
`PlanarHub` per sample at t = i Δt. Only the reference poses and clock drive
the extraction. The export identifies the exact source spec bytes and the
time and coordinate columns in spec order by SHA-256. It records the schema,
extractor revision, retained bodies, units, first pose and plane axes.

### Plane and Hub

Use the least-squares plane of clubhead positions. Its origin is their
mean. Choose the sign of the unit normal n so its largest absolute component
is positive. The plane axes are x = unit(z × n), y = n × x. Gravity in the
plane is −g cos(asin(|n · z|)) along y. Reject collinear motion and horizontal
planes. The hub follows the projected lead shoulder. Its angle tracks the
projected negative local z axis of the shoulder parent, counterclockwise
from down. Unwrap before differentiating. A cubic spline with SciPy's
not-a-knot endpoints supplies velocities and accelerations at the knots.
Noise and rotations exceeding half a turn per sample can corrupt derivatives.

### Locked Moments

Lock the lead arm and the club at the first pose. The wrist is the only hinge
between them. Exclude the trail arm except for the hand welded to the club.
Include every shaft link and both welded hands once. At each hinge, sum
mass m, world COM and central inertia I using `spec_mass_properties`.
Let r be the in-plane offset from hinge to COM, e the unit direction to the
next projected endpoint and c = r · e. Use the projected link length and

    Ieffective = nᵀ I n + m ‖r − c e‖²
    Ihinge = Ieffective + m c²

This retains the axial first moment and normal hinge inertia while dropping
the transverse first moment. The lower segment's shaft fields represent
all distributed mass including the hands. With head mass h at length L,
the effective shaft COM fraction is (mc/L − h)/(m − h). Supply the locked
inertia directly since the default uniform rod would change it. Both damping
coefficients are zero because the extraction provides no damping calibration.

### Reproduction and Limits

The unit test regenerates the [synthetic export](evidence/18196_m1_driver.json)
and compares every field, rounding floats to nine decimal places for
platform variation. It drives the current reference driver with x = t² m
and lead shoulder Y rotation t rad for four samples 0.125 s apart. The grip
is open. Shoulder, wrist and clubhead RMS distances to the plane are 58.44,
58.44 and 0 mm respectively. The test checks the projected acceleration of
−2 m/s² and a separate rotating hub. This supplies no evidence of accuracy
on a golfer, speed, tracking or forward replay. The matched two-link
algebra check below is a separate slice; the reduction-error report and
benchmark comparisons also remain separate work packages.

## Matched Two-Link Fixture

**Inertia unqualified.** WP3a of #18196 adds `matched.py` beside the
reduction. `MatchedModel(parameters)` compiles a MuJoCo chain with the same
links as `DoublePendulumDynamics`: world x right, y up, +Z hinges and
projected gravity along −y. Two slides and a rotation carry the prescribed
hub. The shoulder and wrist are relative hinges with viscous damping, and
both link centres of mass lie on local −y. Only the central Z inertia
enters planar motion. The hub carrier's unit mass and inertia affect the
reaction rows alone.

At each evaluation the complete position and velocity are set, and
acceleration (p″x, p″y, β″, 0, 0) is supplied to MuJoCo inverse dynamics.
Its last two hinge efforts `b` include every hub, gravity, velocity and
damping load. The free 2 × 2 block solves `Mqq q″ = τ − b` from MuJoCo's
dense inertia, with the engine's 1e-12 singularity threshold. Nothing is
integrated or tracked through a penalty servo. MuJoCo is an optional extra,
imported only when the fixture is built.

`test_m1_matched.py` compares the [equations above](#equations-and-integration)
with this fixture for the default parameters and for a WP2 export of the
synthetic driver bundle. Four states and four hub conditions (stationary,
uniform translation, rotation without translational acceleration, combined)
give 32 comparisons, and the four reduced hub samples add four more, all at
torques (5.3, −1.2) N m. For each joint require
|Δa| ≤ 10⁻¹⁰ rad/s² + 10⁻⁸ |a MuJoCo|. With MuJoCo 3.3.4 the largest
absolute difference over the 36 comparisons was 2.49 × 10⁻¹⁴ rad/s².
Changing the upper-arm mass by 1 kg or flipping the sign of the hub
translational acceleration moved the two models apart by 0.86 and
9.37 rad/s² respectively on the combined sample, so the check is not
vacuous. Contract tests reject non-planar states, non-finite torques and
invalid parameters. The module is skipped when MuJoCo is absent.

This checks algebra only. It does not validate the reduced model against a
golfer and makes no speed claim. The reduction-error report (WP3b) and the
benchmark (WP4) remain separate slices.

```sh
python3 -m pytest tests/engines/pendulum_models/python/double_pendulum_model/test_m1_matched.py
```
