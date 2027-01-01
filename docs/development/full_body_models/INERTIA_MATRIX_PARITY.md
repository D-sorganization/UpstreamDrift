# Generalized Mass Matrix Parity

The MuJoCo inertia-view gate checks the kinetic energy implied by the exported
solids at each synthetic pose. The report identifies the input by its spec hash
and records the MuJoCo version. It uses the same ellipsoid transforms as the
viewer without rendering any frames.

## Claimed Engines

Proposed roster for the parity gate of #18144, from its triage plan. The owner
has not confirmed it. Only a "measured" row is evidence about an engine.

| Engine    | Role in the Gate                           | Inertia Measured |
| --------- | ------------------------------------------ | ---------------- |
| MuJoCo    | Claimed                                    | Yes              |
| Pinocchio | Claimed                                    | No               |
| Drake     | Claimed                                    | No               |
| OpenSim   | Claimed                                    | No               |
| MyoSuite  | Counted with MuJoCo, which compiles it     | No               |
| Simscape  | Excluded                                   | No               |

## Engine Interface

`src/shared/python/body_part_viz/inertia_parity.py` holds the comparison, the
tolerances and the report, and imports no physics engine. An engine joins by
implementing `InertiaEngine`: per compiled segment its mass, COM and tensor, its
segment frames, point Jacobians, armature and dense mass matrix.
`MujocoInertiaEngine` in `mujoco/python/inertia_view_parity.py` is the only
implementation so far.

## Calculation

<!-- prettier-ignore-start -->

Combine the drawn solids of each weld group in its root frame, including the
parallel-axis shifts to the group's centre of mass (COM). Express the COM
and the inertia tensor about that COM in the world frame. For each group
use the engine's point Jacobian at the **drawn** COM to get world linear and
angular velocity maps \(J_v\) and \(J_\omega\) in engine DOF order.

Equating twice the kinetic energy to \(v^T M v\) gives

\[
M_{\mathrm{view}}=\operatorname{diag}(a)+
\sum_g \left(m_g J_{v,g}^T J_{v,g}
+J_{\omega,g}^T I_{g,\mathrm{world}}J_{\omega,g}\right).
\]

<!-- prettier-ignore-end -->

Here \(a\) is the compiled DOF armature, added once. This independently
assembles inertia while sharing the engine's kinematics. It tests the
unconstrained mass matrix before any contact or loop-closure solve.
No parameters are fitted. Agreement does not validate anatomy, trajectories,
forces or other engines.

## Acceptance and Reproduction

Run `python -m scripts.check_inertia_view_parity --samples 10` with the
repository root and pinned Tools source on the Python path. The default
seed is zero. Each scalar coordinate is sampled uniformly from −0.5 to
+0.5 m or rad. At each pose refresh the engine position computations and
compare every entry against the dense MuJoCo matrix. The absolute limit
is 1e-9 in the corresponding SI unit (kg for two slides, kg·m for a slide
and hinge, kg·m² for two hinges). Any non-finite difference, omitted solid
or failed segment also fails the gate. Sample and DOF indices start at zero.

With MuJoCo 3.8.0 the four standard driver and iron cases passed over ten
poses each. Their largest absolute error was 4.27e-14 kg or less. The
`club-975d` case now passes too: the shaft stations sit on the drawn shaft
line, mapped into the compiled element frame, and split the rod's inertia by
mass (Refs #18146). The check leaves both representations unchanged.
