# Estimated Ground-Reaction Force Conic Problem

The #18082 assembly and #18083 whole-body solve use right-handed Z-up
coordinates and SI units. The decision vector is
`x = [qdd, tau_act, f_grf, lambda_weld]`. Each contact wrench
`[fx, fy, fz, tx, ty, tz]` acts at the patch center.

- Dynamics: `M qdd - S_a tau - J_c' f - J_w' lambda = -(C qdot + g)`.
- Weld closure: `J_w qdd = -Jdot_w qdot`.
- Friction, pressure center, free moment: `sqrt(fx^2 + fy^2) <= mu fz`,
  `|ty| <= Lx fz`, `|tx| <= Ly fz`, `|tz| <= mu_tor fz`, `fz >= 0`.
- Feasibility (`tol = 1e-9`, relative to `m g0`, `m g0 L_ref` and `g0`).

The output consists of model estimates for flat rectangular patches.
Scientific qualification requires independent physical validation.

## Whole-Body Solve

Pass the output of `assemble_estimated_grf_problem(state, weights)` to
`estimated_grf_solver.solve_whole_body_grf(bundle)`. The Clarabel backend in
`loop_nullspace.solvers` minimizes $x^T P x/2 + c^T x$ under the assembled
equalities, unilateral and support inequalities, and one exact second-order
cone per contact. The root and joint acceleration and torque tracking weights
are squared. The GRF and weld penalties enter the diagonal directly.

The separate #18212 `solve_estimated_grf` entry point accepts a net wrench
and foot contact specifications.

Root acceleration is normally free to depart from its soft target.
Use `required_root_qdd` only to prescribe six independent root accelerations
in m/s² and rad/s². The solver adds six equality rows and checks the resulting
root error. A demand outside the contact limits can then be infeasible.

The result exposes a read-only `x` in the assembly's slice order only after
the independent residual audit passes. The additional ceiling is 1e-6 on
scaled root force and moment, weld residual, prescribed root error, friction
excess in N, support and torsion excess in N·m and pressure-center distance in
metres. Above 1e-6 N normal load, use the Euclidean distance from the pressure
center to the contact rectangle. At lighter loads the moment inequalities
still apply. An infeasible solve returns its status, reason and available
dual certificate. Missing Clarabel raises `SolverUnavailable`. No force is
injected into a simulation.

## Synthetic Stance Comparison

`python3 -m pytest -m unit tests/unit/motion_matching/test_whole_body_grf.py`
exercises two stationary foot markers 0.30 m apart. Each sphere has a 40 mm
radius and supports half of 70 kg at equilibrium, with 50 kN/m stiffness and
0.2 s/m damping.

All three methods receive the same input: foot heights with independent 1 mm
RMS marker noise, differentiated at 120 Hz. The root acceleration reference is
the mean second difference of those noisy heights; none receives the true
acceleration.

- Hunt–Crossley evaluates the shared contact law.
- The reference-only control is `F = m (a_ref + g)`, with no contact model.
- The whole-body estimate uses `a_ref` as its soft root target, with no
  prescribed root constraint.

Each method integrates net force divided by mass plus gravity over 48 equal
intervals, starting at rest. The metric is RMS three-dimensional displacement
of the free root from its stationary position.

| Seed | Hunt–Crossley (mm) | Reference Only (mm) | Whole-Body Estimate (mm) |
| ---- | -----------------: | ------------------: | -----------------------: |
| 11   |              2.056 |               5.984 |                    6.982 |
| 22   |              3.951 |               4.392 |                   13.263 |
| 33   |              2.309 |              17.801 |                   17.801 |

This comparison shows no drift benefit from the whole-body estimate. With equal
information it drifts more than Hunt–Crossley on all three seeds and no less
than the reference-only control. The previously published advantage came from a
near-exact pelvis reference (0.008 m/s² noise) that only the estimator received.
The fixture cannot establish accuracy against force plates or drift over a
captured swing.
