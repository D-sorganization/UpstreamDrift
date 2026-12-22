# UD-B-04: Include Joint Damping and Friction in the Triple-Pendulum Zero-Torque Counterfactual

| Field                    | Value                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-B-04`                                                                                                |
| Severity                 | Medium                                                                                                   |
| Category                 | scientific-accuracy                                                                                      |
| Auditor Confidence       | Confirmed-Reproduced                                                                                     |
| Independent Verification | Partially confirmed by independent verifier (see Verification Notes)                                     |
| Domain                   | [UD-B](../domains/UD-B.md) — Dynamics Kernels: Spatial Algebra, Screw Theory, ZTCF/ZVCF, Pendulum Models |
| Suggested Issue Template | Physics                                                                                                  |
| Suggested Labels         | `physics`, `needs-triage`                                                                                |
| Size                     | S                                                                                                        |
| Suggested Assignee       | Senior agent or interactive session                                                                      |
| Wave                     | 2                                                                                                        |
| Depends On               | None                                                                                                     |
| Related                  | None                                                                                                     |
| Shares Files With        | `UD-B-03`, `UD-B-10`                                                                                     |
| Owner Decision Needed    | No                                                                                                       |
| Prior Coverage           | none                                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                                           |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

True: `_zero_torque_qddot_triple` equals the _undamped_ equations (3e-15), whereas the integrator at zero torque includes joint damping. With the dataclass default damping (0.35/0.30/0.25), the error over 200 random states has a median of 15.5 % and a maximum of 195 %. Not true: that default GUI runs are biased. The triple-pendulum GUI fields and panel builders default b1–b3 to 0.0 and no preset sets them, so the result is wrong only after a user enters damping. The overlay that uses it is also off by default. **Severity Medium** (non-default input, optional overlay). The fix is correct; the preferred form, calling the model's own right-hand side with zero torque, is the better one. The Tools copy that the launcher tile runs has the same defect and needs the same change.

## Locations

- `src/shared/python/pendulum_simulator/counterfactual.py` (lines 42)
- `src/shared/python/pendulum_simulator/gui/pendulum_widget.py` (lines 160-176)
- `src/shared/python/pendulum_simulator/physics_triple.py` (lines 386-388, 55-57)

## Problem

`_zero_torque_qddot_triple` computes the zero-torque (drift) acceleration as `M^-1(-C - G)` on the stated ground that "physics_triple has no friction model". `physics_triple` does have one (`friction_torque_vector`: viscous plus Coulomb), with non-zero default viscous coefficients 0.35, 0.30 and 0.25 N·m·s/rad, and the triple integrator uses it. The counterfactual is therefore not the acceleration the model would have with the applied torque set to zero.

## Evidence

`counterfactual.py:42` and `:152-156`:

```python
# Note: physics_triple does not model joint friction (no friction_torque_vector)
...
    M = mass_matrix_triple(phi1, phi2, params)
    C = coriolis_vector_triple(phi1, phi2, dtheta1, dphi1, dphi2, params)
    G = gravity_vector_triple(_theta1, phi1, phi2, params)
    # physics_triple has no friction model → passive rhs = -C - G only
    rhs = -C - G
```

`physics_triple.py:386-388`:

```python
    tau_f1 = -params.b1 * dtheta1 - params.mu1 * np.sign(dtheta1)
    tau_f2 = -params.b2 * dphi1 - params.mu2 * np.sign(dphi1)
    tau_f3 = -params.b3 * dphi2 - params.mu3 * np.sign(dphi2)
```

Reproduction (`../evidence/UD-B/repro_triple_ztcf.py.txt`):

```python
p = pt.TriplePendulumParams(m1=4.0, m2=1.5, m3=0.5, L1=0.3, L2=0.35, L3=1.1)   # default damping
state = np.array([0.6, -0.4, 0.9, 6.0, -8.0, 20.0])
qdd_eom = np.asarray(pt.equations_of_motion(state, 0.0, p, lambda t: (0.0, 0.0, 0.0)))[3:]
qdd_cf = cf._zero_torque_qddot_triple(state, p)
```

Output:

```text
default damping b1,b2,b3 = 0.35 0.3 0.25
EOM with tau=0          qdd = [ -81.0182  414.4927 -401.9536]
_zero_torque_qddot_triple   = [ -56.0643  333.0588 -332.0107]
difference                  = [ 24.9539 -81.4339  69.943 ]  (rel. to |EOM|: 18.9%)
M^-1 * friction_torque      = [-24.9539  81.4339 -69.943 ]
zero-torque joint forces vs actual forces at tau=0 (should be identical):
   shoulder: counterfactual [-102.942  150.47 ]   actual [-104.624  126.363]
   wrist1: counterfactual [-23.023 113.576]   actual [  0.009 106.378]
   wrist2: counterfactual [-135.16    68.792]   actual [-131.921   62.043]
```

The difference equals `M^-1` times the friction torque to all printed digits, which identifies the cause.

## Why It Is Wrong

SPEC.md §4 (lines 69–72): "ZTCF is the drift component: set the declared applied torque to zero while retaining the velocity-dependent, gravity, and other autonomous terms of the declared plant." Joint damping and friction are autonomous, velocity-dependent terms of the declared plant. The double-pendulum counterpart retains them (`counterfactual.py:74-77`, `rhs = tau_friction - C - G`), so the two models disagree on what the counterfactual means. With the defaults, the drift acceleration is wrong by 19 % of its magnitude at a downswing-like state, and the "control" share (actual minus zero-torque) is wrong by the same absolute amount.

## Impact

The GUI pre-computes zero-torque joint forces for every frame of a triple-pendulum run (`pendulum_widget.py:160-176`) and displays them against the actual forces. With default parameters those counterfactual forces include a spurious component (for example -23 N against 0 N horizontally at the first wrist in the case above), so the drift/control attribution shown to the user is biased whenever damping is non-zero, which is the default.

## Fix Specification

1. In `counterfactual.py` import `friction_torque_vector` from `physics_triple` (alias `friction_torque_vector_triple`) and set `rhs = friction_torque_vector_triple(dtheta1, dphi1, dphi2, params) - C - G`. Delete the two incorrect comments.
2. Better, and preferred: obtain the zero-torque acceleration from the model's own right-hand side with a zero torque function, so that the counterfactual can never diverge from the integrator again — `qddot = equations_of_motion(state, t, params, lambda _t: (0.0, 0.0, 0.0), ...)[3:]`, passing the same `limits`/`clamp` settings the run used. Do the same for the double pendulum.
3. The double pendulum currently has two zero-torque definitions: `physics.ztcf_accelerations` includes joint-limit torques, `counterfactual._zero_torque_qddot_double` does not. Keep one (the first) and make the second delegate to it; decide explicitly, and document, whether passive joint-limit torques belong to drift (they are autonomous, so under SPEC §4 they do).
4. Do not change SPEC §4. Do not redefine drift to exclude dissipation in order to keep existing snapshots.

## Tests to Add

- `tests/unit/pendulum_simulator/test_counterfactual_triple.py::test_zero_torque_qddot_equals_eom_at_zero_torque` — state and parameters as above: `np.allclose(_zero_torque_qddot_triple(state, p), equations_of_motion(state, 0, p, zero)[3:], atol=1e-10)`; repeat with `mu1=mu2=mu3=0.2`.
- `::test_drift_plus_control_equals_total` — for a random torque, `qdd_total - qdd_zero_torque == M^-1 tau` within 1e-9.
- `::test_zero_torque_joint_forces_match_actual_when_torque_zero` — `zero_torque_joint_forces_triple(state, p)` equals `net_joint_forces(state, qdd_eom, p)` within 1e-9 for every joint.
- `tests/unit/pendulum_simulator/test_counterfactual_double.py::test_single_ztcf_definition` — `_zero_torque_qddot_double` equals `ztcf_accelerations` with and without joint limits.

## Acceptance Criteria

- [ ] Triple zero-torque acceleration equals the model's EOM evaluated at zero applied torque for damped and Coulomb-friction parameter sets.
- [ ] Drift plus control equals total acceleration at a fixed state for the triple model.
- [ ] One zero-torque definition per model; the double and triple agree on including dissipation and joint-limit torques.
- [ ] No comment claims that `physics_triple` lacks a friction model.

## Size and Dependencies

S (<100 lines). No dependencies.

## Reproduction Scripts

- [`repro_triple_ztcf.py.txt`](../evidence/UD-B/repro_triple_ztcf.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
