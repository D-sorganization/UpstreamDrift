# UD-B-02: Make Golfer Wrist Torques and Wrist Damping Act on the Mechanism Instead of on Dangling Coordinates

| Field                    | Value                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-B-02`                                                                                                |
| Severity                 | High                                                                                                     |
| Category                 | scientific-accuracy                                                                                      |
| Auditor Confidence       | Confirmed-Reproduced                                                                                     |
| Independent Verification | Confirmed by independent verifier                                                                        |
| Domain                   | [UD-B](../domains/UD-B.md) — Dynamics Kernels: Spatial Algebra, Screw Theory, ZTCF/ZVCF, Pendulum Models |
| Suggested Issue Template | Physics                                                                                                  |
| Suggested Labels         | `physics`, `needs-triage`                                                                                |
| Size                     | S                                                                                                        |
| Suggested Assignee       | Low-level agent                                                                                          |
| Wave                     | 1                                                                                                        |
| Depends On               | None                                                                                                     |
| Related                  | `UD-B-01`                                                                                                |
| Shares Files With        | `UD-B-01`                                                                                                |
| Owner Decision Needed    | No                                                                                                       |
| Prior Coverage           | none                                                                                                     |
| Baseline Commit          | `06eb3654b6e3`                                                                                           |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Independent KKT solution at an exactly closed pose: zero-torque accelerations match the repo to 3e-13. Adding 20 N·m at either wrist changes the repo's accelerations by at most 2e-13, while virtual work gives up to 199 rad/s² (73 at the club). In 0.4 s runs, ±25 N·m wrist torques or 5 N·m·s wrist damping change the states by under 1e-6. The zero wrist columns are documented as deliberate, but the GUI offers wrist torque and damping inputs and the torque optimiser varies both wrist torques, with no warning. The Tools copy behind the launcher tile behaves the same. **Fix caveat:** the step 1 stopgap (raise on non-zero wrist torque or damping) would break `create_calibrated_golfer_params`, which sets wrist damping to 0.1, and the torque optimiser. Land it together with step 2, or update those callers first.

## Locations

- `src/shared/python/loop_nullspace/constrained_dynamics.py` (lines 137-150, 142-147)
- `src/shared/python/pendulum_simulator/constraint_solver.py` (lines 137-140, 60-97, 79-93)
- `src/shared/python/pendulum_simulator/dynamics_quantities.py`
- `src/shared/python/pendulum_simulator/golfer_dynamics.py` (lines 254-300)
- `src/shared/python/pendulum_simulator/gui/_equations_popup_dynamics_html.py` (lines 178-179)
- `src/shared/python/pendulum_simulator/gui/_equations_popup_jacobians_html.py` (lines 439-449)
- `src/shared/python/pendulum_simulator/gui/controls_widget_golfer.py` (lines 400-408)
- `src/shared/python/pendulum_simulator/physics_golfer.py` (lines 44-57, 54-57)

## Problem

The golfer state has eight coordinates; `q[3]` and `q[6]` are the right and left "wrist relative angles", and the GUI offers a torque profile ("R Wrist", "L Wrist") and a viscous damping coefficient (`b_rh`, `b_lh`) for each. Nothing in the model depends on those two coordinates: no point in the forward kinematics moves with them, the mass matrix has identically zero rows and columns for them, and the closure Jacobian has zero columns for them. A torque applied to either one produces the equation `0 = tau`, which has no solution; the solver's least-squares fallback discards it without a message. Wrist torque and wrist damping therefore have no effect on any simulated golfer motion, and the two wrist coordinates never move.

## Evidence

Solver comment claims the singular system is always consistent (`loop_nullspace/constrained_dynamics.py:142-147`):

```python
    kkt = np.block([[mass, -jac.T], [jac, np.zeros((m, m))]])
    rhs = np.concatenate([free_load, -drift])
    # Minimum-norm least squares: exact for the consistent singular system a
    # massless degree of freedom leaves (zero columns in M and J), and equal
    # to the direct solve whenever the block matrix is nonsingular.
    sol = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
```

The golfer solver puts the seven joint torques, wrists included, on the load vector and enables that fallback (`constraint_solver.py:79-93`, `singular_mass_fallback=True`).

Reproduction (`../evidence/UD-B/repro_golfer_wrist_torque.py.txt`, GUI-preset masses and lengths with the upper-body segments disabled so that UD-B-01 does not interfere):

```python
state = np.concatenate([q, np.zeros(8)])     # q projected onto the closure manifold
names = ["hub", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist"]
base = cs.constrained_accelerations(state, 0.0, p, lambda t: (0,)*7)
for j, n in enumerate(names):
    tau = [0.0]*7; tau[j] = 20.0
    a = cs.constrained_accelerations(state, 0.0, p, lambda t, tau=tuple(tau): tau)
    print(f"20 N·m at {n:<10} -> max|Δqddot| = {np.abs(a-base).max():9.4f}")
```

Output (abridged to the summary column, then the structural checks and a full simulation):

```text
20 N·m at hub        -> max|Δqddot| =   48.8751
20 N·m at r_shoulder -> max|Δqddot| =   80.9890
20 N·m at r_elbow    -> max|Δqddot| =  302.9327
20 N·m at r_wrist    -> max|Δqddot| =    0.0000
20 N·m at l_shoulder -> max|Δqddot| =   78.4895
20 N·m at l_elbow    -> max|Δqddot| =  284.8010
20 N·m at l_wrist    -> max|Δqddot| =    0.0000
FK keys moved by a 0.3 rad change of q[3] (r_wrist): []
constraint change: 0.0  M change: 0.0
--- full simulation, 0.4 s, 'Backswing Start' preset angles
max |state(wrist torques ±25 N·m) - state(zero torque)| over the run: 6.289982223961488e-07
max |state(elbow torque 25 N·m)   - state(zero torque)| over the run: 86.43187310586639
right-wrist coordinate q[3] over the run (deg): min -5.0000 max -5.0000
```

Structure (`../evidence/UD-B/check_golfer_constraints.py.txt`):

```text
constraint Jacobian shape (4, 8) singular values [1.4391 0.3269 0.     0.    ] -> numerical rank 2
mass matrix eigenvalues: [0.     0.     0.0474 0.0596 0.1674 0.2846 1.6116 2.9389]  zero rows: [3, 6]
KKT (10x10) singular values: [2.9416 2.0981 0.5072 0.3474 0.2518 0.1491 0.078  0.0488 0.     0.    ] -> rank 8 of 10
```

Refutation attempt: the club coordinate `q[7]` receives no torque by construction (`constraint_solver.py:137-140`, "club DOF has no independent torque"), so there is no other route by which a wrist torque could reach the club; an elbow torque of the same size changes the trajectory by 86 state units, so the comparison is sensitive.

## Why It Is Wrong

In the mechanism described (hands pinned to the club at two grip points), the wrist angle is not an independent coordinate: it is `theta_club - (theta_hub + alpha_shoulder + alpha_elbow)`. A wrist torque `tau_w` does virtual work `tau_w * delta(theta_club - theta_forearm)`, so its generalised force is `+tau_w` on `theta_club` and `-tau_w` on each of `theta_hub`, `alpha_shoulder`, `alpha_elbow` of that arm. Applying it to a coordinate that appears nowhere else gives the row `0 * qddot = tau_w`, which is inconsistent for `tau_w != 0`. `numpy.linalg.lstsq` returns the minimum-residual solution and the code never checks the residual, so the torque is dropped. The same holds for wrist damping, which multiplies a velocity that is always zero. Related documentation is also inaccurate: the equations popup states that the mass matrix is "symmetric positive definite" (`_equations_popup_dynamics_html.py:178-179`) and that the constraint Jacobian must have "full row rank (rank = c = 4)" with singularity "detected via SVD and logged" (`_equations_popup_jacobians_html.py:439-449`); in fact M has two structurally zero rows, the Jacobian has rank 2 by construction (`INDEPENDENT_CLOSURE_ROWS = (0, 1)`), and the fallback docstring in `constrained_dynamics.py:194-196` names the "massless club degree of freedom" although the massless coordinates are the two wrists.

## Impact

Wrist action — delayed release, active uncocking, lead-wrist torque — is one of the main things a golf-swing model is used to study. In this model those inputs are accepted and plotted as applied torques but have no mechanical effect, and any joint-power figure formed as torque times the stored wrist rate is identically zero. Displayed wrist angles are constants equal to their initial values and do not represent the forearm–club angle.

## Fix Specification

1. Stopgap, small and safe: in `loop_nullspace.constrained_dynamics._block_solve`, after the `lstsq` call compute `r = kkt @ sol - rhs` and raise `ValueError` when `norm(r, inf) > 1e-9 * max(1, norm(rhs, inf))`. Update the comment and the `constrained_acceleration` docstring to say the fallback is only valid for a consistent system. In `constraint_solver._solve_constrained_dynamics`, raise a `ValueError` naming the wrist channels when `tau[3]`, `tau[6]`, `b_rh` or `b_lh` is non-zero, until step 2 lands. This turns silent loss into an explicit error.
2. Proper fix: map wrist torques through the kinematics. In `_solve_constrained_dynamics` build the generalised load as `Q = S^T tau` with, for the right wrist, `Q[7] += tau_rh; Q[0] -= tau_rh; Q[1] -= tau_rh; Q[2] -= tau_rh`, and for the left wrist `Q[7] += tau_lh; Q[0] -= tau_lh; Q[4] -= tau_lh; Q[5] -= tau_lh`. Leave `Q[3] = Q[6] = 0`. State the sign convention (positive wrist torque rotates the club counter-clockwise relative to the forearm) in `physics_golfer.py` and the GUI tooltips.
3. Apply wrist viscous damping to the true relative rate: `tau_damp_rh = -b_rh * (qdot[7] - qdot[0] - qdot[1] - qdot[2])`, mapped with the same `S^T`; likewise for the left wrist.
4. Make the stored wrist coordinates meaningful: after each step (or in the result accessor) set `q[3] = q[7] - (q[0] + q[1] + q[2])` and `q[6] = q[7] - (q[0] + q[4] + q[5])`, or remove them from the integrated state and expose them as derived series. Check every consumer that reads `q[3]`/`q[6]` (GUI plots, `data_extractor`, power/work in `dynamics_quantities.py`) so that joint power uses the true relative rate.
5. Correct the three documentation statements listed under Why It Is Wrong, and the model docstring's "4 scalar constraints" (`physics_golfer.py:54-57`): two independent scalar closure equations remain once the club base is defined from the right hand.
6. The Tools canonical package and the Rust `golfer.rs` must receive the same mapping; open the coordinated Tools issue. Do not edit `vendor/ud-tools/`.
7. Do not add a small artificial inertia to the wrist coordinates to make M invertible; that would create two free-spinning rotors, not wrists.

## Tests to Add

- `tests/unit/loop_nullspace/test_constrained_dynamics.py::test_singular_fallback_rejects_inconsistent_load` — `M = diag(1, 0)`, `J` empty (0x2), `h = 0`, `tau = (0, 1)`, `singular_mass_fallback=True` raises `ValueError`; with `tau = (1, 0)` returns `a = (1, 0)`.
- `tests/unit/pendulum_simulator/test_golfer_wrist_actuation.py::test_wrist_torque_changes_club_acceleration` — at the reproduction state, 20 N·m at the right wrist changes `qddot[7]` by more than 1 rad/s^2 (after step 2), or raises `ValueError` (after step 1 only).
- `::test_wrist_torque_power_balance` — zero gravity (`g = 0`), zero damping, constant wrist torque for 0.2 s: change in kinetic energy equals `integral tau_rh * (qdot[7] - qdot[0] - qdot[1] - qdot[2]) dt` within 1e-3 relative.
- `::test_internal_torque_produces_no_net_hub_load_at_rest_symmetry` — equal and opposite wrist torques in a left-right symmetric pose and parameter set produce zero hub acceleration to 1e-9.
- `::test_wrist_coordinate_tracks_forearm_club_angle` — after a 0.3 s run, `q[3] == q[7] - (q[0] + q[1] + q[2])` to 1e-9.

## Acceptance Criteria

- [ ] A non-zero wrist torque either changes the motion consistently with virtual work or raises; it is never silently ignored.
- [ ] `_block_solve` rejects an inconsistent singular system.
- [ ] Work done by wrist torque equals the change in mechanical energy in a gravity-free, undamped run.
- [ ] Reported wrist angles equal the forearm–club relative angle.
- [ ] Popup text and docstrings no longer claim a positive-definite M or a rank-4 closure Jacobian.

## Size and Dependencies

Step 1: S (<100 lines). Steps 2–5: M (100–400 lines). Split into two PRs in that order. Depends on nothing; coordinate with UD-B-01 because both touch the golfer dynamics and both need a Tools counterpart.

## Reproduction Scripts

- [`check_golfer_constraints.py.txt`](../evidence/UD-B/check_golfer_constraints.py.txt)
- [`repro_golfer_wrist_torque.py.txt`](../evidence/UD-B/repro_golfer_wrist_torque.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
