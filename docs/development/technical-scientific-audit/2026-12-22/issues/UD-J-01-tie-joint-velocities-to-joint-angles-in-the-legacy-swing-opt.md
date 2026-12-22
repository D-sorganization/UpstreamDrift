# UD-J-01: Tie Joint Velocities to Joint Angles in the Legacy Swing Optimizer

| Field                    | Value                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-J-01`                                                                                               |
| Severity                 | Medium                                                                                                  |
| Category                 | scientific-accuracy                                                                                     |
| Auditor Confidence       | Confirmed-Reproduced                                                                                    |
| Independent Verification | Confirmed by independent verifier                                                                       |
| Domain                   | [UD-J](../domains/UD-J.md) — Estimation, Closed-Loop Null-Space Analysis, Perturbation and Optimisation |
| Suggested Issue Template | Physics                                                                                                 |
| Suggested Labels         | `physics`, `needs-triage`                                                                               |
| Size                     | M                                                                                                       |
| Suggested Assignee       | Low-level agent                                                                                         |
| Wave                     | 2                                                                                                       |
| Depends On               | None                                                                                                    |
| Related                  | None                                                                                                    |
| Shares Files With        | `UD-A-10`                                                                                               |
| Owner Decision Needed    | No                                                                                                      |
| Prior Coverage           | none                                                                                                    |
| Baseline Commit          | `06eb3654b6e3`                                                                                          |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Ran the optimiser at several grid sizes. The speed-only optimum was 20.4, 43.8 and 90.4 m/s for 8, 16 and 32 nodes, all with `success=True`, so the answer follows the grid. Dividing the torque limits by 1000 left the 8-node and 16-node results unchanged. The reported velocity differed from the derivative of the reported angles by up to 21.4 rad/s, and with the reduced limits the final kinetic energy was 1321 J against 1.7 J of work from the reported torques. Randomising the velocity block changed club speed by exactly zero, and randomising the angles changed torque by exactly zero, so the variables are not coupled. Lowered to Medium: the launcher tile is marked experimental and labelled "Swing Optimizer (Library Only)", running the module discards its result, and the feature registry lists no API or web version.

## Locations

- `src/config/capability_migration.json` (lines 277-288)
- `src/shared/python/optimization/_swing_constraints.py` (lines 47-65)
- `src/shared/python/optimization/_swing_kinematics.py` (lines 130-138, 156-158, 52, 76-88, 96)
- `src/shared/python/optimization/casadi_backend.py`
- `src/shared/python/optimization/swing_optimizer.py` (lines 8-9)
- `tests/unit/optimization/test_swing_optimizer.py`

## Problem

The decision vector is `[angles, velocities]` at the nodes, with no constraint that the velocity block is the
time derivative of the angle block. Clubhead speed is computed only from the angles; torques, the torque-limit
constraint, the energy term and most of the injury term are computed only from the velocity block. The
optimiser therefore raises clubhead speed through the angles and keeps the velocity block small, so the
physical limits never bind. The result is reported with `success=True` as an optimal swing.

## Evidence

`_swing_kinematics.py:76-88`:

```python
    angles = x[: n_joints * n_nodes].reshape(n_joints, n_nodes)
    velocities = x[n_joints * n_nodes :].reshape(n_joints, n_nodes)
    ...
    for i, joint in enumerate(JOINTS):
        accel = np.gradient(velocities[i], dt)
        joint_torques[joint] = system_moi * accel * 0.1
```

`_swing_kinematics.py:130-138` (clubhead from angles only, three of seven joints):

```python
    total_angle = trunk_rot + shoulder_h + wrist
    radius = arm_length + club_length
    position[:, 0] = radius * np.sin(total_angle)
    ...
        velocity[:, dim] = np.gradient(position[:, dim], dt)
```

`swing_optimizer.py:8-9`: "Multi-objective trajectory optimization for the golf swing using forward dynamics.
This is the core differentiating feature - generating optimal swings".

`../evidence/UD-J/run.sh.txt r05_swing_optimizer.py` (12 nodes, objectives speed + injury + energy, torque limits on):

```
success=True  wall=1.3s  system_moi=1.799 kg m^2
joint                 max|d(angle)/dt|  max|reported vel|   max|tau reported|  max|tau implied by angles|  limit
hip_rotation                    2.40              1.81               2.19                    2.57       150.0
trunk_rotation                  8.90              3.40               4.10                    7.72       250.0
shoulder_horizontal            11.90              5.67               6.84                    9.84       120.0
shoulder_vertical               4.50              3.40               4.10                    4.81       120.0
elbow_flexion                   3.60              2.72               3.28                    3.85        60.0
wrist_cock                      8.00              2.72               3.28                    7.08        20.0
wrist_rotation                  3.00              2.27               2.73                    3.21        20.0
  zero hip_rotation           -> impact speed    32.45 (base 32.45)
  zero trunk_rotation         -> impact speed    28.70 (base 32.45)
  zero shoulder_horizontal    -> impact speed    25.85 (base 32.45)
  zero shoulder_vertical      -> impact speed    32.45 (base 32.45)
  zero elbow_flexion          -> impact speed    32.45 (base 32.45)
  zero wrist_cock             -> impact speed    29.41 (base 32.45)
  zero wrist_rotation         -> impact speed    32.45 (base 32.45)
  zero ALL velocity variables -> impact speed 32.45, max|torque| 0 N m, torque constraint min margin 20.00
```

("zero" rows replace one joint's angle trajectory by zeros; the last row zeroes the whole velocity block.)
`../evidence/UD-J/run.sh.txt r06_swing_mesh.py` (speed objective only):

```
torque limits x1  n_nodes=  8  success=True  'optimal' impact speed=   20.65 m/s  max reported |tau|=4.89  (0s)
torque limits x1  n_nodes= 16  success=True  'optimal' impact speed=   44.25 m/s  max reported |tau|=13.3  (0s)
torque limits x1  n_nodes= 32  success=True  'optimal' impact speed=   91.45 m/s  max reported |tau|=23.9  (0s)
torque limits x0.001  n_nodes=  8  success=True  'optimal' impact speed=   20.65 m/s  max reported |tau|=0.25  (0s)
torque limits x0.001  n_nodes= 16  success=True  'optimal' impact speed=   44.25 m/s  max reported |tau|=0.25  (0s)
torque limits x0.001  n_nodes= 32  success=True  'optimal' impact speed=   45.72 m/s  max reported |tau|=0.25  (2s)
```

(The last row stops lower only because SLSQP has to drive the unrelated velocity block down from its initial
guess; the result is still 45.7 m/s with every reported torque at 0.25 N·m.)
Refutation attempt: the module docstring (`swing_optimizer.py:19-23`) discloses a "lumped-inertia closed-form
model" and "no direct collocation", but not the decoupling; `tests/unit/optimization/test_swing_optimizer.py`
has no test relating velocities to angles or checking mesh convergence.

## Why It Is Wrong

A trajectory optimisation must enforce `q̇ = v` (and `M v̇ = τ − h` or a declared surrogate) between nodes;
otherwise the state is not a trajectory. Here `∂(speed)/∂(velocity block) = 0` and
`∂(torque)/∂(angle block) = 0`, so the torque constraint cannot limit speed, and the 30 rad/s velocity bound
(`_swing_kinematics.py:156-158`) bounds only the unused block. The "optimum" is exactly proportional to the
number of intervals: 20.65/7 = 44.25/15 = 91.45/31 = 2.95 m/s per interval, which is what a bounded change of
clubhead position across one node interval divided by a shrinking interval length gives (my reading of the
mechanism; the proportionality itself is measured). That is a discretisation artefact, not a swing. A
44 m/s clubhead with every reported joint torque at or below 0.25 N·m is also energetically impossible for
the module's own inertia: `½ · 1.8 kg·m² · (v/R)²` is several hundred joules for any lever `R` of 1.5–2 m,
while 0.25 N·m acting through a few radians delivers of the order of 1 J per joint.

## Impact

Every result of the SciPy path of the "Swing Optimizer" launcher tile (`lifecycle: active_feature`): optimal
joint trajectories, clubhead speed, the derived ball speed and carry, torque histories, energy cost and
injury risk. Four of the seven joints (hip rotation, shoulder vertical, elbow flexion, wrist rotation) have no
effect on clubhead speed at all (`r05`). The reported optimum is wrong by a mesh-dependent factor with no
upper bound.

## Fix Specification

1. In `_swing_kinematics.py`, remove the velocity block from the decision vector: decision `x = angles.flatten()`
   only. Derive `velocities = np.gradient(angles, dt, axis=1)` and `accel = np.gradient(velocities, dt, axis=1)`
   inside `vector_to_trajectory`. Update `generate_initial_guess`, `trajectory_to_vector`, `get_bounds`
   (replace the velocity bounds with a nonlinear inequality `30 − |velocities| ≥ 0`).
2. Keep the decision layout used by the CasADi warm start working: `casadi_backend.py` documents the layout
   `[angles.flatten(), velocities.flatten()]`; add an adapter `pack_state(angles)` that fills the velocity half
   by differentiation, and use it wherever the SciPy and CasADi paths exchange vectors.
3. Replace `system_moi * accel * 0.1` with a declared per-joint effective inertia table (new field on
   `GolferModel` or a module constant with a comment naming its source); delete the unexplained `0.1`.
4. In `vector_to_trajectory` replace `impact_idx = np.argmax(speed)` (`_swing_kinematics.py:96`) with the
   declared impact node (last node), so the objective is differentiable and cannot be raised by a
   single-interval jump elsewhere in the swing.
5. Add a mesh-convergence guard: after solving at `n_nodes`, re-evaluate the interpolated solution at
   `2*n_nodes − 1`; if impact speed changes by more than 5 %, set `success=False` with message
   `"not mesh converged"`.
6. Change the module docstring line 8 to "kinematic waypoint optimisation with a lumped-inertia torque
   surrogate"; do not use "forward dynamics" or "optimal" without the guard of step 5.
7. Do not loosen torque limits or tolerances to keep existing tests green; update expected values instead.

## Tests to Add

`tests/unit/optimization/test_swing_optimizer_consistency.py`:

- `test_reported_velocity_is_derivative_of_angle`: after `optimize()`, `np.gradient(angle, dt)` equals the
  reported velocity for every joint, `atol=1e-12`.
- `test_torque_limit_binds_speed`: with all torque limits scaled by 1e-3 the optimal impact speed is below
  10 % of the unscaled optimum, or the solve reports `success is False` (infeasible), never the same speed.
- `test_mesh_convergence_or_failure`: `n_nodes` 16 and 32 give impact speeds within 5 %, or `success is False`.
- `test_zeroing_velocity_block_is_not_possible`: `vector_to_trajectory` rejects a vector of the old length.

## Acceptance Criteria

- [ ] No decision variable is a velocity that is unconstrained by the angles.
- [ ] Scaling torque limits by 1e-3 lowers the reported optimum by at least 90 %.
- [ ] Impact speed at 16 and 32 nodes agrees within 5 %, or the result is flagged not converged.
- [ ] The factor `0.1` no longer appears; every inertia used is named and sourced.

## Size and Dependencies

M (about 250 lines including tests). Independent of the other findings. The CasADi warm-start adapter
(step 2) must land in the same PR.

## Reproduction Scripts

- [`run.sh.txt`](../evidence/UD-J/run.sh.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
