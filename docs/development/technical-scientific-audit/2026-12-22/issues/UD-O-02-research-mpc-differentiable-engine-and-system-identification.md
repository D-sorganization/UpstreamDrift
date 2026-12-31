# UD-O-02: Research MPC, Differentiable Engine and System Identification Must Set Engine State Through the Real API

| Field                    | Value                                                                                        |
| ------------------------ | -------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-O-02`                                                                                    |
| Severity                 | Medium                                                                                       |
| Category                 | implementation-bug                                                                           |
| Auditor Confidence       | Confirmed-Reproduced                                                                         |
| Independent Verification | Confirmed by independent verifier                                                            |
| Domain                   | [UD-O](../domains/UD-O.md) — Robotics, Control, Learning, Neural Motion and Research Modules |
| Suggested Issue Template | Bug                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                        |
| Size                     | M                                                                                            |
| Suggested Assignee       | Low-level agent                                                                              |
| Wave                     | 2                                                                                            |
| Depends On               | None                                                                                         |
| Related                  | `UD-O-01`                                                                                    |
| Shares Files With        | `UD-O-01`, `UD-O-07`, `UD-R-16`                                                              |
| Owner Decision Needed    | No                                                                                           |
| Prior Coverage           | none                                                                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                               |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Ran the repository's real MuJoCo engine with a two-hinge pendulum. `_dynamics([1,0,0,0], 0)` returned `[0,0,0,0]`, so the requested state was ignored. `DifferentiableEngine` and `SystemIdentifier` rollouts also started from the engine's own state, and the pendulum engine behaved the same way. Only `mock_engine.py` defines the two setters. **Correction:** the dimension claim is too broad. `src/engines/protocols.py:26-27` declares `n_q`/`n_v` and the MuJoCo engine exposes them, so the controller sizes itself correctly there (4 states, 2 controls); the 14/7 default applies to engines without those attributes, such as the pendulum. Lowered to Medium: no application or API route reaches this code. Its users are documentation, the option 4 bridge runbook and tests.

## Locations

- `docs/agents/shared-infrastructure.md`
- `src/engines/physics_engines/drake/python/drake_physics_engine.py` (lines 281)
- `src/engines/physics_engines/jaxsim/jaxsim_backend.py` (lines 133)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py` (lines 297)
- `src/engines/physics_engines/myosuite/python/_simulation_core.py` (lines 86)
- `src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py` (lines 396)
- `src/learning/sim2real/system_identification.py`
- `src/research/mpc/controller.py` (lines 196-207, 273-276)
- `src/shared/python/engine_core/mock_engine.py` (lines 135)

## Problem

These modules reset the simulator with `set_joint_positions` / `set_joint_velocities`, guarded by `hasattr`.
In this repository only `MockPhysicsEngine` defines those methods; the MuJoCo, Drake, Pinocchio, MyoSuite,
OpenSim and JaxSim engines expose `set_state(q, v)`, and `PhysicsEngineProtocol` declares neither setter nor
`n_q`/`n_v`. On a real engine the guards silently skip the reset, so "simulate from state x" actually
continues from whatever state the engine was left in; the state dimension silently defaults to 14/7 (MPC) or
7 (differentiable engine).

## Evidence

`src/research/mpc/controller.py:273-276` and `:198-201`:

```python
        if hasattr(self.model, "set_joint_positions"):
            self.model.set_joint_positions(q)
        if hasattr(self.model, "set_joint_velocities"):
            self.model.set_joint_velocities(v)
```

```python
        if hasattr(model, "n_q"):
            self._n_x = model.n_q * 2  # pos + vel
        else:
            self._n_x = 14  # Default 7-DOF arm
```

`grep -rn "def set_joint_positions\|def set_joint_velocities" src` → only
`src/shared/python/engine_core/mock_engine.py:135,138`; `def set_state` is defined by
`pinocchio_physics_engine.py:396`, `drake_physics_engine.py:281`, `mujoco_humanoid_golf/physics_engine.py:297`,
`myosuite/python/_simulation_core.py:86`, `jaxsim_backend.py:133`.

Reproduction `../evidence/UD-O/setter_repro.py.txt` (2-DoF unit-mass double integrator exposing `set_state`,
`get_joint_positions/velocities`, `set_joint_torques`, `step`):

```
state/control dimensions assumed by the controller for a 2-DoF model: 14 7
f(x,u) first call : [0.01 0.01 0.1  0.1 ]
f(x,u) second call: [0.03 0.03 0.2  0.2 ]  (same x and u; a state-transition function must return the same value)
```

With `x = [1, 2, 0, 0]` the correct answer is `[1.01, 2.01, 0.1, 0.1]`; the supplied state was ignored.

## Why It Is Wrong

iLQR, finite-difference gradients and trajectory-matching identification all assume a deterministic map
`x⁺ = f(x, u)`. If the state is not set, the "Jacobians" are differences between unrelated rollouts and the
identification residual compares measurements with a simulation that started somewhere else and carries state
from the previous parameter probe.

## Impact

`ModelPredictiveController`, `DifferentiableEngine` (trajectory optimisation, gradients, randomized smoothing)
and `SystemIdentifier.identify_from_trajectories` produce meaningless numbers on every production engine while
their unit tests (which use the mock engine) pass. `HumanoidWalkEnv` reset randomisation is likewise a no-op.

## Fix Specification

1. Create `src/shared/python/engine_core/state_access.py` with
   `set_engine_state(engine, q, v) -> None` (try `engine.set_state(q, v)`; else both
   `set_joint_positions`/`set_joint_velocities`; else raise
   `StateError("engine cannot be reset to a given state")` from `core.contracts.exceptions`),
   `get_engine_state(engine) -> (q, v)` and `engine_dimensions(engine) -> (n_q, n_v)` (attributes `n_q/n_v`
   or `nq/nv`, else lengths of `get_joint_positions()/get_joint_velocities()`; never a default constant).
2. Replace the `hasattr` blocks in the four listed files with these helpers. Remove the fall-backs
   `q_next = q + v * self.dt`, `v_next = v` (`controller.py:286-294`) and the `np.zeros` state fall-backs in
   `system_identification.py`; a missing getter must raise.
3. MPC state for `n_q ≠ n_v` models: store `x = [q (n_q), v (n_v)]`, set `_n_x = n_q + n_v`, and document that
   the Euclidean iLQR is valid only for `n_q == n_v`; raise `ValueError` otherwise (manifold support is out of
   scope).
4. Save and restore the engine state around `_dynamics`/`_dynamics_linearize`/`simulate_trajectory` so that a
   planning call does not move the live simulation (`get_engine_state` before, `set_engine_state` after).
5. Add the new module to `docs/agents/shared-infrastructure.md` (AGENTS.md rule).

## Tests to Add

`tests/research/test_engine_state_contract.py` with a `RealApiEngine` stub (as in `setter_repro.py`):

- `test_mpc_dynamics_is_a_function`: two calls with the same `(x, u)` return identical arrays equal to the
  closed form `[q + dt·(v + dt·u), v + dt·u]`.
- `test_dimensions_inferred_not_defaulted`: `_n_x == 4`, `_n_u == 2`.
- `test_engine_without_any_state_setter_raises_state_error`.
- `test_planning_does_not_move_live_engine`: engine state before and after `solve()` identical.
- The same three checks for `DifferentiableEngine.simulate_trajectory` and
  `SystemIdentifier._simulate_trajectory`.

## Acceptance Criteria

- [ ] `grep -rn 'hasattr(.*"set_joint_positions")' src/research src/learning` returns nothing.
- [ ] `setter_repro.py` prints dimensions `4 2` and identical first/second calls.
- [ ] Mock-engine tests still pass.

## Size and Dependencies

M. Independent; do before relying on any UD-O-01 result with a real engine.

## Reproduction Scripts

- [`setter_repro.py.txt`](../evidence/UD-O/setter_repro.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
