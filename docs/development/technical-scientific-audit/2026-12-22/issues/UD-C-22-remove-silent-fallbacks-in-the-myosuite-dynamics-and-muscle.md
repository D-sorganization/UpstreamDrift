# UD-C-22: Remove Silent Fallbacks in the MyoSuite Dynamics and Muscle Interfaces

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-22`                                                              |
| Severity                 | Medium                                                                 |
| Category                 | implementation-bug                                                     |
| Auditor Confidence       | Confirmed-By-Reading                                                   |
| Independent Verification | Not independently re-verified                                          |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Bug                                                                    |
| Suggested Labels         | `bug`, `needs-triage`                                                  |
| Size                     | S                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 2                                                                      |
| Depends On               | None                                                                   |
| Related                  | `UD-C-05`                                                              |
| Shares Files With        | `UD-C-05`, `UD-C-16`                                                   |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Locations

- `src/engines/physics_engines/myosuite/python/_dynamics.py` (lines 25-45, 43, 60-63)
- `src/engines/physics_engines/myosuite/python/muscle_analysis.py` (lines 106-135)

## Problem

Production code paths substitute fabricated values when something fails, with at most a log line:

- `compute_mass_matrix` returns the **identity matrix** on `TypeError`/`ValueError` (comment: mocked objects).
- `compute_gravity_forces` returns an **empty array** unconditionally.
- `compute_muscle_induced_accelerations` falls back to an identity mass matrix the same way.
- `_identify_muscle_actuators` treats **every actuator as a muscle** if `actuator_dyntype` is missing or raises.
- `get_muscle_activations` indexes `data.act[actuator_id]`; the activation address is
  `model.actuator_actadr[actuator_id]`, so mixed motor/muscle models read the wrong state, and when the
  index is out of range the code substitutes `ctrl` for activation.
- `compute_activation_power` labels `F·v + a²·|F·v|·0.25` as "metabolic activation cost"; the comment
  above it describes a different formula (`a²·F_max·v_max·α`).

## Evidence

`_dynamics.py:43`: `M = np.eye(nv)`; `_dynamics.py:60-63`: `def compute_gravity_forces` … `return np.array([])`.
`muscle_analysis.py:372-373`: `# Handle mocked objects - return identity matrix as fallback` / `M = np.eye(nv_int)`;
`:187`: `activations[idx] = self.data.act[actuator_id]`; `:412`: `activation_cost = (a**2) * abs(mechanical_power) * METABOLIC_ALPHA`.

## Why It Is Wrong

An identity mass matrix turns `M⁻¹τ` into `τ` (wrong units and magnitude) with no error. Test doubles
must not shape production control flow. MuJoCo stores activation states at `actuator_actadr`, not at the
actuator index. Refutation attempt: checked whether the postcondition `check_finite` would catch the
fallback — identity is finite, so it passes.

## Impact

A mis-typed or partially initialised `sim` yields plausible-looking induced accelerations and control
accelerations computed with `M = I`.

## Fix Specification

1. Delete both identity fallbacks; let the exception propagate (wrap in the repo's `StateError` with context).
   Fix the tests that relied on mocks to use a real small MJCF model.
2. Implement `compute_gravity_forces` (forward at `v = 0` on a data copy, return `qfrc_bias`) or raise
   `NotImplementedError`/capability-unsupported; never return an empty array.
3. Use `actuator_actadr`/`actuator_actnum` for activations; return `nan` (not `ctrl`) for actuators without
   an activation state; do not classify non-muscle actuators as muscles on error — raise.
4. Rename `compute_activation_power` output to what it is (`mechanical_power_w` plus a clearly labelled
   heuristic), or implement a cited metabolic model (e.g. Umberger 2003 / Bhargava 2004) with its parameters.

## Tests to Add

- `test_myosuite_physics_engine.py::test_mass_matrix_error_propagates` (no identity).
- `test_muscle_analysis.py::test_activation_uses_actadr_in_mixed_model` (motor first, muscle second).
- `::test_gravity_forces_match_bias_at_zero_velocity`.

## Acceptance Criteria

- [ ] `grep -n "np.eye(" myosuite/python/_dynamics.py myosuite/python/muscle_analysis.py` returns nothing.
- [ ] Mixed-actuator activation test passes.

## Size and Dependencies

S–M. With UD-C-05.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
