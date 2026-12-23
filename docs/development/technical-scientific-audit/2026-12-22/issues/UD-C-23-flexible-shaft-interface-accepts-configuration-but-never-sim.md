# UD-C-23: Flexible-Shaft Interface Accepts Configuration but Never Simulates It

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-23`                                                              |
| Severity                 | Medium                                                                 |
| Category                 | docs-vs-code                                                           |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Not independently re-verified                                          |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Bug                                                                    |
| Suggested Labels         | `bug`, `needs-triage`                                                  |
| Size                     | S                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 2                                                                      |
| Depends On               | None                                                                   |
| Related                  | None                                                                   |
| Shares Files With        | `UD-C-02`, `UD-C-17`, `UD-C-24`                                        |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Locations

- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py` (lines 1037-1094, 1081-1084)

## Problem

`set_shaft_properties` computes modal frequencies/shapes, initialises a modal state to zeros, logs
"Configured flexible shaft" and returns `True`. Nothing ever integrates or excites that modal state
(the only references to `_shaft_modal_state` are its initialisation and its read in `get_shaft_state`),
and the MuJoCo model is not changed. `get_shaft_state` therefore always returns zero deflection,
rotation and velocity.

## Evidence

`physics_engine.py:1081-1084`: `self._shaft_modal_state = {` `"amplitudes": np.zeros(n_modes),`
`"velocities": np.zeros(n_modes),` `}`.
`../evidence/UD-C/r07_shaft.py.txt` (single link driven with 40 N·m from 8 rad/s for 200 steps):
`set_shaft_properties -> True | after 200 driven steps: max|deflection| = 0.0  modal_amplitudes = [0. 0. 0.]`.

## Why It Is Wrong

The method docstring says "Configure flexible shaft properties (Guideline B5). Uses modal
representation with first 3 bending modes"; a caller reasonably concludes shaft flexibility is being
simulated. Zero deflection is returned as data (rubric: synthetic values presented as computed).
Refutation attempt: grepped the file for any writer of `_shaft_modal_state` other than the initialiser — none.

## Impact

Any shaft-deflection/"kick" result from the MuJoCo engine is identically zero while the engine reports
the capability as configured.

## Fix Specification

Choose one: (a) implement the modal ODE `q̈_i + 2ζ_iω_i q̇_i + ω_i² q_i = −Γ_i·a_base(t)` driven by the
grip-frame acceleration each `step()` (semi-implicit integration at the simulation `dt`, with a
stability check `ω_max·dt < 2`), validated against a cantilever analytic case; or (b) make
`set_shaft_properties` return `False`/raise capability-unsupported and `get_shaft_state` return `None`,
and set the engine capability for flexible shafts to unsupported. Do not ship the in-between state.

## Tests to Add

- (a) `test_flexible_shaft_modal_response_matches_cantilever_step_response`; (b)
  `test_flexible_shaft_reports_unsupported`.

## Acceptance Criteria

- [ ] Either a driven shaft shows non-zero, analytically verified deflection, or the API reports unsupported.

## Size and Dependencies

S for (b); L for (a).

## Reproduction Scripts

- [`r07_shaft.py.txt`](../evidence/UD-C/r07_shaft.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
