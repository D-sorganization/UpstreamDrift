# UD-C-17: `compute_mass_matrix` / `get_full_state` Return a Stale Mass Matrix

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-17`                                                              |
| Severity                 | Medium                                                                 |
| Category                 | implementation-bug                                                     |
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
| Shares Files With        | `UD-C-02`, `UD-C-23`, `UD-C-24`                                        |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Locations

- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py` (lines 594-596, 610-611)

## Problem

Both methods try to refresh the inertia with `mujoco.mj_makeInertia`, guarded by `hasattr`. That function
does not exist in the MuJoCo Python bindings, so the guard is always false and the matrix is assembled
from whatever `qM` the last forward/step left behind. After `data.qpos` is changed without a forward
pass, the returned `M` belongs to the old configuration.

## Evidence

`physics_engine.py:610-611`: `if hasattr(mujoco, "mj_makeInertia"):` / `mujoco.mj_makeInertia(self.model, self.data)`.
`../evidence/UD-C/r03_batch.py.txt` N: after writing a new `qpos` without `mj_forward`, `compute_mass_matrix()` equals
`M(q_old)`; `max |stale − true|` = 0.4646 kg·m². On mujoco 4.2.0 `hasattr(mujoco, "mj_makeInertia")` is `False`.

## Why It Is Wrong

The composite-inertia stage is `mj_crb` (after `mj_kinematics` + `mj_comPos`); `mj_fullM` only unpacks
`qM`. Refutation attempt: `set_state` in the engine does call forward, so the defect appears only when
callers write `data.qpos` directly or call `set_model_data`; several analysis modules in this slice do
exactly that on shared data (UD-C-16).

## Impact

`M`-dependent results (induced accelerations, effective mass, control component) computed right after
a direct state write are evaluated with the wrong inertia.

## Fix Specification

Replace the dead guard by an explicit refresh on scratch data: `mj_kinematics`, `mj_comPos`, `mj_crb`
(or `mj_forward` if cost is acceptable), then `full_mass_matrix`. Alternatively document and enforce
(DbC precondition + dirty flag set by every state writer) that kinematics are current.

## Tests to Add

- `test_physics_equivalence_15259.py::test_mass_matrix_fresh_after_direct_qpos_write`.

## Acceptance Criteria

- [ ] `compute_mass_matrix()` equals `M(q_current)` to 1e-12 after a direct `qpos` write.
- [ ] No `hasattr(mujoco, "mj_makeInertia")` remains.

## Size and Dependencies

S.

## Reproduction Scripts

- [`r03_batch.py.txt`](../evidence/UD-C/r03_batch.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
