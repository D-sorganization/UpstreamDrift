# UD-C-16: Stop Analysis Methods From Mutating the Live Simulation State

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-16`                                                              |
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
| Depends On               | `UD-C-01`                                                              |
| Related                  | None                                                                   |
| Shares Files With        | `UD-C-05`, `UD-C-10`, `UD-C-15`, `UD-C-21`, `UD-C-22`                  |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Locations

- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_id_solver_mixin.py` (lines 332-333)
- `src/engines/physics_engines/myosuite/python/muscle_analysis.py` (lines 288-316)

## Problem

Several "read-only" analysis calls write into the shared, live `MjData` and do not restore it:
`compute_end_effector_forces` and `validate_solution` overwrite `self.data.qpos` and run `mj_forward`;
MyoSuite `compute_moment_arms` perturbs live `qpos` and, on exception, never restores it (the restore is
inside the `try`, not in a `finally`). (`BiomechanicalAnalyzer.compute_counterfactuals` also writes live
`qvel`/`qacc` but does restore them in a `finally` — `biomechanics.py:184-212` — so it is not counted here.)

## Evidence

`_id_solver_mixin.py:332-333`: `self.data.qpos[:] = qpos` / `mujoco.mj_forward(self.model, self.data)`.
`../evidence/UD-C/r03_batch.py.txt` Q: live `data.qpos` before the call `[0.1 0.2]`, after `[0.4 -0.7]`.

## Why It Is Wrong

The class already owns a private `_perturb_data` "(Thread-Safe: use private data)" (`_id_core.py:102`);
mixing the two silently teleports a running simulation when an analysis is requested mid-run (the GUI
calls analyses between steps). Refutation attempt: looked for a save/restore around these calls — none.

## Impact

Calling an analysis from the GUI/API during a simulation changes the subsequent trajectory; recorded
frames after the call belong to a different state.

## Fix Specification

Route every evaluation through scratch data (`self._perturb_data` or `copy_mjdata_state` from
`mujoco_compat`); where the live data must be touched, wrap in a context manager that snapshots
`qpos, qvel, act, ctrl, qacc_warmstart, time` with `mj_getState`/`mj_setState` and restores in `finally`.
Add one reusable helper and use it in all three places.

## Tests to Add

- A parametrised `test_analysis_calls_do_not_mutate_live_state` over the three methods comparing the full
  `mj_getState(mjSTATE_FULLPHYSICS)` vector before and after.

## Acceptance Criteria

- [ ] Full-physics state vector is bit-identical before/after each analysis call, including on exception.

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
