# UD-C-06: Make MyoSuite ZTCF/Drift Remove Muscle Forces, Not Only `ctrl`

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-06`                                                              |
| Severity                 | Medium                                                                 |
| Category                 | scientific-accuracy                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Confirmed by independent verifier                                      |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Physics                                                                |
| Suggested Labels         | `physics`, `needs-triage`                                              |
| Size                     | S                                                                      |
| Suggested Assignee       | Owner decision first, then low-level agent                             |
| Wave                     | 2                                                                      |
| Depends On               | None                                                                   |
| Related                  | None                                                                   |
| Shares Files With        | None                                                                   |
| Owner Decision Needed    | Yes — see Fix Specification                                            |
| Prior Coverage           | referenced in code as issue #16729 (fixed for MuJoCo engine only)      |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Ran the real repo engine on MyoSuite 2.8.6 `myoElbowPose1D6MRandom-v0` (mujoco 3.3.0). `compute_ztcf` and `compute_drift_acceleration` both returned 30.53, identical to the observed acceleration, while the actuation-disabled value is -15.08. Muscle force is therefore fully retained in the drift term. **Severity lowered to Medium:** 2.8.6 needs a mujoco below the repo's `>=3.6.0` pin. With MyoSuite 2.12.2, which fits the pin, the engine fails to load (`Could not extract underlying MuJoCo sim object`), so this wrong value cannot appear in a supported install until loading is repaired. Fix it together with that loader. ADR-0062 already lists MyoSuite v2 certification as unsupported for this reason, but `compute_ztcf` itself gives no warning.

## Locations

- `src/engines/physics_engines/myosuite/python/_drift_control.py` (lines 36-52, 80)

## Problem

`compute_ztcf` and `compute_drift_acceleration` set `data.ctrl[:] = 0` and call forward. Muscle force
depends on the activation state `data.act`, not on `ctrl` (which only drives `act_dot`), so the
"zero-torque" acceleration still contains the full muscle forces and equals the observed acceleration.
SPEC §4 requires the applied torque to be zero in ZTCF.

## Evidence

`_drift_control.py:80`: `self.sim.data.ctrl[:] = 0.0` followed by `self.sim.forward()`.
`../evidence/UD-C/r06_myosuite.py.txt`:

```
observed qacc (act=[0.8,0.3]): [  321.76327643 -1323.92777122]
repo compute_ztcf (ctrl=0)  : [  321.76327643 -1323.92777122]
actuation disabled          : [-15.5619187   42.48254994]
```

## Why It Is Wrong

MuJoCo muscle dynamics: `force = gain(L, V)·act + bias(L, V)`; `ctrl` enters only through
`act_dot = (ctrl − act)/τ(ctrl, act)`. The MuJoCo-engine sibling already handles the analogous servo
case with `actuation_disabled` (`src/shared/python/engine_core/mujoco_compat.py`), per #16729.
Refutation attempt: verified that the difference is not passive fibre force — the actuation-disabled
solve differs from the repo value by the entire muscle contribution.

## Impact

For every muscle-actuated MyoSuite model, drift ≡ observed and the implied control component is ≡ 0, the
opposite of the intended decomposition. `compute_control_acceleration(tau)` additionally uses the
unconstrained `M⁻¹τ`, ignoring equality constraints present in MyoSuite models.

## Fix Specification

1. In `compute_ztcf`, `compute_drift_acceleration` and `compute_zvbl`, evaluate on a **copy** of the data
   with the actuation disable flag set (`mjDSBL_ACTUATION`), reusing `mujoco_compat.actuation_disabled`;
   restore nothing on the live data.
2. Decide and document how passive muscle force (the `bias` term at `act = 0`) is classified. Recommended:
   passive fibre force belongs to the plant (drift); implement by forward-solving with `act = 0`,
   `ctrl = 0` for a second, explicitly named variant (`compute_ztcf_passive_muscle`) and state in the
   docstring which one `compute_ztcf` is.
3. Add a capability flag so callers can tell that MyoSuite's ZTCF follows the "actuation disabled" definition.

## Tests to Add

- `tests/unit/engines/myosuite/test_myosuite_physics_engine.py::test_ztcf_excludes_muscle_force` —
  two-muscle fixture with `act=[0.8,0.3]`; assert `ztcf != observed` and equals the actuation-disabled oracle.
- `::test_ztcf_does_not_mutate_live_state` — `qpos/qvel/act/ctrl/time` unchanged.

## Acceptance Criteria

- [ ] ZTCF on an activated muscle model equals the actuation-disabled `mj_forward` acceleration (1e-9).
- [ ] Docstring states the treatment of passive muscle force.

## Size and Dependencies

S–M. Owner decision needed on passive-force classification (see Open Questions).

## Reproduction Scripts

- [`r06_myosuite.py.txt`](../evidence/UD-C/r06_myosuite.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
