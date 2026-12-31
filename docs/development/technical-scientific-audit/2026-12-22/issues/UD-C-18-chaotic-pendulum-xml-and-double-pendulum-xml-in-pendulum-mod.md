# UD-C-18: `CHAOTIC_PENDULUM_XML` and `DOUBLE_PENDULUM_XML` in `pendulum_models_xml.py` Do Not Compile

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-18`                                                              |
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
| Shares Files With        | `UD-A-10`, `UD-C-24`                                                   |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Locations

- `src/engines/physics_engines/mujoco/head_models.py` (lines 26)
- `src/engines/physics_engines/mujoco/pendulum_models_xml.py` (lines 25, 8-13)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/models_pendulum.py` (lines 14-19)
- `src/shared/python/core/physics_constants.py`

## Problem

The module interpolates the `PhysicalConstant` object `GRAVITY_M_S2` directly into the MJCF f-string.
`PhysicalConstant` defines `__repr__`, and a bare `{...}` in an f-string uses it, so the `gravity`
attribute becomes `0 0 -PhysicalConstant(9.807, unit='m/s^2')`. The module converts the ball mass,
radius and timestep to `float` first but not gravity. A second copy of both models in
`models_pendulum.py` does convert and compiles, so the two definitions of "the same" model have diverged.

## Evidence

`pendulum_models_xml.py:25`: `<option timestep="{_TIME_STEP}" gravity="0 0 -{GRAVITY_M_S2}" integrator="RK4"/>`;
`:94`: `<option timestep="0.001" gravity="0 0 -{GRAVITY_M_S2}" integrator="RK4"/>`.
`../evidence/UD-C/r08_pendulum_xml.py.txt` (mujoco 4.2.0), option line and compile result per string:

```
CHAOTIC_PENDULUM_XML -> <option timestep="0.001" gravity="0 0 -PhysicalConstant(9.807, unit='m/s^2')" integrator="RK4"/>
   FAIL: XML Error: bad format in attribute 'gravity'
DOUBLE_PENDULUM_XML -> <option timestep="0.001" gravity="0 0 -PhysicalConstant(9.807, unit='m/s^2')" integrator="RK4"/>
   FAIL: XML Error: bad format in attribute 'gravity'
TRIPLE_PENDULUM_XML -> <option timestep="0.001" gravity="0 0 -9.80665" integrator="RK4"/>
   compiles
```

The five strings defined in `models_pendulum.py` all compile.

## Why It Is Wrong

MJCF `gravity` must be three reals. Refutation attempt: checked whether anything imports the broken
names — the GUI and CLI import the working copies via `.models`; `head_models.py:26` re-exports from the
broken module, and `step_convergence.py:207` imports only `TRIPLE_PENDULUM_XML` (which works).

## Impact

Two public model constants raise on compile; the duplication hides it because the default UI path uses
the other copy. The repr also rounds g to 9.807 in any log or label that prints it.

## Fix Specification

1. In `pendulum_models_xml.py`, add `_GRAVITY = float(GRAVITY_M_S2)` next to the other conversions and use
   `{_GRAVITY!r}` (full precision) in both strings.
2. Delete the duplicate definitions from `models_pendulum.py` and re-export the single source (or the
   reverse); keep one definition per model.
3. Give `PhysicalConstant` a `__format__`/`__str__` that renders the bare number so this class of bug
   cannot recur (owner: `src/shared/python/core/physics_constants.py`, outside this slice).

## Tests to Add

- `tests/unit/engines/mujoco/test_models.py::test_every_exported_mjcf_string_compiles` — iterate over all
  module-level `str` attributes containing `<mujoco` in `pendulum_models_xml`, `head_models`,
  `golf_swing_models_xml`, `models_pendulum`; compile each.
- `::test_no_object_repr_in_mjcf` — assert `"PhysicalConstant("` not in any exported string.

## Acceptance Criteria

- [ ] All exported MJCF strings compile; exactly one definition of each pendulum model exists.

## Size and Dependencies

S.

## Reproduction Scripts

- [`r08_pendulum_xml.py.txt`](../evidence/UD-C/r08_pendulum_xml.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
