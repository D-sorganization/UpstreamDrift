# UD-C-03: Correct Golf-Model Actuator Limits (`gear × ctrlrange` Is 10–19.5 kN·m)

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-03`                                                              |
| Severity                 | High                                                                   |
| Category                 | scientific-accuracy                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Confirmed by independent verifier                                      |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Physics                                                                |
| Suggested Labels         | `physics`, `needs-triage`                                              |
| Size                     | M                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 1                                                                      |
| Depends On               | None                                                                   |
| Related                  | `UD-C-02`                                                              |
| Shares Files With        | `UD-C-19`                                                              |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Compiled on mujoco 3.6.0: maximum gear × ctrlrange is 10,000 (upper body), 12,000 (full body) and 19,500 N·m (advanced), with no force limits, against 200 for the canonical model. **No scaling layer was found.** The GUI path writes the control vector straight to `ctrl`: a constant of 100, labelled Nm, on the full-body spine produced 12,000 N·m. The scripted swing source only picks a fraction of ctrlrange, and reaching 35 to 50 m/s took 484 to 1,094 N·m at the spine. **Omitted location:** the GUI and CLI load a second copy of these models in `mujoco_humanoid_golf/models_swing.py` and `models_advanced.py`, so both copies need the fix. **Consequence of the fix:** with gear set to 1 (the documented limits), the scripted upper-body swing reached only 18.8 m/s at full scale, so its speed calibration must be redone.

## Locations

- `src/engines/physics_engines/mujoco/_golf_swing_advanced_xml.py` (lines 405-422)
- `src/engines/physics_engines/mujoco/_golf_swing_full_body_xml.py` (lines 253-266, 263-266)
- `src/engines/physics_engines/mujoco/_golf_swing_upper_body_xml.py` (lines 190-214)
- `src/engines/physics_engines/mujoco/docs/GOLF_SWING_MODELS.md` (lines 122, 122-131)

## Problem

Each `<motor>` carries both a gear (15–150) and a `ctrlrange` whose magnitude equals the torque limit the
documentation states in N·m. The physical torque limit is the product, e.g. 100 × 100 = 10 000 N·m for
spine rotation, two orders of magnitude above human joint strength and above what the docs state.

## Evidence

`_golf_swing_full_body_xml.py:263-266`:

```xml
    <motor name="spine_bend_motor" joint="spine_bend" gear="120"
           ctrllimited="true" ctrlrange="-100 100"/>
    <motor name="spine_rotation_motor" joint="spine_rotation" gear="120"
           ctrllimited="true" ctrlrange="-100 100"/>
```

`docs/GOLF_SWING_MODELS.md:122`: `1. Spine rotation motor (100 Nm max)`; `:187`: `2. Left knee motor (120 Nm max)`
(XML: `left_knee_motor … gear="80"` / `ctrlrange="-120 120"` → 9 600 N·m).
`../evidence/UD-C/r04_models.py.txt` (max `|gear|·|ctrlrange|` per model): ADVANCED `spine_sagittal` 19 500, knees 18 000,
`spine_lateral` 16 800 N·m; FULL_BODY spine 12 000, knees 9 600 N·m; UPPER_BODY spine rotation 10 000,
shoulders 4 000 N·m. By contrast `CANONICAL_GOLF_HUMANOID_XML` (no gear, `ctrlrange="-200 200"`) tops out at 200 N·m.

## Why It Is Wrong

For a MuJoCo `motor`, force = `gear · ctrl`. Maximal voluntary single-joint torques in adults are of
order 10² N·m (knee extension is commonly reported at roughly 200–300 N·m in dynamometry studies);
10–19.5 kN·m is not physiological, and it contradicts the repository's own documented limits. (The
advanced model's worst case is `spine_sagittal`: `gear="150"`, `ctrlrange="-130 130"`,
`_golf_swing_advanced_xml.py:422-423`.) Refutation attempt: looked for a force clamp that would bound
the product — `grep -c "forcerange|actuatorfrcrange|forcelimited"` returns 0 for all four
`_golf_swing_*_xml.py` files.

## Impact

Any optimizer, controller or user slider that saturates `ctrl` drives the model with super-human
torque; "physiological limit" conclusions drawn from saturation are meaningless; combined with UD-C-02
the UI shows `ctrl` (≤ 150) as if it were the torque, hiding the problem.

## Fix Specification

1. Decide one convention and apply to all three models: **(preferred)** `gear="1"` with `ctrlrange` equal
   to the documented N·m limit, matching `CANONICAL_GOLF_HUMANOID_XML`; or keep gear and set
   `ctrlrange="-1 1"` with `gear` = limit in N·m.
2. Source each limit from a cited strength dataset and record the citation next to the actuator block
   and in `GOLF_SWING_MODELS.md`; where no citation exists, mark the value `provisional`.
3. Rescale any stored control trajectories/keyframes/tests that assumed the old product.
4. Add a model-contract test (below) so the product cannot drift again.

## Tests to Add

- `tests/unit/engines/mujoco/test_models.py::test_actuator_torque_limits_are_physiological` — for each
  shipped humanoid MJCF, compile and assert `max(|gear[:,0]| * |ctrlrange|) <= 500` N·m (bound configurable
  per joint from a table in the test).
- `::test_documented_limits_match_model` — parse the "(N Nm max)" lines from `GOLF_SWING_MODELS.md` and
  compare to the compiled product.

## Acceptance Criteria

- [ ] No shipped humanoid model has a joint actuator limit above the tabulated physiological bound.
- [ ] Documentation limits equal compiled limits.

## Size and Dependencies

M (re-tuning controllers/examples). Do together with UD-C-02.

## Reproduction Scripts

- [`r04_models.py.txt`](../evidence/UD-C/r04_models.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
