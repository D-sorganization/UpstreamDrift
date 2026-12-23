# UD-C-07: Stop Presenting Placeholder Stick Figures as Validated MyoSuite Musculoskeletal Models

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-07`                                                              |
| Severity                 | High                                                                   |
| Category                 | docs-vs-code                                                           |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Confirmed by independent verifier                                      |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Bug                                                                    |
| Suggested Labels         | `bug`, `needs-triage`                                                  |
| Size                     | S                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 1                                                                      |
| Depends On               | None                                                                   |
| Related                  | None                                                                   |
| Shares Files With        | `UD-C-24`                                                              |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Compiled on mujoco 3.6.0 and 3.17.0: `myobody.xml` nv 11, nu 5; `myoupperbody.xml` nv 10, nu 4; `myoarm_simple.xml` nv 4, nu 4. All have zero tendons and zero muscle actuators. By reading, the GUI lists the first as "Musculoskeletal: Myobody (290 DOF)" and describes it as a "Complete musculoskeletal model"; the CLI loads it with no flag. **Impact correction:** there are not 285 dead controls. On load, `physics_tab` cuts the label list to `nu`, so the user sees five torque motors labelled Muscle 1 to 5, which hides the mismatch. **Omitted locations:** `mujoco/README.md` (lines 9 and 24-28) calls the models physiologically realistic, and `models_club_generation.py` repeats the 290-actuator comment. The scene does contain a coloured `placeholder_info` box, but no text warning was found in the GUI or docs.

## Locations

- `src/engines/physics_engines/mujoco/docs/MUSCULOSKELETAL_MODELS.md` (lines 5)
- `src/engines/physics_engines/mujoco/golf_swing_models_xml.py` (lines 17-26)
- `src/engines/physics_engines/mujoco/myo_sim/arm/myoarm_simple.xml`
- `src/engines/physics_engines/mujoco/myo_sim/body/myobody.xml` (lines 2, 2-3)
- `src/engines/physics_engines/mujoco/myo_sim/body/myoupperbody.xml`
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/cli_runner.py` (lines 42-44)
- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/gui/tabs/physics_tab.py` (lines 199-236, 230-232)

## Problem

The vendored `myo_sim` MJCF files are hand-written placeholders (a pelvis box, a torso capsule, two arm
and two leg capsules, 4–5 torque motors, no tendons, no muscles). The GUI registers them as `myobody`
with 290 actuator labels "Muscle 1…290" and `myoupperbody` with 20 named muscle labels; the docs describe
them as complete MyoSuite models whose moment arms match OpenSim within 2–5 %.

## Evidence

`myobody.xml:2`: `<mujoco model="myobody_placeholder">`; `:3`: `gravity="0 0 -9.81"`.
`physics_tab.py:230-232`: `"name": "myobody",` / `"xml_path": MYOBODY_PATH,` /
`"actuators": [f"Muscle {i + 1}" for i in range(290)],`
`MUSCULOSKELETAL_MODELS.md:5`: "…now includes complete human musculoskeletal models from the MyoSuite
framework. These models provide physiologically realistic muscle-tendon units…"; `:69`: "**Actuators:**
290 muscle-tendon units"; `:146`: "**Accuracy:** Kinematics and muscle moment arms match OpenSim within 2-5%".
`../evidence/UD-C/r04_models.py.txt` compile results: `myobody.xml` nq 12, nv 11, **nu 5**, 53 kg; `myoupperbody.xml` nv 10,
**nu 4**, 39 kg; `myoarm_simple.xml` nv 4, nu 4, 12 kg; all actuators are motors (no `mjDYN_MUSCLE`).

## Why It Is Wrong

Results produced by a 5-motor stick figure are labelled, in the UI and docs, as coming from a 52-DOF,
290-muscle validated model (brief rubric: "fabricated/synthetic data presented as measured/computed").
Refutation attempt: checked whether the code path warns — `myosuite/python/golfer_scene.py:124-126,614`
does flag `is_placeholder` and logs a warning for its own scene loader, but the MuJoCo GUI tab and CLI
runner load the same files with no such flag, and the docs never mention placeholders (grep for
"placeholder" in `MUSCULOSKELETAL_MODELS.md` and `mujoco/README.md` returned nothing).

## Impact

A user selecting "Musculoskeletal: Full body (52 DOF, 290 muscles)" gets a different model with a
different gravity constant (9.81 vs 9.80665 elsewhere), and 285 of the 290 listed "muscle" controls
address no actuator.

## Fix Specification

1. In `physics_tab.py` and `cli_runner.py`, detect placeholders (model name ends with `_placeholder`, or
   `nu` ≠ expected count, or no actuator with `dyntype == mjDYN_MUSCLE`) and either refuse to list the
   entry or label it "PLACEHOLDER — not MyoSuite" in the name and status bar; build the actuator label
   list from the compiled model, never from a hard-coded 290.
2. Rewrite `MUSCULOSKELETAL_MODELS.md` and the comments at `golf_swing_models_xml.py:17-26` to state that
   the vendored files are placeholders, how to fetch the real `myo_sim` assets at the pinned SHA, and
   remove the "2–5 %" accuracy statement unless a test in this repository reproduces it.
3. Reuse `GolferScene.is_placeholder` logic in one shared helper so both engines agree.
4. Align placeholder gravity with `GRAVITY_M_S2`.

## Tests to Add

- `tests/unit/engines/mujoco/test_models.py::test_musculoskeletal_entries_have_muscles_or_are_labelled` —
  every config whose name/description claims muscles must compile with ≥ 1 muscle actuator or carry a
  `placeholder=True` flag surfaced in its display name.
- `::test_gui_actuator_labels_match_compiled_nu` — `len(config["actuators"]) == model.nu`.

## Acceptance Criteria

- [ ] No UI entry or doc describes a placeholder as a muscle model.
- [ ] Actuator label count equals `model.nu` for every registered model.

## Size and Dependencies

S (labelling/docs) — independent of obtaining the real assets.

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
