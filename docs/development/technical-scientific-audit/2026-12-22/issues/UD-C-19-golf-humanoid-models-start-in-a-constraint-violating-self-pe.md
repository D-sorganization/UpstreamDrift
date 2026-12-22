# UD-C-19: Golf Humanoid Models Start in a Constraint-Violating, Self-Penetrating Default Pose

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-19`                                                              |
| Severity                 | Medium                                                                 |
| Category                 | scientific-accuracy                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Not independently re-verified                                          |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Physics                                                                |
| Suggested Labels         | `physics`, `needs-triage`                                              |
| Size                     | M                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 2                                                                      |
| Depends On               | None                                                                   |
| Related                  | `UD-C-03`                                                              |
| Shares Files With        | `UD-C-03`                                                              |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | none                                                                   |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Locations

- `src/engines/physics_engines/mujoco/_golf_swing_advanced_xml.py` (lines 395-398)
- `src/engines/physics_engines/mujoco/_golf_swing_canonical_xml.py`
- `src/engines/physics_engines/mujoco/_golf_swing_full_body_xml.py` (lines 246-248)
- `src/engines/physics_engines/mujoco/_golf_swing_upper_body_xml.py`
- `src/engines/physics_engines/mujoco/docs/GOLF_SWING_MODELS.md`

## Problem

At `qpos0` each of the four golf humanoids (a) violates its own weld/connect equality constraints by
0.32–0.40 m, (b) has 6–22 active contacts with penetrations of 5–16 cm between non-adjacent body
segments (e.g. torso ↔ left forearm), and (c) therefore has `|qacc|` of order 10⁴ rad/s² with zero
control. None of the four files defines a keyframe, a contact `<exclude>`, or `contype/conaffinity`
filtering.

## Evidence

`../evidence/UD-C/r05_golf_models.py.txt` (after `mj_forward` at `qpos0`, `ctrl = 0`):

```
--- UPPER: ncon at qpos0 = 6
    dist=-0.1200  upper_torso[torso] <-> left_forearm[left_elbow]
    max |efc_pos| equality rows: 0.39999999999999997  max|qacc| at rest, ctrl=0: 12575.967848999253
--- FULL: ncon at qpos0 = 14
    dist=-0.0900  upper_torso_geom[upper_torso] <-> left_forearm[left_elbow]
    max |efc_pos| equality rows: 0.39999999999999997  max|qacc| at rest, ctrl=0: 10842.747377274138
--- ADVANCED: ncon at qpos0 = 20
    dist=-0.1601  thorax_geom[thorax] <-> left_humerus_geom[left_humerus]
    max |efc_pos| equality rows: 0.3168106524545987  max|qacc| at rest, ctrl=0: 7135.502446700812
--- CANONICAL: ncon at qpos0 = 22
    dist=-0.1250  pelvis_geom[pelvis] <-> lower_spine_geom[lower_spine]
    max |efc_pos| equality rows: 0.36  max|qacc| at rest, ctrl=0: 15375.719351504207
```

`grep -n "contype|conaffinity|<exclude|<contact|keyframe|<key "` over the four files returns nothing.
The upper-body ball also starts 1.3 mm inside the floor (`ball z0=0.0200 radius=0.02133`).

## Why It Is Wrong

A closed-chain model whose reference configuration does not satisfy its loop closure starts every
`mj_resetData` run with a constraint-stabilisation transient that injects energy; inter-segment contact
forces at rest are artefacts of collision geometry, not biomechanics. Any drift/ZTCF, induced-
acceleration or inverse-dynamics number evaluated near that pose is dominated by constraint and contact
impulses. Refutation attempt: integrated 0.5 s passively — no NaN or solver warnings, `max|qvel|`
1.6–3.7 rad/s, i.e. the solver absorbs it, but the model is not at rest.

## Impact

Analyses started from the default pose (examples, tests, API calls that load a model and immediately
query dynamics) describe the constraint snap, not a golfer.

## Fix Specification

1. For each model compute a consistent address pose (solve equality constraints with zero residual, e.g.
   by projecting `qpos0` with a few Gauss–Newton steps on `efc_pos`), store it as a named `<keyframe>`
   ("address") and make `qpos0` equal to it (adjust body `pos`/`ref`).
2. Add `<contact><exclude body1=… body2=…/>` for anatomically adjacent or overlapping segment pairs, or
   assign `contype/conaffinity` groups so body segments collide only with ground/ball/club as intended;
   document the collision policy in `GOLF_SWING_MODELS.md`.
3. Raise the upper-body ball to `z = radius`.

## Tests to Add

- `tests/unit/engines/mujoco/test_scene_compile_smoke_16546.py` (or `test_models.py`)
  `::test_default_pose_satisfies_equality_constraints` — `max|efc_pos[:ne]| < 1e-4` at `qpos0`.
- `::test_default_pose_has_no_self_penetration` — no contact with `dist < -1e-3` between two non-world bodies.
- `::test_default_pose_is_quasi_static` — `max|qacc| < 50` with gravity compensation off and feet supported, or an explicitly justified bound.

## Acceptance Criteria

- [ ] All three tests pass for the four golf humanoids.

## Size and Dependencies

M–L (pose solving and collision policy per model). Interacts with UD-C-03 (same files).

## Reproduction Scripts

- [`r05_golf_models.py.txt`](../evidence/UD-C/r05_golf_models.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
