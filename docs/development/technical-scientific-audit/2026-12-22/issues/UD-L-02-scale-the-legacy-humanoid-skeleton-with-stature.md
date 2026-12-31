# UD-L-02: Scale the Legacy Humanoid Skeleton With Stature

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-02`                                                                                                 |
| Severity                 | High                                                                                                      |
| Category                 | scientific-accuracy                                                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Confirmed by independent verifier                                                                         |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Physics                                                                                                   |
| Suggested Labels         | `physics`, `needs-triage`                                                                                 |
| Size                     | M                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 1                                                                                                         |
| Depends On               | None                                                                                                      |
| Related                  | `UD-L-03`                                                                                                 |
| Shares Files With        | `UD-L-15`                                                                                                 |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none                                                                                                      |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Generated models at 1.50, 1.75 and 2.00 m through the documented `quick_urdf`. Hip–knee, knee–ankle, shoulder–elbow and elbow–wrist offsets stay at 0.400, 0.380, 0.280 and 0.220 m at every stature, while masses, centre-of-mass offsets and link shapes do scale. The builder deletes the `dimensions` argument (`_urdf_model_builder.py:267`). The code is live: `POST /api/character-builder/generate` is mounted and the web Character Builder's "Generate URDF" button calls it. I found no in-repo golfer dynamics that consume the file, so the harm is in the exported model. **Fix specification conflict:** output cannot stay unchanged at 1.75 m and also have offsets equal to the scaled segment lengths. The repository's own ratios give a thigh of about 0.43 m and a shin of 0.44 m at 1.75 m, not 0.400 and 0.380. Drop the "unchanged" criterion.

## Locations

- `src/shared/python/humanoid_character_builder/core/segment_definitions.py` (lines 592, 672-680)
- `src/shared/python/humanoid_character_builder/tests/test_urdf_generator.py` (lines 248-272)

## Problem

`HumanoidURDFGenerator` (served by `POST /character-builder/generate`) scales segment masses, inertias and visual
sizes with the requested height, but all joint origins are hard-coded metre literals. A 1.50 m and a 2.00 m
character get the identical skeleton.

## Evidence

`segment_definitions.py:672-680`:

```python
        "left_knee": JointDefinition(
            name="left_knee",
            joint_type=JointType.REVOLUTE,
            parent_segment="left_thigh",
            child_segment="left_shin",
            axis=(1.0, 0.0, 0.0),
            origin_xyz=(0.0, 0.0, -0.40),
            limits=JointLimits(lower=-2.5, upper=0.0),
        ),
```

`generate_joint` receives the scaled dimensions and discards them (`del dimensions`).

Reproduction (`../evidence/UD-L/gen_urdf.py.txt`): generate at (1.50 m, 50 kg), (1.75 m, 75 kg), (2.00 m, 100 kg), load each URDF in
Pinocchio and print link-frame heights at the neutral pose.

```python
from src.shared.python.humanoid_character_builder.core.body_parameters import BodyParameters
from src.shared.python.humanoid_character_builder.generators.urdf_generator import HumanoidURDFGenerator
import pinocchio as pin
for h, m in [(1.50, 50.0), (1.75, 75.0), (2.00, 100.0)]:
    xml = HumanoidURDFGenerator().generate(BodyParameters(height_m=h, mass_kg=m))
    model = pin.buildModelFromXML(xml); data = model.createData()
    pin.forwardKinematics(model, data, pin.neutral(model)); pin.updateFramePlacements(model, data)
    z = {n: round(data.oMf[model.getFrameId(n)].translation[2], 3) for n in
         ["pelvis", "head", "left_foot", "left_thigh", "left_shin", "left_hand", "left_forearm", "left_upper_arm", "thorax"]}
    print(h, z, "span", round(z["head"] - z["left_foot"], 3), "span/H", round((z["head"] - z["left_foot"]) / h, 3))
```

Actual output (identical link-frame heights for all three statures):

```text
link-frame z: pelvis 0.0, head 0.39, left_foot -0.83, left_thigh -0.05, left_shin -0.45, left_hand -0.2,
              left_forearm 0.02, left_upper_arm 0.3, thorax 0.18
head-origin to ankle span = 1.22 m at H = 1.50, 1.75 and 2.00  (span/H = 0.813, 0.697, 0.610)
```

The only test that looks at stature compares summed cylinder lengths, not joint positions
(`tests/test_urdf_generator.py:248-272`).

## Why It Is Wrong

Joint-centre positions are proportional to segment lengths, which scale with stature (the generator itself computes
`length = height × length_ratio` for the shapes). With fixed joint offsets the thigh of a 2.00 m character has a segment length of
0.245·H = 0.49 m for mass and inertia while its knee stays 0.40 m below the hip; lever arms, reach, pendulum lengths and every gravity/inertial
torque are those of one fixed body regardless of the requested anthropometry.

## Impact

Every character generated through the legacy builder/API for a stature other than the one the literals were written
for (≈1.6–1.7 m) has inconsistent kinematics and mass distribution; inertia about the hip of the lower leg is off by
the square of the length error (up to ~(0.49/0.40)² ≈ 1.5).

## Fix Specification

1. In `segment_definitions.py` replace each absolute `origin_xyz` by a rule expressed in parent-segment lengths, e.g.
   knee `(0, 0, −L_thigh)`, ankle `(0, 0, −L_shin)`, elbow `(0, 0, −L_upper_arm)`, wrist `(0, 0, −L_forearm)`,
   lumbar/thorax/neck/head stacked by the lengths of the segments below; lateral offsets (shoulder, hip) as
   fractions of stature (keep the present ratios at 1.75 m: 0.15/1.75 and 0.09/1.75) until measured widths exist.
   Implement as `origin_rule: Callable[[dict[str, dict[str, float]]], tuple[float, float, float]]` or as
   `(parent_segment, axis, fraction)` triples; keep `origin_xyz` only as the 1.75 m reference used in tests.
2. In `_urdf_model_builder.generate_joint` remove `del dimensions` and evaluate the rule with the scaled dimensions.
3. Keep the URDF identical (to 1e-9) for the reference stature so existing consumers do not move.
4. Do NOT scale the literals by `height / 1.75` alone if segment `length_ratio` differs by sex; use the same
   lengths the shapes use, so shapes and joints cannot disagree.
5. Coordinate with UD-L-03 (COM/shape placement), which touches the same functions.

## Tests to Add

`src/shared/python/humanoid_character_builder/tests/test_urdf_generator.py`:

- `test_joint_offsets_scale_with_height`: for H in (1.50, 1.75, 2.00) assert `|z_knee − z_hip| == L_thigh(H) ± 1e-9`
  and likewise shin, upper arm, forearm (read from the generated joints, no Pinocchio needed).
- `test_skeleton_span_proportional_to_height`: `(z_head − z_ankle)/H` equal within 1 % across the three statures.
- `test_reference_height_unchanged`: joint origins at 1.75 m equal the previous literals within 1e-9.

## Acceptance Criteria

- [ ] Distal joint offset equals the scaled parent segment length for thigh, shin, upper arm and forearm.
- [ ] Head-to-ankle span divided by stature is constant within 1 % from 1.50 m to 2.00 m.
- [ ] Reference-stature output is unchanged.

## Size and Dependencies

M (≈200–300 lines). Do together with or immediately before UD-L-03.

## Reproduction Scripts

- [`gen_urdf.py.txt`](../evidence/UD-L/gen_urdf.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
