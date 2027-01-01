# UD-L-15: Correct the Legacy Humanoid Elbow Hinge Axis and the Mislabelled Gimbal Degrees of Freedom

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-15`                                                                                                 |
| Severity                 | Medium                                                                                                    |
| Category                 | scientific-accuracy                                                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Not independently re-verified                                                                             |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Physics                                                                                                   |
| Suggested Labels         | `physics`, `needs-triage`                                                                                 |
| Size                     | S                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 2                                                                                                         |
| Depends On               | None                                                                                                      |
| Related                  | `UD-L-02`, `UD-L-03`                                                                                      |
| Shares Files With        | `UD-L-02`                                                                                                 |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none                                                                                                      |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Locations

- `AGENTS.md`
- `src/shared/python/humanoid_character_builder/core/segment_definitions.py` (lines 586-594, 586-603)
- `src/shared/python/humanoid_character_builder/generators/_joint_generation.py` (lines 72)

## Problem

In the legacy humanoid the mediolateral axis is X (shoulders at x = ±0.21). Both elbows hinge about `(0, 1, 0)` —
the anteroposterior axis — with the same limits `0…2.5`. Positive "flexion" therefore swings the left forearm
toward the midline and the right forearm away from the body, in the frontal plane. Separately, gimbal DOFs are
named `_z`, `_y`, `_x` by position while their axes come from the definition order, so `left_hip_joint_y` rotates
about X and `left_hip_joint_x` about Y.

## Evidence

`segment_definitions.py:586-594` (the right elbow at `:595-603` is identical):

```python
        "left_elbow": JointDefinition(
            name="left_elbow",
            joint_type=JointType.REVOLUTE,
            parent_segment="left_upper_arm",
            child_segment="left_forearm",
            axis=(0.0, 1.0, 0.0),
            origin_xyz=(0.0, 0.0, -0.28),
            limits=JointLimits(lower=0.0, upper=2.5),
        ),
```

Hip gimbal (`:655-657`): `axis=(0.0, 0.0, 1.0)`, `secondary_axis=(1.0, 0.0, 0.0)`, `tertiary_axis=(0.0, 1.0, 0.0)`
with `suffixes = ["_z", "_y", "_x"]` (`_joint_generation.py:72`).

Reproduction (`../evidence/UD-L/legacy_elbow.py.txt`, 1.75 m model in Pinocchio):

```python
m = pin.buildModelFromUrdf("humanoid_1.75.urdf"); d = m.createData(); q0 = pin.neutral(m)
for side in ("left", "right"):
    q = q0.copy(); q[m.joints[m.getJointId(f"{side}_elbow")].idx_q] = 1.5708
    pin.forwardKinematics(m, d, q); pin.updateFramePlacements(m, d)
    print(side, d.oMf[m.getFrameId(f"{side}_hand")].translation.round(3))
```

Actual output:

```text
neutral: left elbow [0.21 0 0.02] wrist [0.21 0 -0.2] ; right elbow [-0.21 0 0.02] wrist [-0.21 0 -0.2]
left_elbow=+90deg:  wrist moves to [-0.01  0.  0.02]   (toward and past the midline, in the frontal plane)
right_elbow=+90deg: wrist moves to [-0.43  0.  0.02]   (away from the body, in the frontal plane)
left_knee=-90deg:   ankle moves to [ 0.09 -0.38 -0.45] (sagittal plane — the knee axis is correct)
left_hip_joint_y: <axis xyz="1 0 0"/>     left_hip_joint_x: <axis xyz="0 1 0"/>
```

## Why It Is Wrong

Elbow flexion–extension is rotation about the mediolateral axis (the same axis the model already uses for the
knee), moving the hand in the sagittal plane; and anatomical motions are mirror-symmetric, so a frontal-plane axis
with identical sign conventions on both sides cannot represent the same motion left and right. Joint names that
contradict their axes make any pose or torque addressed by name act on the wrong DOF.

## Impact

Poses, joint torques and limits applied to `left_elbow`/`right_elbow` or to `*_hip_joint_x/_y` of legacy-builder
characters act about the wrong axes; left and right arms respond non-symmetrically to the same command.

## Fix Specification

1. Set both elbow axes to the mediolateral axis `(1.0, 0.0, 0.0)`; choose the limit sign by forward kinematics so
   that positive flexion moves the hand toward the model's anterior direction on both sides (determine "anterior"
   from the foot/toe definition; if the model has no defined facing direction, define one in
   `segment_definitions.py` and use it).
2. Name gimbal/universal DOFs from their axes, not from list position: derive the suffix from the dominant
   component of each axis (`_x`, `_y`, `_z`), or rename to anatomical names (`_flexion`, `_adduction`,
   `_rotation`) with an explicit table. Provide a one-release alias map old-name → new-name, since joint names are
   API (`AGENTS.md` "Relocate with a `DeprecationWarning` shim for one release cycle").
3. Audit the remaining joints in the same table with the same FK check (wrists `(1,0,0)`+`(0,1,0)`, ankles,
   shoulders) and record the result in the PR; do NOT change axes without an FK assertion backing each change.

## Tests to Add

`src/shared/python/humanoid_character_builder/tests/test_joint_axes_anatomy.py`:
`test_elbow_flexion_is_sagittal_and_symmetric` (wrist lateral coordinate unchanged within 1 mm, left and right wrist
displacements mirror images); `test_gimbal_suffix_matches_axis` (for every expanded joint, the suffix letter equals
the dominant axis component); `test_knee_flexion_sagittal` (regression for the already-correct knee).

## Acceptance Criteria

- [ ] +90° on either elbow moves the wrist in the sagittal plane by the forearm length, mirror-symmetrically.
- [ ] Every DOF name suffix agrees with its axis.

## Size and Dependencies

S–M (≈150 lines). Same files as UD-L-02/03; sequence after them to avoid conflicts.

## Reproduction Scripts

- [`legacy_elbow.py.txt`](../evidence/UD-L/legacy_elbow.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
