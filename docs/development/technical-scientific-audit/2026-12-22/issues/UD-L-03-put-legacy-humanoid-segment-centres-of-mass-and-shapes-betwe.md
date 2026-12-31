# UD-L-03: Put Legacy Humanoid Segment Centres of Mass and Shapes Between Their Joints

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-03`                                                                                                 |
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
| Depends On               | `UD-L-02`                                                                                                 |
| Related                  | `UD-L-14`                                                                                                 |
| Shares Files With        | `UD-K-01`, `UD-K-02`, `UD-K-06`, `UD-L-14`                                                                |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none                                                                                                      |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Read the link frames of the generated 1.75 m model. Limb centres of mass lie on the wrong side of the proximal joint: thigh +0.167 m with the knee at −0.400 m, shin +0.193 m with the ankle at −0.380 m, upper arm +0.181 m with the elbow at −0.280 m, forearm +0.114 m with the wrist at −0.220 m. Visual origins are all zero, so shapes are centred on the joints. The foot box is 0.100 × 0.070 × 0.258 m with its long side vertical. The whole-body centre of mass is above the pelvis origin (+0.147 m without the fixed root link, +0.138 m with it). Any gravity or dynamics run on the export is therefore wrong. It is reachable from the mounted REST endpoint and the web "Generate URDF" button, as for UD-L-02, so High stands.

## Locations

- `src/shared/python/humanoid_character_builder/core/anthropometry.py` (lines 497-520)
- `src/shared/python/humanoid_character_builder/generators/_link_generation.py` (lines 119-129)

## Problem

`get_com_location` returns `(0, 0, +length × com_proximal_ratio)`. Limb links hang in −Z from their proximal joint,
so the COM is placed above the joint, on the opposite side from the segment. Visual and collision shapes are
centred on the joint origin. The foot box has its 0.258 m length along the vertical axis.

## Evidence

`anthropometry.py:518-520`:

```python
    # COM is located along the longitudinal axis
    com_z = length_m * data.com_proximal_ratio
    return (0.0, 0.0, com_z)
```

`_link_generation.py:119-129` passes it straight into the inertial origin (`origin_xyz=com`).

Reproduction (`../evidence/UD-L/mass_check.py.txt`, 1.75 m / 75 kg, Pinocchio with a free-flyer root):

```python
g = HumanoidURDFGenerator(); xml = g.generate(BodyParameters(height_m=1.75, mass_kg=75.0))
model = pin.buildModelFromXML(xml, pin.JointModelFreeFlyer()); data = model.createData(); q = pin.neutral(model)
pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
z = lambda n: data.oMf[model.getFrameId(n)].translation[2]
for n in ["left_thigh", "left_shin", "left_foot", "left_upper_arm", "left_forearm", "left_hand"]:
    print(n, "frame z", round(z(n), 3), "COM world z", round(z(n) + g._links[n].origin_xyz[2], 3))
```

Actual output:

```text
sum of <mass> in URDF: 75.01325 n links 38          whole-body COM z rel. pelvis origin: +0.1378
left_thigh:     frame z=-0.050  COM world z=+0.117   (knee joint is at z=-0.450)
left_shin:      frame z=-0.450  COM world z=-0.258   (ankle joint is at z=-0.830)
left_foot:      frame z=-0.830  COM world z=-0.721
left_upper_arm: frame z=+0.300  COM world z=+0.481   (elbow joint is at z=+0.020)
left_forearm:   frame z=+0.020  COM world z=+0.133
left_hand:      frame z=-0.200  COM world z=-0.136
<link name="left_thigh"><inertial><origin xyz="0 0 0.1665675375" .../> ; visual origin 0 0 0, cylinder length 0.308
<link name="left_foot"> ... <box size="0.100307375 0.070364875 0.258125"/>   (x, y, z)
```

## Why It Is Wrong

A segment's COM lies between its proximal and distal joint centres (thigh: 40.95 % of the way from hip to knee, de
Leva 1996 Table 4). With the thigh frame at the hip and the knee at z = −0.40, the COM must be at z ≈ −0.16, not
+0.17. The sign error reverses the gravity moment of every limb segment about its proximal joint and raises the
whole-body COM to 0.14 m above the pelvis origin. For trunk rows de Leva measures the CM from the cranial end, so
`com_proximal_ratio` must also be re-interpreted for segments whose model frame origin is at the caudal end.

## Impact

Gravity torques at hip, knee, shoulder and elbow have the wrong sign; composite inertias about every proximal joint
are wrong; collision capsules overlap the parent segment instead of covering the limb. Any dynamics, balance or
contact computation on this URDF is invalid. Mass closure (75.013 kg) is unaffected.

## Fix Specification

1. Give each segment definition an explicit unit vector `long_axis_from_origin` (limbs `(0, 0, −1)`, trunk/neck/head
   `(0, 0, +1)`, foot `(0, ±1, 0)` or whichever axis the model treats as forward — derive it from the toe joint
   offset, do not guess) and an `origin_end` flag stating which anatomical end the link frame sits at.
2. Change `get_com_location` to take that axis and to convert the de Leva fraction to "fraction from the link-frame
   end": `f = c` when the frame is at the row's origin landmark, `f = 1 − c` otherwise; return `f·L·axis`.
3. Set visual and collision origins to `0.5·L·axis` and orient cylinders/boxes with their long dimension along
   `axis` (the foot box must have its length horizontal).
4. Update the three call sites listed under Locations in the same PR.
5. Do NOT "fix" this by negating z globally: trunk segments legitimately extend upward.

## Tests to Add

`src/shared/python/humanoid_character_builder/tests/test_segment_com_placement.py`:

- `test_limb_com_between_joint_centres`: for thigh, shin, upper arm, forearm on both sides,
  `z_distal_joint < z_com < z_proximal_joint`, and `(z_prox − z_com)/(z_prox − z_dist)` equals the de Leva CM
  fraction ± 0.01.
- `test_visual_centred_on_segment`: visual origin equals the segment mid-point ± 1e-9.
- `test_whole_body_com_height`: with Pinocchio (skip if unavailable), the neutral standing whole-body COM height
  above the sole plane lies in [0.53 H, 0.60 H] (commonly cited whole-body CM height ≈ 0.55–0.57 H; cite the source
  used in the test docstring).
- `test_foot_long_axis_horizontal`.

## Acceptance Criteria

- [ ] Each limb link COM lies between its two joint centres at the tabulated fraction ± 0.01.
- [ ] Shapes span joint to joint; the foot's long dimension is horizontal.
- [ ] Whole-body COM is below the lumbar joint in the neutral standing pose.

## Size and Dependencies

M (≈250 lines). Land with UD-L-02; UD-L-14 (de Leva lengths/axes) builds on the same data structure.

## Reproduction Scripts

- [`mass_check.py.txt`](../evidence/UD-L/mass_check.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
