# Wrist and Forearm Frame Map

Where each route allocates forearm roll and the two wrist angles, which way is
positive, and what the zero pose is. Audited for #18293. The tests in
`tests/unit/motion_matching/test_wrist_frame_audit_18293.py` pin the rows marked
"tested".

## Reference Convention

The current golfer models (`full_body_spec_anthro_*`) turn, from the elbow out:
`EInput`, then forearm `FInput` (Rz), then wrist `WInputX` (Rx) and `WInputY`
(Rz). Zero is the calibrated neutral pose. Both sides share the same senses.

| Coordinate             | Positive coordinate | Positive ISB read-out | Relation |
| ---------------------- | ------------------- | --------------------- | -------- |
| `LFInput`, `RFInput`   | supination          | pronation             | -1       |
| `LWInputX`, `RWInputX` | radial deviation    | ulnar deviation       | -1       |
| `LWInputY`, `RWInputY` | extension           | flexion               | -1       |

`coordinate_sign_map.py` is the source of truth for the senses. The right
forearm and wrist joint frames carry a half turn about x (`arm_mirror.py`,
#14746). Specs from before that change have the opposite sense on `RFInput` and
`RWInputY`.

`NativeMujocoFullBodyModel` and `body_poses` return the spec's body frames. The
raw MuJoCo `xmat` of the same body is the joint follower frame. The two differ
by the constant `child_to_follower` rotation, which contains the grip fit.

## Code Paths

| Route                         | Code                                                     | Forearm roll                       | Wrist axes                                | Status                     |
| ----------------------------- | -------------------------------------------------------- | ---------------------------------- | ----------------------------------------- | -------------------------- |
| Full-body IK and dynamics     | `full_body_mjcf.py`, `full_body_ik.py`, `native_mjcf.py` | `FInput`                           | cock, flexion                             | Correct, tested            |
| Grip fit                      | `grip_fit.py`, `grip_fit_modes.py`                       | `pronation` = `FInput`             | `cock` = `WInputX`, `flexion` = `WInputY` | Fixed here, tested         |
| Anatomical read-out           | `anatomical_angles/full_body_v1.py`, `wrist.py`          | separate from the wrist            | flexion, ulnar deviation                  | Correct, tested            |
| RW3 sensors                   | `rw3_wrist.py`, `rw3_grip.py`                            | separate from the wrist            | flexion, ulnar deviation                  | By reading only            |
| Markerless golfer             | `reconstruct/model/golfer.py`                            | `*_forearm` and again `*_wrist.rz` | `rx` only                                 | Roll duplicated, tested    |
| Native Simscape spec          | `native_geometry_spec_9967.json`                         | `FInput` and again `WInputY`       | `WInputX` only                            | Roll duplicated, tested    |
| Advanced MJCF golfer          | `_golf_swing_advanced_xml.py`, `models_advanced.py`      | `*_wrist_deviation`                | `*_wrist_flexion`, parallel to the elbow  | Mislabelled, tested        |
| Upper-body and full-body MJCF | `golf_swing_models_xml.py`                               | none                               | one hinge                                 | Tested                     |
| OpenSim map                   | `motion_matching/coord_map.py`                           | `pro_sup` is dropped               | `wrist_dev` goes to native `ry`           | Not equivalent, by reading |

`grip_fit` names its outputs `pronation`, `cock` and `flexion`. These are
receipt keys for the axes. Their positive senses are those of the first table.

## Defect Fixed Here

`grip_fit` accepted only a wrist base that carries the forearm axis to -y. After
the right arm was mirrored, its base carries it to +y, so every grip-fit call on
a current trail wrist raised `ValueError`. The mirrored forearm turns the
opposite way too, and the two sign changes cancel, so the decomposition itself
needed no change. Both bases are now accepted and other axes are still rejected.

## Why Fits Show Impossible Extension

Neither cause needs an impossible golfer. Both are reproduced in the tests.

1. **Wrong grip constant.** No marker observes the hand separately from the
   club, so the hand-to-club rotation is an assumed constant. An error in it
   mixes roll, deviation and flexion in every frame. In the committed receipt
   (`fit_grip_rotation_receipt.json`) the trail flexion coordinate spans -143.7
   to -7.2 degrees with an identity grip and -68.5 to 70.0 degrees after the fit.
2. **Far Euler branch.** `(p, x, y)` and `(p + 180, 180 - x, y + 180)` are the
   same hand pose. An unbounded solver can settle on either. Stored coordinates
   on the far branch fail the range check although the pose is normal.
   `grip_fit.wrist_angles` always returns the near branch. Decompose the
   rotation before judging a stored coordinate.

## Open Limits

- The markerless wrist angles are not measured. Its landmarks end at the wrist,
  so both wrist channels stay at their prior.
- Do not compare a wrist channel from a "roll duplicated" or "mislabelled" row
  with the current golfer by name. Compare rotations instead.
- Those axes are unchanged here: the markerless axes match the native Simscape
  model and saved results, and the advanced MJCF is pinned by revision hash for
  published evidence. Changing either needs an owner decision.
