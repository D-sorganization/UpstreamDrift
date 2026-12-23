# UD-K-08: Make Shoulder and Knee Angle Terms Consistent Across Sides and Frames

| Field                    | Value                                                                                               |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-08`                                                                                           |
| Severity                 | Medium                                                                                              |
| Category                 | implementation-bug                                                                                  |
| Auditor Confidence       | Confirmed-Reproduced                                                                                |
| Independent Verification | Not independently re-verified                                                                       |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting |
| Suggested Issue Template | Bug                                                                                                 |
| Suggested Labels         | `bug`, `needs-triage`                                                                               |
| Size                     | S                                                                                                   |
| Suggested Assignee       | Low-level agent                                                                                     |
| Wave                     | 2                                                                                                   |
| Depends On               | None                                                                                                |
| Related                  | None                                                                                                |
| Shares Files With        | None                                                                                                |
| Owner Decision Needed    | No                                                                                                  |
| Prior Coverage           | none                                                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                                                      |

## Locations

- `src/shared/python/anatomical_angles/limbs.py` (lines 177-185, 74-104, 82-89)
- `src/shared/python/biomechanics/joint_conventions.py` (lines 303-310)
- `tests/unit/anatomical_angles/test_limbs.py` (lines 160-170)

## Problem

Two limb terms give wrong numbers for inputs built with the same ISB-labelled frames (X anterior, Y up, Z right) that the hip and elbow terms expect.

1. Shoulder: `shoulder_plane_of_elevation` and `shoulder_internal_rotation` claim "same sense both sides". For a left arm performing the mirror image of a right-arm motion they are 180° away from the right-arm values. The code always decomposes with the ISB negative-elevation branch and then multiplies by a side sign; for a left arm in un-mirrored frames the elevation is a positive rotation about X, so forcing the negative branch adds 180° to the other two angles.
2. Knee: `knee_flexion` uses the `grood_suntay_knee` profile (sequence X-Y-Z, first component), whose calibration says "Femoral X flexion axis". The hip term on the same femur uses the ISB frame with Z as the flexion axis. A caller who builds one femur frame gets knee flexion of 0° for any true flexion, and abduction reported as flexion.

## Evidence

`limbs.py:82-89` (one row of `_SPECS_DATA`; the internal-rotation row at `:98-105` has the same `pos_side` rule):

```python
    (
        "shoulder_plane_of_elevation",
        "isb_thoracohumeral",
        0,
        "pos_side",
        "0 deg abd, 90 deg forward; same sense both sides",
        "s_lr * plane of YXY",
    ),
```

`limbs.py:177-185`:

```python
        res = anatomical_joint_angles(rot, spec.profile)
        angles = np.array(res.values, dtype=float).reshape(-1, 3)
        singular = np.asarray(res.singular, dtype=bool).reshape(-1)
        angles[singular, 0] = np.nan
        angles[singular, 2] = np.nan

        raw = angles[:, spec.component]
        sign_map = {"pos": 1.0, "neg": -1.0, "neg_side": -s_lr, "pos_side": s_lr}
        return np.rad2deg(sign_map.get(spec.sign_rule, 1.0) * raw)
```

Reproduction 1 (`../evidence/UD-K/shoulder_mirror_check.py.txt`; the left-arm rotation is `M R M` with `M = diag(1, 1, -1)`, the sagittal mirror; columns are plane of elevation, elevation, internal rotation, horizontal adduction):

```
true (plane, elev, rot)=(30,45,20)
   RIGHT arm (lead of left-handed golfer): [30. 45. 20. 30.]
   LEFT  arm (lead of right-handed golfer), mirror-image motion: [-150.   45. -160.   30.]
true (plane, elev, rot)=(60,80,-25)
   RIGHT arm (lead of left-handed golfer): [ 60.  80. -25.  60.]
   LEFT  arm (lead of right-handed golfer), mirror-image motion: [-120.   80.  155.   60.]
```

Reproduction 2 (`../evidence/UD-K/knee_frame_check.py.txt`):

```
ISB-axes knee flexion  60.0 deg -> knee_flexion term =   -0.00 deg ; pure 20 deg ab/adduction about anterior X ->  20.00 deg
```

The existing mirror test (`test_limbs.py:160-170`) checks only `shoulder_elevation`, and builds the "left" input as `YXY(-0.4, 0.8, -0.3)`, which is the right input conjugated by a 180° rotation about X, not a mirror image.

## Why It Is Wrong

Mirroring in the sagittal plane maps `R_y(a) R_x(b) R_y(c)` to `R_y(-a) R_x(-b) R_y(-c)` (rotations about X and Y change sign under `M = diag(1, 1, -1)`). So a right arm at `(plane, -elev, rot)` corresponds to a left arm at `(-plane, +elev, -rot)`. The left decomposition must therefore use the positive-elevation branch and then negate plane and rotation. Wu et al. (2005) achieve the same by mirroring left-side raw data (`z -> -z`) before applying the right-side definitions. For the knee, Grood and Suntay's flexion axis is the femoral mediolateral axis; in ISB labelling that is Z, not X.

## Impact

`lead_shoulder_plane_of_elevation` and `lead_shoulder_internal_rotation` are wrong by 180° for every right-handed golfer (the lead arm is the left arm), and the trail-arm values are wrong for left-handers. `lead_knee_flexion` and `trail_knee_flexion` are wrong for any caller that shares the hip's femur frame. These are registered public golf terms (`spine/golf_terms.py:456`); no production caller of the shoulder or knee terms was found in `src/`, so the present exposure is the registry API and any external consumer.

## Fix Specification

1. State the input contract in `limbs.py` (module docstring and each `LimbTermSpec.frame`): all four inputs are relative rotations between ISB-labelled frames, X anterior, Y proximal/up, Z to the subject's right, for both sides, with no mirroring.
2. Shoulder: in `evaluator`, for `side == "L"` conjugate the input before decomposition, `rot_m = M @ rot @ M` with `M = np.diag([1.0, 1.0, -1.0])`, then decompose with `isb_thoracohumeral` and use the right-side sign rules (`pos` for plane and internal rotation, `neg` for elevation). Remove the `pos_side` rule for these two terms. Apply the same conjugation for `shoulder_horizontal_adduction` and drop its `s_lr` factor, or keep its present formula (it already passes the mirror test) and add a test.
3. Knee: add a profile `isb_knee` to `joint_conventions.py` with sequence `"ZXY"`, angle names `("flexion_extension", "adduction_abduction", "internal_external_rotation")` and calibration text "Femur and tibia ISB frames (X anterior, Y proximal, Z right); flexion is a negative rotation about Z". Point `knee_flexion` at it with component 0 and sign rule `neg`. Keep `grood_suntay_knee` for callers who calibrate a femoral X flexion axis.
4. Hip: verify with the same mirror construction that the existing side rules give identical values (they do by reading; add the test).
5. Replace the "mirroring" test with one that uses `M R M`.
6. Note the behaviour change in a change fragment; bump the registry version constant if `golf_terms` exposes one for these terms.

## Tests to Add

In `tests/unit/anatomical_angles/test_limbs.py`:

- `test_shoulder_terms_mirror_invariant` — for 50 random `(plane, elev, rot)` with `elev` in (5°, 170°): right input `Rotation.from_euler("YXY", [plane, -elev, rot])`, left input `M @ R @ M`; all four shoulder terms equal within 1e-9 between `handedness="left"` (lead = right arm) and `handedness="right"` (lead = left arm), and equal the generating angles.
- `test_hip_terms_mirror_invariant` — same construction with `"ZXY"`.
- `test_knee_flexion_isb_frames` — `Rotation.from_euler("Z", -60, degrees=True)` gives 60°; a pure 20° rotation about X gives 0° flexion.

## Acceptance Criteria

- [ ] `../evidence/UD-K/shoulder_mirror_check.py.txt` prints identical rows for the right and left arm.
- [ ] `../evidence/UD-K/knee_frame_check.py.txt` prints the true flexion angle.
- [ ] The frame contract is written in the glossary entries.

## Size and Dependencies

S–M (about 120 lines with tests). Independent.

## Reproduction Scripts

- [`knee_frame_check.py.txt`](../evidence/UD-K/knee_frame_check.py.txt)
- [`shoulder_mirror_check.py.txt`](../evidence/UD-K/shoulder_mirror_check.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
