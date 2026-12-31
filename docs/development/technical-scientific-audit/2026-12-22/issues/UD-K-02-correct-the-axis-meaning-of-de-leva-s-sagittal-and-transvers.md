# UD-K-02: Correct the Axis Meaning of de Leva's Sagittal and Transverse Radii of Gyration

| Field                    | Value                                                                                               |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-02`                                                                                           |
| Severity                 | High                                                                                                |
| Category                 | scientific-accuracy                                                                                 |
| Auditor Confidence       | Confirmed-Reproduced                                                                                |
| Independent Verification | Confirmed by independent verifier                                                                   |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting |
| Suggested Issue Template | Physics                                                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                                                           |
| Size                     | M                                                                                                   |
| Suggested Assignee       | Low-level agent                                                                                     |
| Wave                     | 1                                                                                                   |
| Depends On               | None                                                                                                |
| Related                  | None                                                                                                |
| Shares Files With        | `UD-K-01`, `UD-K-06`, `UD-L-03`, `UD-L-14`                                                          |
| Owner Decision Needed    | No                                                                                                  |
| Prior Coverage           | none                                                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                                                      |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Tested the axis meaning from the table's numbers. If the sagittal radius is about the front–back axis, every trunk row for both sexes is wider than deep (upper trunk 104 against 43 mm rms) and the head is deeper than wide, as in real bodies; the repository's documented meaning reverses both. I could not open the paper, so its wording is unchecked. The builder puts the sagittal moment on the left–right axis, and the committed driver model contains the swapped trunk and pelvis values. **Impact is overstated:** the 2.5-fold swap applies to the upper trunk about its own centre of mass. About the trunk body's origin, trunk flexion inertia is 8.6 % too high and side-bend 7.9 % too low; for the pelvis, 16 % and 14 %. High is borderline. The reversed wording is also in `test_de_leva.py:48-49`, and ADR-0064 already asks for this axis mapping to be recorded.

## Locations

- `src/shared/python/anthropometrics/estimators/_base.py` (lines 40-43)
- `src/shared/python/anthropometrics/segment_properties.py`
- `src/shared/python/humanoid_character_builder/core/anthropometry.py` (lines 46-47)
- `src/shared/python/motion_matching/anthropometric_geometry.py` (lines 908)
- `src/shared/python/motion_matching/anthropometry.py` (lines 159-175, 170-175)

## Problem

The code documents de Leva's "sagittal" radius as the radius about the mediolateral axis and the "transverse" radius as the radius about the anteroposterior axis. It is the other way round: in the Zatsiorsky / de Leva tables the sagittal axis is the anteroposterior axis and the transverse axis is the mediolateral axis. The table's own trunk numbers prove this. The production motion-matching builder follows the wrong reading, so for an upright trunk segment it places the larger (sagittal) moment about the mediolateral axis.

## Evidence

`_base.py:40-43`:

```python
    segment length; the three gyration radii are fractions of
    segment length about the principal axes of the segment frame
    (sagittal = mediolateral axis, transverse = anteroposterior
    axis, longitudinal = the long axis).
```

`humanoid_character_builder/core/anthropometry.py:46-47`:

```python
    gyration_sagittal: float  # About mediolateral axis
    gyration_transverse: float  # About anteroposterior axis
```

`motion_matching/anthropometry.py:170-175` (frame stated at `anthropometric_geometry.py:908` as "x forward, y left, z up"):

```python
    helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(a, helper)
    x /= np.linalg.norm(x)
    y = np.cross(a, x)
    rot = np.column_stack([x, y, a])
    principal = np.diag([mass_kg * (k * length_m) ** 2 for k in radii])
```

Reproduction 1 (`../evidence/UD-K/gyration_axis_check2.py.txt`). For any rigid body with x anteroposterior, y mediolateral, z longitudinal: `I_AP = int(y^2 + z^2) dm`, `I_ML = int(x^2 + z^2) dm`, `I_long = int(x^2 + y^2) dm`, hence the mediolateral mass spread is `int y^2 dm = (I_AP + I_long - I_ML) / 2` and the anteroposterior spread is `(I_ML + I_long - I_AP) / 2`. Applied to the repository's own de Leva male trunk rows:

```
trunk_supr_midh      L= 531.9 mm r=(0.372,0.347,0.191) | reading A (sagittal r about AP axis): rms half-spread ML   88 mm, AP   51 mm | reading B (sagittal r about ML axis, repo docs): ML   51 mm, AP   88 mm
mpt_xyph_omph        L= 215.5 mm r=(0.482,0.383,0.468) | reading A (sagittal r about AP axis): rms half-spread ML   84 mm, AP   56 mm | reading B (sagittal r about ML axis, repo docs): ML   56 mm, AP   84 mm
lpt_omph_midh        L= 145.7 mm r=(0.615,0.551,0.587) | reading A (sagittal r about AP axis): rms half-spread ML   67 mm, AP   54 mm | reading B (sagittal r about ML axis, repo docs): ML   54 mm, AP   67 mm
upt_cerv_xyph        L= 242.1 mm r=(0.505,0.320,0.465) | reading A (sagittal r about AP axis): rms half-spread ML  104 mm, AP   43 mm | reading B (sagittal r about ML axis, repo docs): ML   43 mm, AP  104 mm
```

Reproduction 2 (`../evidence/UD-K/gyration_axis_check.py.txt`), the builder's result for a vertical segment:

```
inertia_about_axis(m=1, L=1, radii=(sag .505, trans .320, long .465), axis=+z) diag = [0.1024 0.255  0.2162] -> I about x(forward/AP) = 0.1024, about y(left/ML) = 0.2550
```

## Why It Is Wrong

A human trunk is wider than it is deep. Reading A gives an upper trunk with an rms half-width of 104 mm and half-depth of 43 mm (a uniform box 360 mm wide and 150 mm deep). Reading B, the repository's, gives a chest 360 mm deep and 150 mm wide, which is impossible, and it does so for every trunk row. The naming follows standard anatomical usage: the sagittal axis runs front to back (it is perpendicular to the frontal plane), the transverse or frontal axis runs side to side. So `I_AP = m (r_sagittal L)^2` and `I_ML = m (r_transverse L)^2`.

For the in-slice estimators, `_base.py:114-116` puts the sagittal value on `Ixx` and the transverse value on `Iyy`. That is numerically right only if the segment frame has x anterior. The only written statement of the frame says x is mediolateral, which makes the tensor wrong by documentation. The production builder is wrong numerically: with x forward and y left, a vertical segment gets the sagittal moment about y.

## Impact

For limbs the two transverse radii are nearly equal (thigh 0.329/0.329, upper arm 0.285/0.269), so the effect is small. For trunk segments it is large: the upper-trunk moments about the anteroposterior and mediolateral axes are swapped, a factor of `(0.505 / 0.320)^2 = 2.49`; middle trunk 1.58; pelvis 1.25. The motion-matching builder creates its pelvis and trunk solids along the vertical body axis (`anthropometric_geometry.py:497-504` runs the pelvis solid from `(0, 0, pelvis_h)` to `(0, 0, 0)`), so the swap applies to them; for an axis of `(0, 0, -1)` the helper construction again yields the mediolateral direction as the first principal axis. In that golfer model this makes the thorax 2.5 times too hard to flex forward and 2.5 times too easy to side-bend, which biases every inverse-dynamics lateral-bend and flexion torque and the kinetic match that the repository uses as its source of forces (AGENTS.md, "Forces for a new best match come from the kinetic match"). Axial rotation is not affected.

## Fix Specification

1. In `_base.py` (docstring of `SegmentRatios`) and `humanoid_character_builder/core/anthropometry.py:46-47` and `:481-483`, replace the axis wording with: "`gyration_sagittal` is the radius about the anteroposterior (sagittal) axis; `gyration_transverse` is the radius about the mediolateral (transverse) axis; de Leva (1996) Table 4, following Zatsiorsky".
2. Define the segment frame of `SegmentProperties` explicitly in `anthropometrics/segment_properties.py` (class docstring): origin at the proximal end, `+z` along the segment long axis, `+x` anterior, `+y` to the subject's left, in the anatomical position. State that `inertia_tensor[0, 0]` is about the anteroposterior axis. With that definition `_base.py:114-116` needs no numerical change.
3. In `motion_matching/anthropometry.py::inertia_about_axis`, add a required keyword argument `anterior: Array` (unit vector of the segment's anteroposterior direction in the body frame). Build the principal frame as `z = axis`, `x = anterior` made orthogonal to `z` and normalised, `y = z cross x`; place the sagittal moment about `x` and the transverse moment about `y`. Raise `ValueError` when `anterior` is parallel to `axis`. Update every call site in `motion_matching/anthropometric_geometry.py` to pass the anterior direction of that body. This file belongs to another slice; coordinate the change with its owner and regenerate any pinned spec digests (`anthropometry_sha256`) and golden receipts that hash the inertia values. Do not edit golden values by hand; regenerate them with the documented command and record the reason.
4. Search for other consumers of the three radii (`rg "gyration_sagittal|radii\[0\]|k_sag"`) and check each against the corrected meaning.
5. Update the design-manual chapter that documents segment inertia (run `python3 -m scripts.check_design_manual_governance`) and add a change fragment.

## Tests to Add

- `tests/unit/anthropometrics/test_gyration_axis_semantics.py::test_trunk_rows_are_wider_than_deep` — for every trunk row of `de_leva_1996_table4.json`, both sexes: `(r_sag^2 + r_long^2 - r_trans^2) > (r_trans^2 + r_long^2 - r_sag^2)`, the mediolateral spread exceeds the anteroposterior spread. This pins the meaning to the data.
- Same file, `::test_thorax_tensor_larger_about_anteroposterior_axis` — `DeLevaEstimator` thorax has `inertia_tensor[0, 0] > inertia_tensor[1, 1]` with the documented frame (x anterior).
- `tests/unit/motion_matching/test_inertia_about_axis_anterior.py::test_vertical_segment_axes` — `inertia_about_axis(1, 1, (0.505, 0.320, 0.465), axis=(0, 0, 1), anterior=(1, 0, 0))` has diagonal `(0.2550, 0.1024, 0.2162)` within 1e-4 (closed form `k^2`).

## Acceptance Criteria

- [ ] No source file states that the sagittal radius is about the mediolateral axis.
- [ ] `SegmentProperties` documents its frame, and a test asserts thorax `Ixx > Iyy` in that frame.
- [ ] `inertia_about_axis` takes an explicit anterior direction and the test above passes.
- [ ] Motion-matching spec digests and receipts are regenerated, with the change recorded in a fragment.

## Size and Dependencies

M (about 200 lines in this slice and the builder, plus regenerated artefacts). Step 3 changes model inertia and therefore kinetic-match results; land it as its own PR after steps 1–2, with before/after thorax moments in the PR body.

## Reproduction Scripts

- [`gyration_axis_check.py.txt`](../evidence/UD-K/gyration_axis_check.py.txt)
- [`gyration_axis_check2.py.txt`](../evidence/UD-K/gyration_axis_check2.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
