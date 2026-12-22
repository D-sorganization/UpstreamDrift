# UD-H-04: Make Every Loader Read the Direction-Cosine Columns the Same Way

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-04`                                                                                             |
| Severity                 | Medium                                                                                                |
| Category                 | scientific-accuracy                                                                                   |
| Auditor Confidence       | Confirmed-Reproduced                                                                                  |
| Independent Verification | Confirmed by independent verifier                                                                     |
| Domain                   | [UD-H](../domains/UD-H.md) — Motion Matching Pipeline, Club-Only Matching, Loaders and Matching Tools |
| Suggested Issue Template | Physics                                                                                               |
| Suggested Labels         | `physics`, `needs-triage`                                                                             |
| Size                     | M                                                                                                     |
| Suggested Assignee       | Low-level agent                                                                                       |
| Wave                     | 2                                                                                                     |
| Depends On               | None                                                                                                  |
| Related                  | None                                                                                                  |
| Shares Files With        | `UD-H-03`, `UD-H-10`, `UD-R-25`                                                                       |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | none                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

The convention can be decided without the private files: each triplet is a club axis in world coordinates, so it belongs in a matrix **column**. The MATLAB viewer for these same `.mat` files draws the triplets as world vectors and uses entries 7–9 as the shaft direction, the MATLAB workbook loader states the rule in a comment, and the Pinocchio reader agrees. Only the `.mat` loader's docstring says "row-major". I saved one synthetic swing as `.mat` and as a workbook. Positions agreed to 1e-15 m, but orientations differed by 95° on average; the shaft axis was 76° off from `.mat` and 0° from the workbook. Severity is lowered because no shipped fit loads `.mat` through this function: its only caller in `src/` is the preview tool, which uses positions. The orientation-cost consequence applies to library users. Keep the specified check against one real file before merging.

## Locations

- `src/engines/physics_engines/pinocchio/data/club_swing_dataset/ClubDataGUI_v2.m` (lines 313-314, 380-388)
- `src/engines/physics_engines/pinocchio/python/motion_matching/club_target_adapter.py` (lines 239-262, 339)
- `src/shared/python/motion_matching/cost.py`
- `src/shared/python/motion_matching/loaders/_quaternion.py`
- `src/shared/python/motion_matching/loaders/excel.py` (lines 101-110, 103-108)
- `src/shared/python/motion_matching/loaders/matlab_dataset.py` (lines 101-102, 238, 93-103)
- `src/tools/starting_pose_matcher/core.py` (lines 417-477)
- `tests/fixtures/club_swing_synthetic/PROVENANCE.md`
- `tests/fixtures/club_swing_synthetic/generate_fixture.py` (lines 90)

## Problem

The club orientation is stored as nine columns `[Xx Xy Xz Yx Yy Yz Zx Zy Zz]`: the club's X, Y and Z axes
written in world coordinates. The Excel loader and the Pinocchio adapter place each triplet in a
**column** of the rotation matrix. The `.mat` loader reshapes the same nine numbers row-major, which
places each triplet in a **row**, i.e. it returns the transpose (the inverse rotation). The Starting Pose
Matcher writes the columns back transposed as well. The remaining loaders use yet other definitions of
`club_quat` (see Impact), so `ClubTarget.club_quat` has no single meaning.

## Evidence

`src/shared/python/motion_matching/loaders/matlab_dataset.py:101-102`:

```python
    if arr.ndim == 2 and arr.shape[1] == 9:
        return arr.reshape(arr.shape[0], 3, 3)
```

`src/shared/python/motion_matching/loaders/excel.py:103-108`:

```python
    return np.array(
        [
            [df_row["club_Xx"], df_row["club_Yx"], df_row["club_Zx"]],
            [df_row["club_Xy"], df_row["club_Yy"], df_row["club_Zy"]],
            [df_row["club_Xz"], df_row["club_Yz"], df_row["club_Zz"]],
        ],
```

Both `matlab_dataset.py:238` and `club_target_adapter.py:339` read the same field
`data.clubface_dircos`. The MATLAB viewer of that dataset draws each triplet as a world vector
(`ClubDataGUI_v2.m:313-314`, `clubface_dircos(i,(j-1)*3+1:(j-1)*3+3)`), which is the column reading.

Reproduction (`../evidence/UD-H/t10_dircos.py.txt`):

```python
R_true = Rsp.from_euler("zyx", [40.0, 25.0, -60.0], degrees=True).as_matrix()   # world <- club
row9 = np.r_[R_true[:, 0], R_true[:, 1], R_true[:, 2]][None, :]                 # [Xx Xy Xz Yx ...]
R_mat = _reshape_dircos(row9, "dircos")[0]
R_xls = _frame_to_quat(pd.Series(dict(zip(names, row9[0]))))
R_pin = np.asarray(_dircos_to_rotmat(row9))[0]
```

Output:

```
angle to truth [deg]: excel loader 0.000 | pinocchio adapter 0.000 | .mat loader 134.979
.mat loader == transpose of truth: True
sheet   Xx Xy Xz | Zx Zy Zz: [ 0.6943  0.041  -0.7185] | [0.4226 0.7849 0.4532]
matcher Xx Xy Xz | Zx Zy Zz: [ 0.6943 -0.5826  0.4226] | [-0.7185 -0.5276  0.4532]
matcher columns equal sheet columns: False | equal the transposed layout: True
```

The only fixture for the `.mat` loader is generated with the loader's own assumption
(`generate_fixture.py:90`, `arr["rot"].reshape(n, 9)`), so its test is circular.

## Why It Is Wrong

For a rotation `R` (world ← club) the body axes in world coordinates are the columns of `R`. Reading the
triplets as rows gives `Rᵀ = R⁻¹`. A transposed rotation passes every orthonormality and determinant
check (`matlab_dataset._validate_rotation_stack`), so the error is silent.

## Impact

`motion_matching/cost.py:192-194` compares the simulated and measured `club_quat` (weight 0.1). A target
loaded from `.mat` asks the optimiser to match the inverse club orientation; the same swing loaded from
the workbook asks for the correct one. The Starting Pose Matcher's `club_Xx … club_Zz` columns
(`core.py:469-477`) are transposed against the sheet; no current consumer reads them back, so that part
is latent. Related inconsistencies found while tracing this: the C3D cluster path returns
`R_swap @ R_kabsch` relative to "the first clean frame" (`loaders/_marker_clusters.py:314-321`,
`loaders/c3d.py:257-261`), which is not the identity at the reference frame and is not a club-fixed
frame; the C3D non-cluster path returns the minimal rotation of +z onto butt→head with no roll
(`loaders/c3d.py:360-395`). Orientation terms therefore mean different things per source format.

## Fix Specification

1. Create `src/shared/python/motion_matching/loaders/_dircos.py` with one function
   `dircos_rows_to_rotmats(rows: np.ndarray) -> np.ndarray` implementing the column convention
   (`out[:, :, 0] = rows[:, 0:3]`, `out[:, :, 1] = rows[:, 3:6]`, `out[:, :, 2] = rows[:, 6:9]`) and its
   inverse `rotmats_to_dircos_rows`. State the convention in the docstring with the `ClubDataGUI_v2.m`
   reference.
2. Use it in `matlab_dataset._reshape_dircos` (for the `(N, 9)` case only; `(N, 3, 3)` input stays as is),
   in `excel._frame_to_quat`, and in `starting_pose_matcher/core._clubtarget_to_dataframe` (replace the
   hand-written quaternion-to-matrix block with `quat_to_rotmat` from `loaders/_quaternion.py` followed by
   `rotmats_to_dircos_rows`). Make the Pinocchio adapter import the same helper instead of its private copy.
3. Regenerate `tests/fixtures/club_swing_synthetic` with `rotmats_to_dircos_rows` and update
   `PROVENANCE.md`.
4. Before merging, confirm the convention on one real `.mat` file from the private dataset: the Z triplet
   must point from the clubface toward the grip (`ClubDataGUI_v2.m:380-388` uses `midhands_dircos(i,7:9)`
   that way). Record the check in the PR. If the private data disagrees, stop and report rather than
   flipping the Excel loader.
5. Document in `ClubTarget`'s docstring which frame `club_quat` describes and add a
   `orientation_convention: str` field to `SourceProvenance` (`"club_frame"`, `"cluster_relative"`,
   `"shaft_axis_only"`); make `cost.py` skip the orientation term unless both sides are `"club_frame"`.
   The last sentence is a behaviour change in another auditor's module and may be split into its own PR.

## Tests to Add

`tests/unit/motion_matching/test_loaders_dircos_convention.py`:

- `test_all_readers_agree_on_one_row` — the `../evidence/UD-H/t10_dircos.py.txt` rotation through all three readers; each
  within 1e-12 of `R_true`.
- `test_matcher_dataframe_round_trip` — sheet row → Excel loader → `_clubtarget_to_dataframe` returns the
  original nine numbers to 1e-9.
- `test_mat_fixture_axis_points_from_head_to_grip` — on the regenerated fixture the Z column of the
  rotation is parallel to `butt − clubhead` within 5° when the fixture is built that way.

## Acceptance Criteria

- [ ] `../evidence/UD-H/t10_dircos.py.txt` prints `0.000` for all three readers and `True` for "matcher columns equal sheet columns".
- [ ] Only one implementation of the nine-column layout exists in `src/`.
- [ ] The `.mat` fixture is no longer generated with a bare `reshape(n, 9)`.

## Size and Dependencies

M (steps 1–4); step 5 is a separate S/M PR that depends on agreement with the owner of `cost.py`.

## Reproduction Scripts

- [`t10_dircos.py.txt`](../evidence/UD-H/t10_dircos.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
