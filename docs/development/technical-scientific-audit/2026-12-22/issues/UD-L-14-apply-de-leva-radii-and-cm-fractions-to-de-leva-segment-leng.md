# UD-L-14: Apply de Leva Radii and CM Fractions to de Leva Segment Lengths and the Correct Axes

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-14`                                                                                                 |
| Severity                 | Medium                                                                                                    |
| Category                 | scientific-accuracy                                                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Not independently re-verified                                                                             |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Physics                                                                                                   |
| Suggested Labels         | `physics`, `needs-triage`                                                                                 |
| Size                     | M                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 2                                                                                                         |
| Depends On               | None                                                                                                      |
| Related                  | `UD-L-03`, `UD-L-13`                                                                                      |
| Shares Files With        | `UD-K-01`, `UD-K-02`, `UD-K-06`, `UD-L-03`                                                                |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none                                                                                                      |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Locations

- `src/shared/python/body_segment_parameters/de_leva_1996.py`
- `src/shared/python/humanoid_character_builder/core/anthropometry.py` (lines 44-48)

## Problem

1. `_GEOMETRY` holds the builder's own segment lengths ("Model geometry, not de Leva … the de Leva CM and radii
   fractions are applied to them"). A radius of gyration or CM position given as a fraction of de Leva's
   landmark-to-landmark length is only valid with that length. The two length sets differ by up to ×1.22 (thorax)
   and ×0.75 (female pelvis), i.e. ×1.50 and ×0.56 in inertia.
2. The field comments and the formula assign `gyration_sagittal` to "about mediolateral axis" and to `ixx`. In de
   Leva's table the sagittal radius is about the sagittal (anteroposterior) axis and the transverse radius about the
   transverse (mediolateral) axis. In the legacy humanoid frame X is mediolateral, so `ixx` should use the
   transverse radius.

## Evidence

`anthropometry.py:206-208`: "#: Model geometry, not de Leva: (length/stature, width/length, depth/length). #:
Lengths are the builder's skeleton proportions; the de Leva CM and radii fractions are applied to them."

`anthropometry.py:46-47` and `:485-486`:

```python
    gyration_sagittal: float  # About mediolateral axis
    gyration_transverse: float  # About anteroposterior axis
    ...
    ixx = mass_kg * (data.gyration_sagittal * length_m) ** 2
    iyy = mass_kg * (data.gyration_transverse * length_m) ** 2
```

Reproduction (`../evidence/UD-L/deleva_len.py.txt`), using the repository's own transcription of Table 4
(`body_segment_parameters/de_leva_1996.py`):

```python
from src.shared.python.body_segment_parameters.de_leva_1996 import table4_row, reference_subject
from src.shared.python.humanoid_character_builder.core import anthropometry as A
for sex in ("male", "female"):
    for key, row_id in A.DE_LEVA_SOURCE_ROWS.items():
        r = A._GEOMETRY[sex][key][0] / table4_row(row_id, sex).length_ratio
        print(sex, key, round(r*r, 3))
```

Actual output (ratio of inertia computed with the model length to inertia with the de Leva length, `(L_model/L_row)²`):

```text
male  : thorax 1.495 (0.1700 vs 0.1391 H)  lumbar 0.761  pelvis 0.869  upper_arm 1.321  forearm 0.894
        thigh 1.021  shin 0.946  foot 1.051  hand 1.001
female: thorax 1.482  lumbar 0.714  pelvis 0.556  upper_arm 1.190  forearm 0.821  thigh 1.374  foot 1.181
```

## Why It Is Wrong

`I = m (k·L)²` with `k` tabulated as a percentage of the row's segment length (de Leva 1996, Table 4: endpoints are
specified per row). Using another `L` rescales the inertia by `(L/L_row)²` and moves the CM by `c·(L − L_row)`.
Axis naming: the trunk is wider than deep, so its inertia about the anteroposterior axis exceeds that about the
mediolateral axis; de Leva's upper-trunk radii (sagittal 50.5 % > transverse 32.0 % in the repo's table) are
consistent only with sagittal = anteroposterior. Swapping them changes the thorax `ixx` by `(0.505/0.320)² ≈ 2.5`.
Limb rows are nearly axisymmetric, so the swap mainly affects trunk, head, hand and foot.

## Impact

Latent today for inertia (the function is reachable only through the broken import of UD-L-13), live for COM
placement (`get_com_location`, UD-L-03). It becomes a ×0.56–×2.5 inertia error on trunk segments the moment
UD-L-13 is fixed.

## Fix Specification

1. Keep model lengths for geometry, but compute inertia and CM with the de Leva row length:
   `L_row = table4_row(row_id, sex).length_ratio × stature`; `I_axis = m (k_axis · L_row)²`; CM offset from the row's
   origin landmark `= c · L_row`, then expressed in the model link frame using the known offset between the row's
   origin landmark and the link-frame origin (store that offset per segment; where the model has no landmark
   information, state the assumption in the data table).
2. Rename the fields to `gyration_about_ap`, `gyration_about_ml`, `gyration_about_long` and fix the comments.
   Return a dict keyed by anatomical axis (`{"ml": …, "ap": …, "long": …}`) and map to `ixx/iyy/izz` in the caller
   from an explicit per-model axis convention (legacy humanoid: X = ML, Y = AP, Z = long; `ParametricBuilder`:
   Y = ML, X = AP).
3. Verify the sagittal/transverse definition against the paper's Table 4 caption and cite page/caption in the code;
   the repo's `de_leva_1996.py` should carry that citation. If the transcription module already encodes axis
   meaning, reuse it instead of re-stating.
4. Interpolating between male and female rows with `gender_factor` is a modelling choice with no source; keep it only
   with a comment saying so, or restrict to {0, 1}.
5. Do NOT rescale `k` to "preserve" today's numbers.

## Tests to Add

`tests/unit/tools/humanoid_character_builder/test_de_leva_consistency.py`:

- `test_reference_subject_reproduces_table`: for de Leva's reference male (1.741 m, 73.0 kg) each segment's
  `I_axis` equals `m_row (k_row L_row)²` from the transcription within 1e-12.
- `test_trunk_ap_inertia_exceeds_ml`.
- `test_axis_mapping_legacy_frame`: thorax `ixx` (about ML) uses the transverse radius.
- `test_com_between_row_landmarks`.

## Acceptance Criteria

- [ ] For the reference subjects the function reproduces Table 4 inertias exactly.
- [ ] No inertia or CM computation multiplies a de Leva fraction by a non-de Leva length.
- [ ] Axis roles are explicit in names and tested.

## Size and Dependencies

M (≈250 lines). Prerequisite for UD-L-13; shares data structures with UD-L-03.

## Reproduction Scripts

- [`deleva_len.py.txt`](../evidence/UD-L/deleva_len.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
