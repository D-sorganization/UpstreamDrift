# UD-K-06: Make the de Leva Estimator Apply de Leva Fractions to de Leva Lengths

| Field                    | Value                                                                                               |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-06`                                                                                           |
| Severity                 | Medium                                                                                              |
| Category                 | scientific-accuracy                                                                                 |
| Auditor Confidence       | Confirmed-Reproduced                                                                                |
| Independent Verification | Not independently re-verified                                                                       |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting |
| Suggested Issue Template | Physics                                                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                                                           |
| Size                     | M                                                                                                   |
| Suggested Assignee       | Low-level agent                                                                                     |
| Wave                     | 2                                                                                                   |
| Depends On               | `UD-K-02`                                                                                           |
| Related                  | `UD-K-01`                                                                                           |
| Shares Files With        | `UD-K-01`, `UD-K-02`, `UD-L-03`, `UD-L-14`                                                          |
| Owner Decision Needed    | No                                                                                                  |
| Prior Coverage           | none                                                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                                                      |

## Locations

- `src/shared/python/anthropometrics/estimators/from_de_leva.py` (lines 1-11)
- `src/shared/python/body_segment_parameters/data/de_leva_1996_table4.json`
- `src/shared/python/humanoid_character_builder/core/anthropometry.py` (lines 206-240)
- `tests/integration/anthropometrics/test_published_table_reproduction.py` (lines 1-10)

## Problem

`DeLevaEstimator` is described as a thin wrapper over "the canonical de Leva ratio table". The table it wraps combines de Leva's centre-of-mass and gyration fractions with segment lengths that the file itself labels "Model geometry, not de Leva" (Drillis–Contini style stature fractions). Because the fractions are relative to de Leva's own segment lengths, the resulting inertias are not de Leva's. The integration test named "reproduce every published ratio" cannot see this, because it recovers each fraction with the estimator's own length.

## Evidence

`anthropometry.py:206`: `#: Model geometry, not de Leva: (length/stature, width/length, depth/length).`

`anthropometry.py:266-272`:

```python
        segments[key] = SegmentAnthropometry(
            mass_ratio=row.mass_fraction - _carved_mass(key),
            length_ratio=length,
            com_proximal_ratio=row.com_fraction,
            gyration_sagittal=row.radii[0],
            gyration_transverse=row.radii[1],
            gyration_longitudinal=row.radii[2],
```

Reproduction (`../evidence/UD-K/anthro_check.py.txt`, de Leva's own male reference subject):

```
=== de_leva: total mass 73.0000 kg
segment                m       L     com       Ixx       Iyy       Izz | ratio to de Leva row (L, com, Ixx, Iyy, Izz)
pelvis             8.008  0.1358  0.0830   0.05586   0.04484   0.05089 |  0.93  0.93   0.85   0.85   0.85
lumbar            11.921  0.1880  0.0847   0.09791   0.06182   0.09231 |  0.87  0.87   0.76   0.76   0.76
thorax            10.921  0.2960  0.1499   0.24397   0.09796   0.20685 |  1.22  1.22   1.40   1.40   1.40
left_upper_arm     1.978  0.3238  0.1869   0.01685   0.01501   0.00518 |  1.15  1.15   1.32   1.32   1.32
left_forearm       1.183  0.2542  0.1163   0.00582   0.00537   0.00112 |  0.95  0.95   0.89   0.89   0.89
left_thigh        10.337  0.4265  0.1747   0.20357   0.20357   0.04175 |  1.01  1.01   1.02   1.02   1.02
```

Test docstring, `test_published_table_reproduction.py:1-10`: "reproduce every published ratio in every estimator table … recovered from the materialised `SegmentProperties` within `1e-3` of the source-of-truth constants."

## Why It Is Wrong

de Leva's upper arm is 281.7 mm for a 1.741 m subject (0.1618 of stature); the model uses 0.186. The inertia is therefore `(0.186 / 0.1618)^2 = 1.32` times de Leva's. The upper trunk (CERV–XYPH, 242.1 mm, 0.139 of stature) becomes 0.170 of stature, giving 1.49 times the inertia per unit mass (1.40 after the mass carved out for the model's virtual segments). The longitudinal moment of a segment should not change at all when its length is redefined. The centre of mass moves by the same length ratio (upper arm 187 mm from the shoulder instead of 163 mm). The estimator is the default "sex-specific segment estimator" in the GUI help text (`gui_pkg/help_content.py:504`), so users reasonably read its output as de Leva values.

## Impact

Default-estimator subjects have thorax inertia +40 %, upper-arm inertia +32 %, lumbar −24 %, pelvis −15 % relative to the cited source for the reference subject, and centre-of-mass distances from the row origin that are 13 % short to 22 % long. The hand, thigh, shank and foot are within about 5 %, the head within 7 %.

## Fix Specification

1. Decide and document which quantity is authoritative. Recommended: keep the model's kinematic lengths (joint-to-joint distances must match the skeleton) and convert the fractions, so that mass, centre-of-mass position in metres and inertia in `kg m^2` equal de Leva's for the reference subject and scale as `mass * stature^2` otherwise.
2. In `humanoid_character_builder/core/anthropometry.py` where the table is built (`:264-274`), compute for each key `ratio = row.length_m / reference_stature / length` (published length fraction divided by model length fraction) and store `com_proximal_ratio = row.com_fraction * ratio`, `gyration_* = row.radii[i] * ratio`. Where the model's proximal joint is not the row's origin landmark (trunk parts: the row origin is the cranial end), add the known offset between the row origin and the model joint instead of scaling; record each offset in `_GEOMETRY` with a comment naming the landmark pair.
3. Keep the carved-out virtual masses as they are, but scale the donor segment's inertia by the retained mass share so the donor plus the virtual segment reproduce the row.
4. Rewrite `tests/integration/anthropometrics/test_published_table_reproduction.py` for the de Leva case to assert absolute values at the reference subjects (male 1.741 m / 73.0 kg, female 1.735 m / 61.9 kg): segment mass within 1 %, centre-of-mass distance from the row origin within 2 mm, and each principal moment within 2 % of `m_row * (r_row * L_row)^2` from `de_leva_1996_table4.json`.
5. This file is the shared source for the humanoid builder. Run the builder's tests and regenerate any committed URDF or golden inertial values with their documented command. Follow AGENTS.md "Topology or graphics changes need frame, joint-mapping, mass/inertia … checks". Do not change `de_leva_1996_table4.json`.
6. Update `from_de_leva.py` docstring and the GUI help text to say "de Leva (1996) inertial parameters mapped onto the model's joint-to-joint lengths".

## Tests to Add

- `tests/integration/anthropometrics/test_de_leva_absolute_reproduction.py::test_reference_subject_matches_table4[sex, segment]` — expected values computed in the test from the JSON row (closed form), tolerances as in step 4.
- `::test_longitudinal_inertia_independent_of_model_length` — changing a `_GEOMETRY` length by 10 % changes `Izz` of that segment by less than 0.1 %.

## Acceptance Criteria

- [ ] `../evidence/UD-K/anthro_check.py.txt` shows inertia ratios within 0.98–1.02 for every non-virtual segment of the `de_leva` block (donor segments checked together with their carve-outs).
- [ ] The reproduction test no longer divides by the estimator's own length.
- [ ] Mass closure unchanged; all tensors still pass the `SegmentProperties` triangle inequality.

## Size and Dependencies

M (about 250 lines with tests, plus regenerated artefacts). After UD-K-02 (axis meaning). UD-K-01 can reuse the conversion helper introduced here.

## Reproduction Scripts

- [`anthro_check.py.txt`](../evidence/UD-K/anthro_check.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
