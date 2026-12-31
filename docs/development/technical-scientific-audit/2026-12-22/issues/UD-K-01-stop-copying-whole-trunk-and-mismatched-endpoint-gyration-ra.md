# UD-K-01: Stop Copying Whole-Trunk and Mismatched-Endpoint Gyration Ratios Onto Model Segment Lengths

| Field                    | Value                                                                                                    |
| ------------------------ | -------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-01`                                                                                                |
| Severity                 | High                                                                                                     |
| Category                 | scientific-accuracy                                                                                      |
| Auditor Confidence       | Confirmed-Reproduced                                                                                     |
| Independent Verification | Confirmed by independent verifier                                                                        |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting      |
| Suggested Issue Template | Physics                                                                                                  |
| Suggested Labels         | `physics`, `needs-triage`                                                                                |
| Size                     | M                                                                                                        |
| Suggested Assignee       | Low-level agent                                                                                          |
| Wave                     | 1                                                                                                        |
| Depends On               | None                                                                                                     |
| Related                  | `UD-K-02`, `UD-K-07`, `UD-K-14`                                                                          |
| Shares Files With        | `UD-K-02`, `UD-K-06`, `UD-L-03`, `UD-L-14`                                                               |
| Owner Decision Needed    | No                                                                                                       |
| Prior Coverage           | referenced in code as issue #15014 (the expansion itself); the defect is not covered by any prior review |
| Baseline Commit          | `06eb3654b6e3`                                                                                           |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Ran all three estimators at 1.741 m, 73 kg, male. Zatsiorsky trunk parts sum to 0.0494 kg·m² about the long axis against 0.330 for the published whole trunk (15 %); Dempster gives 0.269. The Zatsiorsky hand centre of mass is 0.149 m from the wrist instead of 0.068 m, with 4.8 times the inertia. The hand and trunk reference rows are in the repository's own de Leva Table 4; the Dempster/Winter endpoint lengths I know only from memory. The guarding test builds its reference with the function under test. **Nuances:** the default estimator, de Leva, is unaffected; the others are options in two calibration dialogs. Whole-trunk bending inertia is only 7–18 % low, because part separation dominates it. **Fix correction:** the "within 5 % for all three estimators" criterion fails for the unaffected de Leva estimator, which gives 0.350 (+6 %).

## Locations

- `src/shared/python/anthropometrics/estimators/_base.py` (lines 111-116)
- `src/shared/python/anthropometrics/estimators/_humanoid_expansion.py` (lines 145-160, 282-296)
- `src/shared/python/humanoid_character_builder/core/anthropometry.py`
- `src/shared/python/motion_matching/anthropometric_geometry.py` (lines 236-243)
- `tests/integration/anthropometrics/test_published_table_reproduction.py` (lines 115-132)

## Problem

The Zatsiorsky and Dempster estimators start from an eight-class table (head, trunk, upper arm, forearm, hand, thigh, shank, foot) and expand it to the model's segment set. The expansion keeps the table's centre-of-mass fraction and radii-of-gyration fractions but replaces the segment length with the model's own length. A radius of gyration given as a fraction of segment length is only valid for the length it was published with. Two cases are badly wrong:

1. The whole-trunk fractions are copied onto each of thorax, lumbar and pelvis, whose lengths are 0.170, 0.108 and 0.078 of stature instead of the whole trunk's 0.288 (Dempster table) or 0.328 (Zatsiorsky table). Inertia scales with length squared, so each part's inertia collapses, and the three parts together no longer reproduce the trunk.
2. Limb fractions are applied to lengths with different endpoints. The hand fractions belong to the wrist-to-third-metacarpal length (86 mm); they are applied to the wrist-to-fingertip model length (188 mm). Dempster/Winter foot and head fractions belong to malleolus-to-metatarsal and ear-canal-based lengths; they are applied to heel-to-toe and vertex-based lengths.

## Evidence

`_humanoid_expansion.py:145-160`:

```python
def _scaled_ratios(
    template: SegmentRatios,
    *,
    mass_ratio: float,
    length_ratio: float,
) -> SegmentRatios:
    """Copy published radii/CoM onto a derived mass and length."""
    return SegmentRatios(
        mass_ratio=mass_ratio,
        length_ratio=length_ratio,
        com_proximal_ratio=template.com_proximal_ratio,
        gyration_sagittal=template.gyration_sagittal,
        gyration_transverse=template.gyration_transverse,
        gyration_longitudinal=template.gyration_longitudinal,
    )
```

`_humanoid_expansion.py:282-296`:

```python
        "thorax": _scaled_ratios(
            trunk,
            mass_ratio=thorax_mass,
            length_ratio=_GEOM["thorax"][0],
        ),
        "lumbar": _scaled_ratios(
            trunk,
            mass_ratio=lumbar_mass,
            length_ratio=_GEOM["lumbar"][0],
        ),
        "pelvis": _scaled_ratios(
            trunk,
            mass_ratio=pelvis_mass,
            length_ratio=_GEOM["pelvis"][0],
        ),
```

`_base.py:114-116` then computes `ix = mass * (float(ratios.gyration_sagittal) * length) ** 2` (and likewise `iy`, `iz`).

Reproduction (`../evidence/UD-K/anthro_check.py.txt`, subject 1.741 m, 73 kg, male; ratios are estimator output divided by the matching de Leva Table 4 row):

```
=== zatsiorsky: total mass 73.0000 kg
segment                m       L     com       Ixx       Iyy       Izz | ratio to de Leva row (L, com, Ixx, Iyy, Izz)
pelvis             6.805  0.1358  0.0698   0.01350   0.01175   0.00358 |  0.93  0.78   0.21   0.22   0.06
lumbar             9.625  0.1880  0.0966   0.03661   0.03186   0.00972 |  0.87  1.00   0.28   0.39   0.08
thorax            14.420  0.2960  0.1521   0.13590   0.11828   0.03608 |  1.22  1.24   0.78   1.69   0.24
left_hand          0.445  0.1880  0.1485   0.00621   0.00414   0.00253 |  2.18  2.18   4.76   4.76   4.76
sum Izz(pelvis+lumbar+thorax) = 0.0494 kg m^2 ; de Leva whole-trunk Izz = 0.3298 ; ratio 0.150

=== dempster: total mass 73.0000 kg
thorax            15.038  0.2960  0.1480   0.32933   0.32933   0.19022 |  1.22  1.21   1.89   4.71   1.29
head               5.548  0.2429  0.1054   0.08018   0.08018   0.02906 |  1.00  0.87   2.92   2.70   1.43
left_foot          1.058  0.2646  0.1135   0.01672   0.01672   0.00114 |  1.03  1.00   3.80   4.18   1.11
sum Izz(pelvis+lumbar+thorax) = 0.2692 kg m^2 ; de Leva whole-trunk Izz = 0.3298 ; ratio 0.816
```

The test that is meant to guard this, `test_published_table_reproduction.py`, builds its "published" reference by calling the function under test (`:131` `expanded_sr, name_map = expand_coarse_table_to_humanoid(coarse_sr)`) and recovers the radius as `sqrt(I / m) / seg.length_m` with the estimator's own length (`:303-305`). It can only detect an arithmetic slip, never a wrong length.

## Why It Is Wrong

`I = m (k L)^2` with `k` a fraction of the published length `L_pub`. Replacing `L_pub` by `L_model` multiplies `I` by `(L_model / L_pub)^2`. For the trunk about its long axis the inertia does not depend on length at all (it is set by width and depth), so three parts of one rigid trunk must add up to the whole: `sum(I_long,parts) = I_long,trunk`. With the whole-trunk longitudinal fraction 0.169 applied to part lengths, `sum = 0.169^2 * (m_t L_t^2 + m_l L_l^2 + m_p L_p^2)`, which is 15 % of `0.169^2 * m L^2` for the model's proportions. For the hand, de Leva lists two rows: WJC–MET3 (86.2 mm, CoM 79.00 %, radii 62.8/51.3/40.1 %) and WJC–DAC3 (187.9 mm, CoM 36.24 %, radii 28.8/23.5/18.4 %). The model length 0.108 × stature = 188 mm is the DAC3 length, so the MET3 fractions put the hand's centre of mass at 149 mm (beyond the knuckles; the correct value is 68 mm) and inflate inertia by `(187.9 / 86.2)^2 = 4.75`.

## Impact

Anyone selecting "zatsiorsky" or "dempster" in `anthropometrics/pipeline.py` (`EstimatorName`) or in `anthropometrics/ui/calibration_dialog.py` gets a subject whose trunk resists axial rotation 6.7 times less than the de Leva subject (Zatsiorsky), whose hand centre of mass is 8 cm too distal with 4.8 times the inertia, and whose foot, head and thorax transverse inertias are 2.7–4.7 times too large (Dempster). Those tensors are written to URDF, MJCF, OpenSim and Simscape documents by the engine adapters. Trunk axial inertia is the dominant inertial term of a golf swing; an error of this size changes every simulated torque and energy figure derived from such a subject.

## Fix Specification

1. In `_humanoid_expansion.py`, stop passing `trunk` as the template for `thorax`, `lumbar` and `pelvis`. Build the three trunk parts from part-specific fractions:
   - Take centre-of-mass and gyration fractions for the parts from the de Leva rows through `body_segment_parameters.de_leva_1996` (`upt_cerv_xyph`, `mpt_xyph_omph`, `lpt_omph_midh`), exactly as `humanoid_character_builder/core/anthropometry.py::DE_LEVA_SOURCE_ROWS` does, and record `"trunk_part_inertia_source": "de Leva 1996 Table 4 UPT/MPT/LPT"` in the estimator's provenance. Neither Dempster nor the eight-class Zatsiorsky table publishes part radii, so this borrowing must be declared, not hidden.
   - Express each fraction relative to the length it is applied to: `k_model = k_row * L_row / L_model`, where `L_row` is the row length scaled to the subject (`row.length_m * height / reference_stature`) and `L_model = _GEOM[piece][0] * height`. Do the same for the centre-of-mass fraction (`c_model = c_row * L_row / L_model`, measured from the same end as the row origin).
2. After building the three parts, rescale their three radii by one common factor per axis so that the parts reproduce the coarse table's whole-trunk moments about the trunk centre of mass (parallel-axis theorem along the long axis for the two transverse axes; plain sum for the long axis). Implement this as a helper `_match_trunk_moments(parts, trunk, height)` and unit-test it.
3. For limb, head, hand and foot classes, add an explicit `published_length_ratio` (or `published_length_m` with `reference_stature_m`) to each class in both JSON files, naming the endpoint pair (`"endpoints": "WJC-MET3"` and so on). In `_scaled_ratios`, convert fractions with `k_model = k_pub * L_pub / L_model` and `c_model = c_pub * L_pub / L_model` whenever the published and model lengths differ. For the hand, switch the Zatsiorsky class to the WJC–DAC3 row if the model length stays wrist-to-fingertip.
4. Change `tests/integration/anthropometrics/test_published_table_reproduction.py` so the reference never comes from `expand_coarse_table_to_humanoid`. Compare absolute inertia (`kg m^2`) and absolute centre-of-mass distance (`m`) against values computed directly from the published row and its published length.
5. Do not widen `_PUBLISHED_TOL`, and do not "fix" the conservation failure by scaling masses. The repository already contains the correct treatment of a split segment in `motion_matching/anthropometric_geometry.py:236-243` (the longitudinal radius is divided by the length share so that the parts sum to the whole); reuse that reasoning rather than inventing a second rule.
6. Update the estimator docstrings and `anthropometrics/ui` help text to state which quantities are published and which are borrowed. Add a change fragment (`python3 shared_scripts/changes_fragment.py new ...`).

## Tests to Add

- `tests/unit/anthropometrics/estimators/test_trunk_inertia_conservation.py::test_trunk_parts_reproduce_whole_trunk_longitudinal_inertia` — for `ZatsiorskyEstimator` and `DempsterEstimator` at (1.741 m, 73 kg, "M"): `sum(Izz of thorax, lumbar, pelvis)` equals `m_trunk * (k_long * L_trunk)^2` from the coarse table within 2 % (closed form).
- Same file, `::test_trunk_parts_reproduce_whole_trunk_transverse_inertia` — parallel-axis sum about the combined centre of mass equals the coarse-table transverse moments within 5 %.
- `tests/unit/anthropometrics/estimators/test_zatsiorsky.py::test_hand_com_and_inertia_match_published_row` — hand centre of mass within 5 mm of `0.7900 * 0.0862 m` (MET3 row) or `0.3624 * 0.1879 m` (DAC3 row) from the wrist, and `Ixx` within 5 % of `m * (0.628 * 0.0862)^2`, for the reference subject.
- `tests/unit/anthropometrics/estimators/test_dempster.py::test_foot_and_head_inertia_use_published_lengths` — expected values from Winter (2009) Table 4.1 fractions and the endpoint lengths recorded in the JSON.

## Acceptance Criteria

- [ ] `../evidence/UD-K/anthro_check.py.txt` (or the new unit test) reports `sum Izz(pelvis+lumbar+thorax)` within 5 % of the whole-trunk value for all three estimators.
- [ ] Zatsiorsky hand centre of mass and inertia are within 5 % of the published row at the reference subject.
- [ ] No test derives its expected value from `expand_coarse_table_to_humanoid`.
- [ ] Both JSON tables name the endpoint pair and published length of every class.
- [ ] Mass closure to the subject mass is unchanged.

## Size and Dependencies

M (about 250 lines including tests and JSON metadata). Do UD-K-02 first or in the same PR series, because the axis meaning of the first two radii must be settled before moments are matched. UD-K-07 and UD-K-14 (table provenance) touch the same JSON files and should follow in a separate PR.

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
