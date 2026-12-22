---
issue: 17074
summary: "Trunk parts carry de Leva part-row inertia; gyration axis meaning pinned; coarse tables declare endpoint and published length"
---

# 17074 — Trunk-Part Inertia, Gyration-Axis Meaning and Published-Length Validation

## What Changed

- `anthropometrics/estimators/_humanoid_expansion.py`: thorax, lumbar and pelvis
  are built from the de Leva (1996) Table 4 part rows (`upt_cerv_xyph`,
  `mpt_xyph_omph`, `lpt_omph_midh`) instead of copying the whole-trunk centre of
  mass and radii onto part lengths of 0.170/0.108/0.078 stature. A gyration or
  centre-of-mass fraction is a fraction of the length it was printed with, so
  each part keeps the printed distance in metres (`k_part = k_row * L_row /
  L_part`). Mass partitioning is unchanged, so mass closure is unchanged.
- `anthropometrics/estimators/ratios/*.json`: the Zatsiorsky hand row carries the
  wrist-to-third-fingertip fractions (`WJC-DAC3`, 187.9 mm) that match its
  0.108-stature length; both tables declare `endpoints` and
  `published_length_ratio` per class and `trunk_part_inertia_source` at the top.
- `anthropometrics/estimators/_json_loader.py`: a coarse table must declare the
  borrowed trunk-part inertia source; each row's declared published length must
  match the length its fractions are applied to, and every ratio must lie in
  its physical bounds (a gyration fraction is at most 1, a centre-of-mass
  fraction strictly between 0 and 1).
- Axis meaning (UD-K-02): `SegmentRatios`, `SegmentAnthropometry`,
  `get_segment_inertia` and `SegmentProperties` now state the segment frame
  (`+z` distal along the long axis, `+x` anterior, `+y` subject's right; foot: `+z` heel to toe, `+x` dorsal) and that
  `gyration_sagittal` is the radius about the anteroposterior axis, which is
  what the printed trunk rows require when read back as widths and depths.

## Numbers at the Reference Subject (1.741 m, 73 kg, Male)

| quantity | before | after | source |
| --- | --- | --- | --- |
| Zatsiorsky `sum Izz(thorax+lumbar+pelvis)` | 0.0494 kg m² | 0.3304 kg m² | de Leva CERV-MIDH 0.3298 |
| Zatsiorsky hand CoM from wrist | 0.1485 m | 0.0681 m | WJC-DAC3 0.3624 × 0.1879 |
| Zatsiorsky hand `Ixx` | 0.00621 kg m² | 0.00132 kg m² | `m (0.288 × 0.1879)²` |

## Deliberately Not Taken

- The per-axis common rescale to the coarse trunk's own moments (UD-K-01 step 2)
  is not representable for these part lengths: for Zatsiorsky the required
  transverse numerator is negative (the model's part separation already carries
  0.0047 of the 0.0044 target), and for Dempster a single factor of 2.08 would
  push part gyration fractions past 1. The parts therefore use the sourced part
  rows, and the axial result lands within 1 % of de Leva's whole trunk.
- `motion_matching.anthropometry.inertia_about_axis` (UD-K-02 step 3) changes
  model inertia and every pinned `anthropometry_sha256` and golden receipt; the
  audit itself asks for a separate PR.

## Tests

- `tests/unit/anthropometrics/estimators/test_trunk_inertia_conservation.py`
- `tests/unit/anthropometrics/estimators/test_gyration_axis_semantics.py`
- `tests/unit/anthropometrics/estimators/test_published_table_metadata.py`
