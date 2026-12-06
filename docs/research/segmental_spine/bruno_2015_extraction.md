# Bruno 2015 Supplemental Table 2 Extraction

Issue: D-sorganization/UpstreamDrift#12737 (SPN-0b), Bruno 2015 supplement
slice. Extraction date: 2026-12-05.

This file transcribes Supplemental Table 2 only. Fujii, Pearcy, and Wilke
material stays in `data_extraction.md` and is unchanged here.

## Citation

Alexander G. Bruno, Mary L. Bouxsein, and Dennis E. Anderson. Development
and Validation of a Musculoskeletal Model of the Fully Articulated
Thoracolumbar Spine and Rib Cage. Journal of Biomechanical Engineering
137(8):081003, August 2015.

## DOI

10.1115/1.4030408 (PMC5101035).

## Table and Page

| Field | Value |
| --- | --- |
| Table | Supplemental Table 2 |
| Page | page 50 |
| File | `Supplementary_Material_BIO-14-1531Tab1-4.pdf`, page 2 of that PDF |
| Archive | `Supplementary_Material_BIO-14-1531.zip` with PMC5101035 |
| Main-text pointer | 081003-2, section 2.1 |

The running footer on the supplement page is `Bruno BIO-14-1531 50`. The
main text on 081003-2 states that the distribution of movement at each
intervertebral joint is presented in Supplemental Table 2.

## Transcribed Dimensionless Ratios

Unit: dimensionless ratio. The page prints three decimal places and no unit
symbol. Rows are intervertebral levels from T1/T2 through L5/S1. Columns are
the left-to-right order on the page: axial rotation, lateral bending, then
flexion/extension.

verified_from_primary: true

| Level | Axial Rotation | Lateral Bending | Flexion/Extension |
| --- | ---: | ---: | ---: |
| T1/T2 | 0.046 | 0.057 | 0.053 |
| T2/T3 | 0.062 | 0.053 | 0.053 |
| T3/T4 | 0.054 | 0.057 | 0.053 |
| T4/T5 | 0.062 | 0.037 | 0.053 |
| T5/T6 | 0.070 | 0.033 | 0.053 |
| T6/T7 | 0.074 | 0.045 | 0.066 |
| T7/T8 | 0.089 | 0.070 | 0.079 |
| T8/T9 | 0.097 | 0.053 | 0.079 |
| T9/T10 | 0.105 | 0.066 | 0.079 |
| T10/T11 | 0.101 | 0.074 | 0.118 |
| T11/T12 | 0.050 | 0.094 | 0.158 |
| T12/L1 | 0.019 | 0.090 | 0.158 |
| L1/L2 | 0.029 | 0.051 | 0.300 |
| L2/L3 | 0.031 | 0.068 | 0.247 |
| L3/L4 | 0.038 | 0.066 | 0.211 |
| L4/L5 | 0.038 | 0.049 | 0.147 |
| L5/S1 | 0.036 | 0.037 | 0.068 |

```json
{"source_id":"bruno2015","table_id":"B2_per_joint_coupling_supplemental_table_2","verified_from_primary":true,"locator":"Supplemental Table 2, supplementary material BIO-14-1531, page 50","access_channel":"primary_pdf_text","unit":"dimensionless ratio","rows":[
{"level":"T1/T2","axial_rotation":0.046,"lateral_bending":0.057,"flexion_extension":0.053},
{"level":"T2/T3","axial_rotation":0.062,"lateral_bending":0.053,"flexion_extension":0.053},
{"level":"T3/T4","axial_rotation":0.054,"lateral_bending":0.057,"flexion_extension":0.053},
{"level":"T4/T5","axial_rotation":0.062,"lateral_bending":0.037,"flexion_extension":0.053},
{"level":"T5/T6","axial_rotation":0.070,"lateral_bending":0.033,"flexion_extension":0.053},
{"level":"T6/T7","axial_rotation":0.074,"lateral_bending":0.045,"flexion_extension":0.066},
{"level":"T7/T8","axial_rotation":0.089,"lateral_bending":0.070,"flexion_extension":0.079},
{"level":"T8/T9","axial_rotation":0.097,"lateral_bending":0.053,"flexion_extension":0.079},
{"level":"T9/T10","axial_rotation":0.105,"lateral_bending":0.066,"flexion_extension":0.079},
{"level":"T10/T11","axial_rotation":0.101,"lateral_bending":0.074,"flexion_extension":0.118},
{"level":"T11/T12","axial_rotation":0.050,"lateral_bending":0.094,"flexion_extension":0.158},
{"level":"T12/L1","axial_rotation":0.019,"lateral_bending":0.090,"flexion_extension":0.158},
{"level":"L1/L2","axial_rotation":0.029,"lateral_bending":0.051,"flexion_extension":0.300},
{"level":"L2/L3","axial_rotation":0.031,"lateral_bending":0.068,"flexion_extension":0.247},
{"level":"L3/L4","axial_rotation":0.038,"lateral_bending":0.066,"flexion_extension":0.211},
{"level":"L4/L5","axial_rotation":0.038,"lateral_bending":0.049,"flexion_extension":0.147},
{"level":"L5/S1","axial_rotation":0.036,"lateral_bending":0.037,"flexion_extension":0.068}
]}
```

## Arithmetic Check of the Printed Ratios

These totals are the sum of the cells above. The supplement page does not
print them.

| Group | Axial Rotation | Lateral Bending | Flexion/Extension |
| --- | ---: | ---: | ---: |
| All 17 levels | 1.001 | 1.000 | 1.975 |
| T1/T2 through T12/L1 | 0.829 | 0.729 | 1.002 |
| L1/L2 through L5/S1 | 0.172 | 0.271 | 0.973 |

## Verification

verified_from_primary: true

The ratios were read from the primary supplement PDF text. Word positions on
page 50 place axial rotation near the left number column, lateral bending in
the middle column, and flexion/extension in the right column. No value was
estimated, interpolated, or taken from a citing paper or from a SimTK model
file.
