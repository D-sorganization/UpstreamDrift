# Primary Data Extraction for the Segmental Spine Epic

Issue: D-sorganization/UpstreamDrift#12737 (SPN-0b), part of epic #12735.
Extraction date: 2026-10-15.

## Scope and Rules

- A table carries `verified_from_primary: true` only when the number was read
  in the primary publication text (full text or abstract of the paper itself).
  Numbers known only from reviews, citing papers or abstracts of other works
  are `false`.
- Nothing here is estimated or interpolated. Missing items are listed under
  Owner Action: Primary PDFs Needed.
- Access channel: Wilke 1999 was read from the primary PDF text (extracted
  with `pdftotext`). Fujii 2007 and Bruno 2015 were read from the PMC HTML
  full text through a web-fetch tool that returns model-assisted extractions;
  the Fujii results text was extracted twice with identical numbers. Re-check
  those two against the PDF when convenient (see Owner Action).
- Each JSON block has the keys `source_id`, `table_id`, `locator`,
  `access_channel`, `verified_from_primary`, `rows`. The Fujii Table 1
  author block also has `pages` (the article span printed on the page that
  was read) and `page_leaf` (`null` until a PDF leaf page is read).
  `locator` names the table, figure, section or page the numbers were read
  from. `access_channel`
  is one of `primary_pdf_text`, `primary_html_full_text`, `primary_abstract`,
  `secondary` or `not_accessed`. A verified block needs rows and a primary
  channel, and a block with no rows is `not_accessed`
  (`tests/shared/python/spine/test_data_extraction_citations.py`). A block
  whose numbers are kept in a sibling file names that file in `rows_in` and
  leaves `rows` empty, so no table is copied by hand twice.

## Source Index

| source_id | Citation | DOI |
|---|---|---|
| bruno2015 | Bruno AG, Bouxsein ML, Anderson DE. Development and validation of a musculoskeletal model of the fully articulated thoracolumbar spine and rib cage. J Biomech Eng 137(8):081003 (2015). PMC5101035 | 10.1115/1.4030408 |
| pearcy1984 | Pearcy MJ, Tibrewal SB. Axial rotation and lateral bending in the normal lumbar spine measured by three-dimensional radiography. Spine 9(6):582-587 (1984) | 10.1097/00007632-198409000-00008 |
| fujii2007 | Fujii R, Sakaura H, Mukai Y, Hosono N, Ishii T, Iwasaki M, Yoshikawa H, Sugamoto K. Kinematics of the lumbar spine in trunk rotation: in vivo three-dimensional analysis using magnetic resonance imaging. Eur Spine J 16(11):1867-1874 (2007). PMC2223353 | 10.1007/s00586-007-0373-3 |
| wilke1999 | Wilke HJ, Neef P, Caimi M, Hoogland T, Claes LE. New in vivo measurements of pressures in the intervertebral disc in daily life. Spine 24(8):755-762 (1999) | 10.1097/00007632-199904150-00005 |
| hosea1990 | Hosea TM, Gatt CJ, Galli KM. Biomechanical analysis of the golfer's back. In: Cochran AJ, ed. Science and Golf. London: E and FN Spon; 1990 | none |
| lim2012 | Lim YT, Chow JW, Chae WS. Lumbar spinal loads and muscle activity during a golf swing. Sports Biomech 11(2):197-211 (2012) | 10.1080/14763141.2012.670662 |
| sugaya1999 | Sugaya H, Tsuchiya A, Moriya H. Low back injury in elite and professional golfers: an epidemiologic and radiographic study. In: Farrally MR, Cochran AJ, eds. Science and Golf III. Human Kinetics; 1999 | none |
| wu2002 | Wu G, Siegler S, Allard P, Kirtley C, Leardini A, Rosenbaum D, Whittle M, D'Lima DD, Cristofolini L, Witte H, Schmid O, Stokes I. ISB recommendation on definitions of joint coordinate system of various joints for the reporting of human joint motion, part I: ankle, hip, and spine. J Biomech 35(4):543-548 (2002) | 10.1016/s0021-9290(01)00222-6 |

Author lists, DOIs, venues, volumes, issues and pages for pearcy1984,
fujii2007, wilke1999 and wu2002 match the publishers' Crossref DOI records
(api.crossref.org, queried 2026-11-06). Crossref confirms citations only; it
does not change any table's `verified_from_primary` flag.

Correction to the brief: "Sutcliffe et al. 2008" crunch factor could not be
found. The crunch factor is attributed in the literature to Sugaya et al.
(1997/1999) and was tested by Cole and Grimshaw (2014, Spine J). Wu "2005"
Part II is the upper limb; the spine recommendation is the 2002 Part I paper.

## Bruno 2015

Source key: `bruno2015`.

### Table B1: Regional Motion Split (Main Text, Section 2.1)

Share of the spine contribution to total trunk motion, lumbar versus thoracic.
Cited by the paper to White and Panjabi, Wong, Fujimori 2013, Rozumalski
(lateral bending) and Fujii 2007, Fujimori 2012 (axial rotation).

| Axis | Lumbar (%) | Thoracic (%) |
|---|---|---|
| Flexion/extension | 51 | 49 |
| Lateral bending | 27 | 73 |
| Axial rotation | 17 | 83 |

Lumbopelvic ratio (lumbar flexion over pelvic flexion) falls from about 2.5 to
1.0 across trunk flexion (Supplemental Table 1; source Tafazzol et al.).

verified_from_primary: true (main text only)

```json
{"source_id":"bruno2015","table_id":"B1_regional_split","locator":"Main text, Section 2.1 (lumbopelvic ratio: Supplemental Table 1 as cited in the main text)","access_channel":"primary_html_full_text","verified_from_primary":true,"rows":[
{"axis":"flexion_extension","lumbar_pct":51,"thoracic_pct":49},
{"axis":"lateral_bending","lumbar_pct":27,"thoracic_pct":73},
{"axis":"axial_rotation","lumbar_pct":17,"thoracic_pct":83},
{"axis":"lumbopelvic_ratio_flexion","start":2.5,"end":1.0}]}
```

### Table B2: Per-Joint Coupling Ratios T1-L5 (Supplemental Table 2)

Read from the primary supplement PDF (PR #16298). The ratios for T1/T2
through L5/S1 on three axes are kept in one place only,
[`bruno_2015_extraction.md`](bruno_2015_extraction.md), which
`tests/shared/python/spine/test_bruno_2015_extraction.py` locks. This entry
names that file in `rows_in` and holds no second copy of the numbers.

The axial rotation and lateral bending columns each sum to 1 and reproduce
the Table B1 lumbar shares (17 and 27 percent). The flexion/extension column
sums to about 2: the thoracic levels sum to about 1, but the five lumbar
levels sum to 0.973, more than three-decimal rounding explains. The page
does not say how that column is normalised, so the per-level coupling law
stays pending (`bruno2015_per_level` in `src/config/spine_coupling_laws.json`).

verified_from_primary: true

```json
{"source_id":"bruno2015","table_id":"B2_per_joint_coupling_supplemental_table_2","locator":"Supplemental Table 2, supplementary material BIO-14-1531, page 50","access_channel":"primary_pdf_text","verified_from_primary":true,"rows_in":"bruno_2015_extraction.md","rows":[]}
```

### Table B3: Model Conventions Stated in the Main Text

| Item | Value |
|---|---|
| Intervertebral joints | Ball joints, L5/S1 to T1/T2, centre at disc geometric centre |
| Head and neck | One lumped body on T1 by a ball joint |
| Hip | Pin joint, one DOF (pelvic tilt) |
| Costovertebral joints | Pin joints |
| T1-T12 Cobb angle | 50 deg (kyphosis) |
| L1-L5 Cobb angle | -43 deg (lordosis) |
| Muscle strength | 100 N/cm^2 (shoulder groups 140 N/cm^2) |

The paper gives no explicit axis or sign definitions beyond these. verified_from_primary: true

```json
{"source_id":"bruno2015","table_id":"B3_model_conventions","locator":"Main text, model description","access_channel":"primary_html_full_text","verified_from_primary":true,"rows":[
{"item":"t1_t12_cobb_deg","value":50},
{"item":"l1_l5_cobb_deg","value":-43},
{"item":"muscle_specific_tension_N_per_cm2","value":100},
{"item":"shoulder_muscle_specific_tension_N_per_cm2","value":140}]}
```

### Table B4: Validation Task Definitions (Bruno Table 3)

| Study | Subjects | Measure | Activities |
|---|---|---|---|
| Andersson | 3 F | L3/L4 IDP, T4 EMG | Lumbar flexion 10-50 deg, 10.2 kg per hand |
| Polga | 4 M, 2 F | T6-T7 to T10-T11 IDP | Standing, flexion, extension, rotation, lateral bending, weighted arm positions |
| Rohlmann | 2 M | L1 implant load | Standing, flexion, extension, rotation, lateral bending, arm elevation and abduction |
| Sato | 8 M | L4/L5 IDP | Standing, 30 deg flexion, 15 deg extension |
| Schultz | 3 F, 1 M | L3/L4 IDP, L1-L5 EMG | Standing, arm positions, 8 kg, 30 deg flexion |
| Takahashi | 3 M | L4/L5 IDP, L3 EMG | 0-30 deg flexion, with and without 5 kg per hand |
| Wilke | 1 M | L4/L5 IDP | Standing, 20 kg loads, 30 and 90 deg flexion, extension, rotation, lateral bending |

verified_from_primary: true (sex split of Polga and Schultz cohorts: the
extraction printed "W" for women; treat as F).

```json
{"source_id":"bruno2015","table_id":"B4_validation_tasks","locator":"Table 3","access_channel":"primary_html_full_text","verified_from_primary":true,"rows":[
{"study":"Andersson","n":3,"measure":["IDP_L3L4","EMG_T4"],"task":"lumbar flexion 10-50 deg, 10.2 kg per hand"},
{"study":"Polga","n":6,"measure":["IDP_T6T7_to_T10T11"],"task":"standing, flexion, extension, rotation, lateral bending, weighted arms"},
{"study":"Rohlmann","n":2,"measure":["L1_implant_load"],"task":"standing, flexion, extension, rotation, lateral bending, arm elevation/abduction"},
{"study":"Sato","n":8,"measure":["IDP_L4L5"],"task":"standing, 30 deg flexion, 15 deg extension"},
{"study":"Schultz","n":4,"measure":["IDP_L3L4","EMG_L1_L5"],"task":"standing, arm positions, 8 kg, 30 deg flexion"},
{"study":"Takahashi","n":3,"measure":["IDP_L4L5","EMG_L3"],"task":"0-30 deg flexion, 0 or 5 kg per hand"},
{"study":"Wilke","n":1,"measure":["IDP_L4L5"],"task":"standing, 20 kg, 30 and 90 deg flexion, extension, rotation, lateral bending"}]}
```

### Table B5: Reported Model Outputs

| Output | Metric | Value |
|---|---|---|
| IDP lumbar (Fig. 4) | r | 0.91 |
| IDP lumbar | slope 95% CI | 0.767 to 1.096 |
| IDP lumbar | intercept 95% CI | -0.205 to 0.147 |
| IDP thoracic | r | 0.87 |
| IDP thoracic | slope 95% CI | 0.989 to 1.966 |
| IDP thoracic | intercept 95% CI | -1.178 to 0.178 |
| L1 vertebral load (Fig. 5) | r | 0.88 (0.97 excluding extension) |
| L1 extension | model vs measured, percent of standing | 114 vs 42 |
| L1 extension sensitivity | 5 deg / 30 deg | 94% / 137% |
| Erector spinae EMG (Fig. 6) | r | 0.98 (T4), 0.98 (L3), 0.91 (L1-L5) |

IDP model definition (Eq. 2): IDP = F_C / CSA_vert x 0.66, with 0.66 a
lumbar-derived correction applied to thoracic levels as well. Units of IDP in
Fig. 4 were not stated in the retrieved text (MPa is the evident unit but is
not read here). verified_from_primary: true

```json
{"source_id":"bruno2015","table_id":"B5_model_outputs","locator":"Figs. 4-6 and Eq. 2","access_channel":"primary_html_full_text","verified_from_primary":true,"rows":[
{"output":"idp_lumbar","r":0.91,"slope_ci95":[0.767,1.096],"intercept_ci95":[-0.205,0.147]},
{"output":"idp_thoracic","r":0.87,"slope_ci95":[0.989,1.966],"intercept_ci95":[-1.178,0.178]},
{"output":"l1_vertebral_load","r":0.88,"r_excluding_extension":0.97,"slope_ci95":[0.302,1.044],"intercept_ci95":[-4.312,101.634]},
{"output":"l1_extension_pct_of_standing","model":114,"measured":42,"model_at_5deg":94,"model_at_30deg":137},
{"output":"emg_erector_spinae","r_T4":0.98,"r_L3":0.98,"r_L1_L5":0.91},
{"output":"idp_conversion_factor","value":0.66}]}
```

The vertebral body load comparison also appears in Bruno Table 2 (muscle CSA
and moment-arm RMSE); that table is irrelevant to the kinematic distribution
and is not transcribed.

## Pearcy and Tibrewal 1984

Source key: `pearcy1984`.

Primary text not accessible (Lippincott paywall; PubMed fetch returned only a
cookie page). The 1985 monograph (Pearcy, Acta Orthop Scand Suppl 212) is open
at actaorthop.org but is a scanned bitmap with no text layer; it is a
different publication and would need OCR, so it is not used here.

### Table P1: Per-Level Axial Rotation and Coupled Lateral Bend, L1-S1

Not transcribed. verified_from_primary: false

```json
{"source_id":"pearcy1984","table_id":"P1_axial_rotation_coupled_bend","locator":"Per-level tables of the full text (not read; table number unknown)","access_channel":"not_accessed","verified_from_primary":false,"rows":[]}
```

Fujii 2007 Table 1 prints Pearcy rows beside the authors' own rows. Those
Pearcy cells are a citing reproduction, not the Pearcy primary, so they stay
out of the verified Fujii block and P1 stays empty.

## Fujii 2007

Source key: `fujii2007`.

Results text, n = 10 healthy volunteers (6 men, 4 women per the extraction),
3D MRI, trunk rotated 45 deg, mean +/- SD, degrees. Axial rotation is per
side. Coupled flexion positive = flexion. Coupled lateral bending negative =
opposite to the trunk rotation, positive = same direction. Segment-level
rotation in the paper is relative to neutral for each vertebra pair.

### Table F1: Per-Segment Motion at 45 Degrees of Trunk Rotation

| Segment | Axial rotation (deg) | Coupled flexion (deg) | Coupled lateral bending (deg) |
|---|---|---|---|
| T12/L1 | 1.2 +/- 0.4 | -0.1 +/- 0.4 (within error) | +0.9 +/- 0.3 |
| L1/2 | 1.3 +/- 0.5 | 0.8 +/- 0.6 | -1.6 +/- 0.7 |
| L2/3 | 1.4 +/- 0.3 | 1.0 +/- 0.8 | -3.0 +/- 1.0 |
| L3/4 | 1.7 +/- 0.6 | 1.3 +/- 0.5 | -3.4 +/- 0.9 |
| L4/5 | 1.7 +/- 0.6 | 0.9 +/- 0.6 | -1.6 +/- 0.9 |
| L5/S1 | 1.6 +/- 0.7 | 1.9 +/- 1.6 | +0.6 +/- 0.6 |

Meaning: coupled lateral bend reverses sign across the lumbar spine (opposite
to rotation L1-L5, same direction at the thoracolumbar and lumbosacral ends),
and coupled flexion is positive from L1/2 to L5/S1. These prose means are not
the same numbers as Table 1 below; both were read and neither was adjusted to
match the other. verified_from_primary: true (PMC full text; PDF re-check
recommended).

```json
{"source_id":"fujii2007","table_id":"F1_45deg_trunk_rotation","locator":"Results text (not Table 1)","access_channel":"primary_html_full_text","verified_from_primary":true,"unit":"deg","n":10,"rows":[
{"segment":"T12/L1","axial_rotation":[1.2,0.4],"coupled_flexion":[-0.1,0.4],"coupled_lateral_bend":[0.9,0.3]},
{"segment":"L1/2","axial_rotation":[1.3,0.5],"coupled_flexion":[0.8,0.6],"coupled_lateral_bend":[-1.6,0.7]},
{"segment":"L2/3","axial_rotation":[1.4,0.3],"coupled_flexion":[1.0,0.8],"coupled_lateral_bend":[-3.0,1.0]},
{"segment":"L3/4","axial_rotation":[1.7,0.6],"coupled_flexion":[1.3,0.5],"coupled_lateral_bend":[-3.4,0.9]},
{"segment":"L4/5","axial_rotation":[1.7,0.6],"coupled_flexion":[0.9,0.6],"coupled_lateral_bend":[-1.6,0.9]},
{"segment":"L5/S1","axial_rotation":[1.6,0.7],"coupled_flexion":[1.9,1.6],"coupled_lateral_bend":[0.6,0.6]}]}
```

(Each pair is [mean, SD].)

### Table F-Table1: Author Coupling Rows

Fujii Table 1, caption "Ranges of motion in axial rotation (AR) in Normal
subject or cadaveric specimens from literature". Read from the PMC HTML of
the paper (PMC2223353) on 2026-12-06. The same page's citation line is
"Eur Spine J. 2007 Jun 5;16(11):1867-1874", and the publisher XML record
(`efetch` db=pmc id=2223353) has `fpage` 1867 and `lpage` 1874. The HTML has
no printed page break, and the PDF request returned the PMC download
interstitial, which was not bypassed, so `page_leaf` is null.

Header order, one row of column names and no group header: Flex-ext, Left
AR, LB, Flex-ext, Right AR, LB. The first three columns are the left-rotation
group (the axial-rotation column is labelled Left AR) and the last three are
the right-rotation group (Right AR). Cells have no unit symbol; the Results
section that cites Table 1 is in degrees. Only the "Authors (2006)" rows are
transcribed. They are the paper's own in vivo measurements. Pearcy (1984)
and Panjabi (1994) rows in the same table are citing reproductions and are
not in this block. Two Panjabi cells print as "1,2 +/- 0.5" and "10. +/- 1.0";
they were not repaired and were not transcribed. Each pair below is
[mean, SD].

| Segment | Left FE | Left AR | Left LB | Right FE | Right AR | Right LB |
|---|---|---|---|---|---|---|
| Th12-L1 | -0.2 +/- 0.5 | 1.2 +/- 0.5 | -1.2 +/- 0.2 | -0.1 +/- 0.4 | -1.1 +/- 0.4 | 0.6 +/- 0.3 |
| L1-L2 | 0.7 +/- 0.5 | 1.2 +/- 0.6 | 1.6 +/- 0.7 | 0.8 +/- 0.7 | -1.3 +/- 0.5 | -1.7 +/- 0.7 |
| L2-L3 | 1.2 +/- 0.6 | 1.2 +/- 0.6 | 3.0 +/- 1.0 | 0.9 +/- 1.0 | -1.5 +/- 0.4 | -2.9 +/- 0.9 |
| L3-L4 | 1.3 +/- 0.6 | 1.5 +/- 0.6 | 3.8 +/- 1.0 | 1.2 +/- 0.5 | -1.9 +/- 0.6 | -2.9 +/- 0.8 |
| L4-L5 | 0.5 +/- 0.4 | 1.9 +/- 0.6 | 2.0 +/- 1.1 | 1.2 +/- 0.7 | -1.6 +/- 0.5 | -1.3 +/- 0.8 |
| L5-S1 | 1.7 +/- 1.6 | 1.6 +/- 0.6 | -0.7 +/- 0.6 | 2.1 +/- 1.5 | -1.7 +/- 0.9 | 0.5 +/- 0.7 |

verified_from_primary: true (PMC HTML of the primary paper; article span
only).

```json
{"source_id":"fujii2007","table_id":"F_table1_authors_coupling","locator":"Table 1, Eur Spine J 16(11) pages 1867-1874 (PMC HTML; no leaf page)","access_channel":"primary_html_full_text","verified_from_primary":true,"unit":"deg","pages":"1867-1874","page_leaf":null,"rows":[
{"segment":"Th12-L1","left_flexion_extension":[-0.2,0.5],"left_axial_rotation":[1.2,0.5],"left_lateral_bend":[-1.2,0.2],"right_flexion_extension":[-0.1,0.4],"right_axial_rotation":[-1.1,0.4],"right_lateral_bend":[0.6,0.3]},
{"segment":"L1-L2","left_flexion_extension":[0.7,0.5],"left_axial_rotation":[1.2,0.6],"left_lateral_bend":[1.6,0.7],"right_flexion_extension":[0.8,0.7],"right_axial_rotation":[-1.3,0.5],"right_lateral_bend":[-1.7,0.7]},
{"segment":"L2-L3","left_flexion_extension":[1.2,0.6],"left_axial_rotation":[1.2,0.6],"left_lateral_bend":[3.0,1.0],"right_flexion_extension":[0.9,1.0],"right_axial_rotation":[-1.5,0.4],"right_lateral_bend":[-2.9,0.9]},
{"segment":"L3-L4","left_flexion_extension":[1.3,0.6],"left_axial_rotation":[1.5,0.6],"left_lateral_bend":[3.8,1.0],"right_flexion_extension":[1.2,0.5],"right_axial_rotation":[-1.9,0.6],"right_lateral_bend":[-2.9,0.8]},
{"segment":"L4-L5","left_flexion_extension":[0.5,0.4],"left_axial_rotation":[1.9,0.6],"left_lateral_bend":[2.0,1.1],"right_flexion_extension":[1.2,0.7],"right_axial_rotation":[-1.6,0.5],"right_lateral_bend":[-1.3,0.8]},
{"segment":"L5-S1","left_flexion_extension":[1.7,1.6],"left_axial_rotation":[1.6,0.6],"left_lateral_bend":[-0.7,0.6],"right_flexion_extension":[2.1,1.5],"right_axial_rotation":[-1.7,0.9],"right_lateral_bend":[0.5,0.7]}]}
```

## Wilke 1999

Source key: `wilke1999`.

Single volunteer (male, 45 years, 70 kg, 1.68 m), transducer in the
non-degenerated L4-L5 nucleus, range to 3.5 MPa. Source: Table 1, page 757,
read from the primary PDF text.

### Table W1: L4-L5 Intradiscal Pressure by Posture and Task

| Position | Pressure (MPa) |
|---|---|
| Lying supine | 0.10 |
| Lying on the side | 0.12 |
| Lying prone | 0.11 |
| Lying prone, extended back, on elbows | 0.25 |
| Laughing heartily, lying laterally | 0.15 |
| Sneezing, lying laterally | 0.38 |
| Peaks by turning around | 0.70-0.80 |
| Relaxed standing | 0.50 |
| Standing, Valsalva maneuver | 0.92 |
| Standing, bent forward | 1.10 |
| Sitting relaxed, no backrest | 0.46 |
| Sitting actively straightening the back | 0.55 |
| Sitting with maximum flexion | 0.83 |
| Sitting bent forward, elbows supported | 0.43 |
| Sitting slouched into the chair | 0.27 |
| Standing up from a chair | 1.10 |
| Walking barefoot | 0.53-0.65 |
| Walking with tennis shoes | 0.53-0.65 |
| Jogging, hard street shoes | 0.35-0.95 |
| Jogging, tennis shoes | 0.35-0.85 |
| Climbing stairs, one at a time | 0.50-0.70 |
| Climbing stairs, two at a time | 0.30-1.20 |
| Walking down stairs, one at a time | 0.38-0.60 |
| Walking down stairs, two at a time | 0.30-0.90 |
| Lifting 20 kg, bent over, round back | 2.30 |
| Lifting 20 kg as taught in back school | 1.70 |
| Holding 20 kg close to the body | 1.10 |
| Holding 20 kg, 60 cm from the chest | 1.80 |
| Pressure increase during night (7 h) | 0.10-0.24 |

The abstract text also lists "sitting unsupported 0.46" and "nonchalant
sitting 0.3" (Table 1 gives 0.27 for slouched; the abstract rounds). The
30 and 90 degree flexion and rotation/lateral-bending tasks cited by Bruno
for this study are not rows of this Table 1 and were not located in the pages
read. verified_from_primary: true

```json
{"source_id":"wilke1999","table_id":"W1_intradiscal_pressure_L4L5","locator":"Table 1, page 757","access_channel":"primary_pdf_text","verified_from_primary":true,"unit":"MPa","rows":[
{"position":"lying_supine","value":0.10},
{"position":"lying_side","value":0.12},
{"position":"lying_prone","value":0.11},
{"position":"lying_prone_on_elbows","value":0.25},
{"position":"laughing_lying_lateral","value":0.15},
{"position":"sneezing_lying_lateral","value":0.38},
{"position":"turning_peaks","range":[0.70,0.80]},
{"position":"relaxed_standing","value":0.50},
{"position":"standing_valsalva","value":0.92},
{"position":"standing_bent_forward","value":1.10},
{"position":"sitting_relaxed_no_backrest","value":0.46},
{"position":"sitting_active_straight","value":0.55},
{"position":"sitting_max_flexion","value":0.83},
{"position":"sitting_forward_elbows_supported","value":0.43},
{"position":"sitting_slouched","value":0.27},
{"position":"standing_up_from_chair","value":1.10},
{"position":"walking","range":[0.53,0.65]},
{"position":"jogging_hard_shoes","range":[0.35,0.95]},
{"position":"jogging_tennis_shoes","range":[0.35,0.85]},
{"position":"stairs_up_one","range":[0.50,0.70]},
{"position":"stairs_up_two","range":[0.30,1.20]},
{"position":"stairs_down_one","range":[0.38,0.60]},
{"position":"stairs_down_two","range":[0.30,0.90]},
{"position":"lift_20kg_round_back","value":2.30},
{"position":"lift_20kg_back_school","value":1.70},
{"position":"hold_20kg_close","value":1.10},
{"position":"hold_20kg_60cm","value":1.80},
{"position":"night_increase_7h","range":[0.10,0.24]}]}
```

## Golf Lumbar Loads: Context Bands

### Table G1: Hosea 1990 L3-L4 (Secondary Citation Only)

Hosea, Gatt and Galli used a five iron, 4 professionals (mean age 37) and
4 amateurs (mean age 34). The numbers below come from a citing review
(PMC4335481) and web search snippets, not from the 1990 chapter.

| Quantity | Professional | Amateur |
|---|---|---|
| Compressive load L3-L4 (N) | 7584 | 6100 |
| Peak shear (N) | 329 | 596 |

The review equates these compressions with about 8 times body weight.
verified_from_primary: false

```json
{"source_id":"hosea1990","table_id":"G1_L3L4_loads","locator":"Citing review PMC4335481 and search snippets; 1990 chapter not read","access_channel":"secondary","verified_from_primary":false,"rows":[
{"group":"professional","compression_N":7584,"peak_shear_N":329},
{"group":"amateur","compression_N":6100,"peak_shear_N":596}]}
```

### Table G2: Lim, Chow and Chae 2012 L4-L5 (Abstract)

Five male collegiate golfers, 4-camera plus 2 force plates, EMG-assisted
optimization. Values are from the abstract of the paper itself.

| Quantity | Value |
|---|---|
| Peak compression (downswing) | greater than 6 BW |
| Peak anterior shear (follow-through) | approaching 1.6 BW |
| Peak medial shear (follow-through) | approaching 0.6 BW |

Body-weight multiples are as stated; no newton values are used (a 4,300 N /
882 N / -252 N set seen in a search snippet is from an earlier, different
paper and is not used). Tables and figures of the full paper were not read.
verified_from_primary: true (abstract only)

```json
{"source_id":"lim2012","table_id":"G2_L4L5_loads_abstract","locator":"Abstract","access_channel":"primary_abstract","verified_from_primary":true,"unit":"BW","rows":[
{"quantity":"peak_compression","value_gt":6.0},
{"quantity":"peak_anterior_shear","value_approx":1.6},
{"quantity":"peak_medial_shear","value_approx":0.6}]}
```

### Table G2-Table I: Lim, Chow and Chae 2012 L4-L5 Phase Loads (Full Text)

From the full-text PDF the owner supplied on 2026-12-15, Table I, p. 207.
The transcription was made by the OpenBot lane from that PDF and posted on
issue #12737 the same day; this entry copies it. Five male NCAA Division I
right-handed golfers (19.4 ± 0.9 yr, 1.84 ± 0.07 m, 74 ± 8 kg), own drivers,
one best swing of ten each (pp. 198-200). Loads act on the L4-L5 disc in the
L5 local frame (Z right, X forward, Y up), from a 44-muscle EMG-assisted
optimisation model (pp. 201-203).

Values are mean ± SD across subjects in body weights. Table I notes:
compression is negative, A-P shear is forward positive, M-L shear is right
positive. Swing events: BA address, EB end of backswing, MD mid-downswing,
IM impact, MF mid follow-through, EF end of follow-through.

| Phase | Compression avg | Compression peak | A-P min | A-P max | M-L min | M-L max |
|---|---|---|---|---|---|---|
| Backswing (BA-EB) | -3.69 ± 0.47 | -4.77 ± 0.72 | -0.21 ± 0.07 | 0.41 ± 0.12 | -0.05 ± 0.09 | 0.57 ± 0.27 |
| Forward swing (EB-MD) | -4.11 ± 0.45 | -6.53 ± 1.00 | 0.01 ± 0.29 | 0.80 ± 0.25 | -0.23 ± 0.25 | 0.44 ± 0.24 |
| Acceleration (MD-IM) | -6.05 ± 1.26 | -6.29 ± 1.46 | 0.55 ± 0.35 | 0.70 ± 0.38 | -0.40 ± 0.43 | -0.04 ± 0.42 |
| Early follow-through (IM-MF) | -5.31 ± 0.81 | -5.57 ± 0.94 | 0.71 ± 0.28 | 0.97 ± 0.35 | -0.60 ± 0.63 | -0.44 ± 0.56 |
| Late follow-through (MF-EF) | -2.98 ± 0.46 | -5.07 ± 0.89 | 0.45 ± 0.12 | 1.64 ± 0.35 | -0.49 ± 0.64 | -0.30 ± 0.14 |

These are means of each subject's phase values, so they are not the peaks of
the ensemble-mean curve. The text reports that curve separately (p. 205):
peak compression 4400 N (6.1 BW) soon after impact, minimum 1482 N (2.0 BW)
at EF, peak anterior shear 1203 N (1.6 BW) near 75 percent of swing time, and
peak leftward M-L shear 323 N (0.44 BW) near MF. Spinal moments are not
reported. The Table G2 abstract block above is unchanged, because
`src/config/spine_golf_context_bands.json` cites it.

verified_from_primary: true (full text, transcribed by the OpenBot lane)

```json
{"source_id":"lim2012","table_id":"G2_L4L5_loads_table_I","locator":"Table I, p. 207 (full text)","access_channel":"primary_pdf_text","verified_from_primary":true,"unit":"BW","sign_convention":{"compression":-1,"ap_shear_forward":1,"ml_shear_right":1},"rows":[
{"phase":"backswing","events":"BA-EB","compression_avg":[-3.69,0.47],"compression_peak":[-4.77,0.72],"ap_shear_min":[-0.21,0.07],"ap_shear_max":[0.41,0.12],"ml_shear_min":[-0.05,0.09],"ml_shear_max":[0.57,0.27]},
{"phase":"forward_swing","events":"EB-MD","compression_avg":[-4.11,0.45],"compression_peak":[-6.53,1.00],"ap_shear_min":[0.01,0.29],"ap_shear_max":[0.80,0.25],"ml_shear_min":[-0.23,0.25],"ml_shear_max":[0.44,0.24]},
{"phase":"acceleration","events":"MD-IM","compression_avg":[-6.05,1.26],"compression_peak":[-6.29,1.46],"ap_shear_min":[0.55,0.35],"ap_shear_max":[0.70,0.38],"ml_shear_min":[-0.40,0.43],"ml_shear_max":[-0.04,0.42]},
{"phase":"early_follow_through","events":"IM-MF","compression_avg":[-5.31,0.81],"compression_peak":[-5.57,0.94],"ap_shear_min":[0.71,0.28],"ap_shear_max":[0.97,0.35],"ml_shear_min":[-0.60,0.63],"ml_shear_max":[-0.44,0.56]},
{"phase":"late_follow_through","events":"MF-EF","compression_avg":[-2.98,0.46],"compression_peak":[-5.07,0.89],"ap_shear_min":[0.45,0.12],"ap_shear_max":[1.64,0.35],"ml_shear_min":[-0.49,0.64],"ml_shear_max":[-0.30,0.14]}]}
```

## Crunch Factor and ISB Spine Recommendation

- Crunch factor (Sugaya et al.): instantaneous product of lateral trunk
  flexion angle and axial trunk rotational velocity. The definition is from
  the abstract and summary of Cole and Grimshaw (2014), a citing paper, so
  verified_from_primary is false. The unit would be deg^2/s; the sign and
  frame conventions of the original were not read.
- Wu 2002 spine JCS: not read. The repository already implements the ISB
  spine profile in `joint_conventions.py`; the original text should be
  compared against it by the owner.

```json
{"source_id":"sugaya1999","table_id":"C1_crunch_factor_definition","locator":"Abstract and summary of Cole and Grimshaw 2014 (citing paper)","access_channel":"secondary","verified_from_primary":false,"rows":[
{"term":"crunch_factor","definition":"lateral_bend_angle * axial_rotation_velocity","as_cited_by":"Cole and Grimshaw 2014"}]}
```

## Owner Action: Primary PDFs Needed

1. Bruno 2015: Supplemental Table 2 is transcribed from the primary
   supplement PDF (`bruno_2015_extraction.md`, PR #16298); Supplemental
   Tables 1, 3 and 4 in the same PDF are not transcribed. Still needed: how
   the Supplemental Table 2 flexion/extension column is normalised (see Table
   B2), and the main-text PDF to re-confirm Tables B1-B5.
2. Pearcy and Tibrewal 1984, Spine 9:582-587, full text with per-level axial
   rotation and coupled bend tables.
3. Fujii 2007 PDF leaf page for Table 1. The author rows are read from the
   PMC HTML and cited to the article span 1867-1874; `page_leaf` stays null
   until that PDF is read. Re-check Table F1 against the same PDF. Panjabi
   rows in Table 1 were not transcribed.
4. Wilke 1999: no action for Table W1; the 30/90 degree flexion, rotation and
   lateral-bending values quoted by Bruno are not in Table 1, so confirm in
   the paper's figures or text if SPN-11a needs them.
5. Hosea, Gatt and Galli 1990 chapter (Science and Golf, E and FN Spon),
   L3-L4 compressive, shear, lateral-bend and torque loads.
6. Lim, Chow and Chae 2012: done for Table I and the text peaks (Table
   G2-Table I). Figure 4 curves are plotted only and are not transcribed.
7. Sugaya et al. 1999 (Science and Golf III) or the original crunch factor
   paper for the exact definition; Wu et al. 2002 for the ISB spine axes.
