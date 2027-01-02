# Population-Scaled Segment Inertia

Use `body_segment_parameters.segment_solids.build_segments` with stature
in metres, body-only kilograms and bilateral foot landmarks in metres.
This provisional male population model supplies two sensitivity inputs.
It does not modify existing fits or establish subject-specific kinetics.
Foot landmarks must be a mapping with both `l` and `r` entries; non-mappings
raise `TypeError` and missing sides raise `ValueError` before segment generation.

## Sources and Frames

The [checked transcription](full_body_models/evidence/anthropometry/de_leva_table4_transcription.json)
of [de Leva (1996), Table 4, p. 1228](https://doi.org/10.1016/0021-9290%2895%2900178-6)
supplies each complete row, including the reference stature. Each record
names its endpoints. Use vertex to cervicale, then xiphion, omphalion and
mid-hip for the axial chain. Include the shoulder girdle in upper trunk.
Hands extend to the third digit and feet run from heel to toe. Do not
add standoffs, clavicles or child parts again. Account separately for
shoes and equipment, counting the grip once within the club.

In a common right-handed segment frame, z runs from origin to end,
x is depth (vertical for the foot), y is breadth. Use sagittal,
transverse and longitudinal row entries in that order. Multiply row
length by stature divided by reference stature to obtain L. Multiply
body mass by row fraction for m and place COM at cL. Prior central
moments are m(kL)² in kg m². Rotate tensors with R I Rᵀ before combining
across frames. Do not substitute rig link spans for these lengths.

## Volume Method

Assume water-equivalent bulk density ρ = 1000 kg/m³ for sensitivity.
Set A(t) = m[1 + 6(c − ½)(2t − 1)]/(ρL) at normalized distance t.
Integration gives mass m and centroid cL independently of any inertia.
Use circular sections except at hand, foot and trunk. Use the ANSUR II
breadth ratios documented in `hand_size`, `model_appearance.foot` and
`model_appearance.pelvis_width` (Gordon et al., NATICK/TR-15/007).
Extending hip width through the trunk is a constant-width approximation.
For fixed breadth w, depth is 4A/(πw). Diameters are full widths.
Integrate discs by three-point Gauss–Legendre quadrature, exact through
degree five. Disc coordinate variances are depth²/16 and width²/16.
Add squared axial displacement from COM to both bending terms.

Split the forearm at mid-length. For the prior, subtract the parallel-axis
terms mᵢ(dᵢ²I − dᵢdᵢᵀ) from the parent and allocate the remaining tensor
in proportion to slice masses. This partition is nonunique. For the
volume, integrate each half directly. Recombine both in the parent frame.

For each foot supply ankle-to-subtalar distance, projected heel-to-ankle
distance and heel-to-metatarsophalangeal distance. In the neutral foot
frame cut at the latter station. Carve a concentric elliptic cylinder
from the rear section at the ankle with length and width equal to the
joint spacing and depth equal to the minimum local depth across the cut.
Subtract its mass, first moment and shifted inertia from the rear section.
This talus proxy represents tissue within the foot. It is not a bone
measurement. The prior remains a whole foot because the table supplies
no articulated partition. Assigning all disagreement to the heel can
violate the inertia triangle inequality.

## Checks and Limits

Run `python -m pytest tests/unit/body_segment_parameters/test_segment_solids.py`.
Require closure within 0.01 kg, positive principal moments, triangle
inequalities, density within 900–1200 kg/m³ and recombination within 0.1%.
Keep both variants and flag any absolute component difference over 20%
relative to the prior. Shared mass and COM preclude independent validation
of those quantities. Girth measurements, closed-hand geometry, anatomical
registration and a common joint mapping are still needed for interpretation.
These calculations perform no inverse kinematics, replay or forward solve.
