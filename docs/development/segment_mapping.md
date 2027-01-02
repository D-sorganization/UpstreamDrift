# Anatomical Inertia Mapping

Use `body_segment_parameters.segment_mapping.map_golfer(spec, document, variant)`
on a fresh flexible-club spec. Match the input spec digest before parsing.
The caller supplies de Leva Table 4 male priors (1996, p. 1228), independent
volume records, heel-to-ankle landmarks and a measured head-axis tilt.
Both variants are provisional. No per-person validation is implied.

## Document Contract

`map_golfer` rejects incomplete or malformed records with `ValueError`.

- `segments`: `pelvis`, `lumbar`, `thorax`, `head` and, per side `l_`/`r_`,
  `upper_arm`, `forearm`, `hand`, `thigh`, `shank`, `foot`. Each has `volume`
  and `prior` records with `mass_kg`, `com_m` and `inertia_com_kg_m2`.
- Trunk and head `volume.dimensions_m` start with the length. Foot
  `volume.dimensions_m[2]` is the proximal depth. Dimensions must be finite and positive.
- `forearm.<variant>.parts` holds `proximal` and `distal`; `foot.volume.parts`
  holds `talus`, `calcn` and `toes`.
- `head.head_body_frame.cerv_to_vert_tilt_forward_deg`: measured head tilt
  strictly between -90 and 90 degrees so the vertex lies above the neck.
- `foot_landmarks_m[side]`: three positive distances (ankle span, heel to
  ankle, heel to MTP). The ankle precedes the MTP.
- `body_mass_kg` (prior) or `volume_total_kg` (volume).

The population builder (issue 18523) supplies the segment records. The caller
adds the head tilt, landmarks and totals.

## Golfer Spec Caller

`body_segment_parameters.golfer_inertia.with_mapped_inertia(spec)` builds the
document from a golfer spec and applies the `prior` variant, so the non-club
solid masses sum to `subject.mass_kg`. The current golfer model does not use it
yet (issue 18594).

Inputs come from the spec, in SI. Stature and mass come from `subject`. For
each foot, the ankle span is the length of the talus-to-calcaneus joint offset,
heel-to-ankle is its posterior component and heel-to-MTP is the toe joint's
forward offset, taking the calcaneus origin as the heel.

Assumptions: the head axis is vertical (tilt 0, not measured). Segment lengths
for inertia are the de Leva table rows scaled by stature, not the model's link
lengths (`arm_scale`, `trunk_scale`). Both limit interpretation.

Making this the model default is open. Applied inside
`with_current_golfer_model` it replaces the player frame priors and the
shoulder-girdle mass rule, and the inertia view mass ledger reports the new
masses as untraced. The M1 reduction evidence also changes (issue 18525).

## Section Integration

Supply `profile` with SI length, density and ordered rows of axial fraction,
breadth and depth. Use a right-handed depth, breadth, longitudinal basis.
For elliptic discs with full diameters d and w, dm = ρπdw dz/4.
Linear diameter interpolation and three-point Gauss quadrature integrate
all terms through degree four. Compute central coordinate moments from
d²/16, w²/16 and squared distance to the mass centroid. Each diagonal
inertia sums the other two coordinate moments. The pelvic depth ratio
screen rejects gross wedges above twofold variation. This is a diagnostic
guard, never a calibration. Upper arms require an interior girth station
and distal area no larger than proximal. Retain discrepancies with priors.
For measurement conventions and published density options see
[Yeadon](https://github.com/chrisdembia/yeadon/tree/5d2dfa4185f7c21bfa7c8005101470731b1205fe)
under misc/samplemeasurements and the Dempster set in yeadon/human.py.

## Neutral Mapping

Use SI central tensors and rigid segment-to-body transforms. Trunk origins
divide the neutral hip-to-neck line by reference length ratios. Compose
each joint from the pelvis to the receiving body once. Both middle and
upper trunk solids use the COMRod frame. Retain the UpperTorsoBase joint
solid and deduct its mass and moments from the lumbar target in the same
way as the links below. Head runs
from vertex to cervicale. Extended hands point from wrist toward grip.
The closure places the trail wrist link. Retain link and clavicle solids
and subtract their mass, first moment and translated inertia from the
hand and thorax targets. Translate by m((c·c)Id − ccᵀ) and rotate by RIRᵀ.
Write the residual in the original receiving solid frame.

Forearm halves share the elbow origin. Feet use heel origin and vertical,
lateral and forward axes. For diagonal foot priors stretch each coordinate
around the centroid by the square root of the target-to-source variance
ratio, preserving mass fractions. This shifts internal boundaries.
Recombine in the parent frame before articulation. Reject impossible
central moments, inconsistent partitions and mass or equipment mismatch.
Volume mass is an independent prediction. Keep its total separate from
the body target. Bent joints change composite inertia. Extended hands do
not establish grip anatomy. No trajectory or loading inference follows.

## Reproduction

Run `python -m pytest tests/unit/body_segment_parameters`.
Synthetic tests cover gross shape failures, frames, link offsets, equipment
and common-frame foot reconstruction. The driver and iron7 reference specs check
both mass totals and pelvis centres against the neutral neck height.
A missing landmark fails closed.
