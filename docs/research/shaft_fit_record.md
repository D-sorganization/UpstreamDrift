# Shaft Fit at Impact

Call `extract_shaft_fit(chain, run, head, impact_s, source=...)` in
[`club_fitting.shaft_fit`](../../src/shared/python/club_fitting/shaft_fit.py)
with the same chain, head and impact time used for `simulate_grip_driven_shaft`.
Pass a stable replay identifier as the source. The simulator stores one impact
shape without its timestamp. The caller must preserve that association.
The immutable `shaft-impact-v1` snapshot round-trips through `model_dump_json()`
and `ShaftImpact.model_validate_json()`. Its `fit` field uses the shared
[`ShaftFitRecord`](../../src/shared/python/clubfitting/shaft_fit_record.py)
codec. The replay ID is `fit.record_id`. The source digest covers the chain
calibration record serialized as compact, sorted JSON in UTF-8. The fixture
ID records the club, nominal frequency, head mass and simulation scale.
The digest checks consistency. It cannot establish the source's authenticity.

## Stiffness and Calibration

The four generic ratings are X-Stiff, Stiff, Regular and Senior (soft).
The nominal cycles per minute refer to the original 0.127 m butt clamp
and the stated head mass. The rating is a calibration target.
Changing the simulation stiffness scale leaves the rating unchanged.

Use the existing tapered tube and recorded Young's modulus from
[`club_shaft_chain`](../../src/shared/python/motion_matching/club_shaft_chain.py).
At each station, effective bending stiffness in N·m² is
`scale × E × π × (outer_diameter⁴ − inner_diameter⁴) / 64`.
Distances in metres run from the grip end to the head. Butt, middle and
tip values are means over consecutive thirds of the exposed span. Integrate
each linearly interpolated segment within its third and divide by the zone
length. The reader recomputes the means even when the digest matches.

## Geometry and Delivery

- The chain points in millimetres start at the first joint. Columns are
  along the straight shaft, lead toward the projected face normal and
  droop positive down at impact. The last two tip coordinates are signed offsets.
  Each projected tangent is `atan2(transverse change, along change)` in degrees
  on the last link. That link spans half the spacing between adjacent joints.
- Material twist sums the signed local Ry coordinates in radians, linearly
  interpolates on the run clock and converts to degrees. A chain without
  torsion reports null. Bending rotations do not count as twist.
- Loft and lie use the run's live minus undeformed angles at identical grip
  poses, interpolated in degrees. Loft measures face elevation and lie measures
  shaft elevation in the plane perpendicular to the horizontal target line.
  Replay prescribes hand motion. These differences cannot predict adaptation.

## Reproduction and Limits

Run `python -m pytest tests/unit/club_fitting/test_shaft_fit.py -q`.
The straight case must give zero offsets and angles. Opposite bends must
reverse lead, and pure twist must leave the centreline straight. The arc test
compares delivery with the simulator's own paired poses. The first implementation
accepted inconsistent link count, span, scale and torsion metadata. Each now
raises a validation error. The record does not certify fitting accuracy or
establish agreement with a physical shaft.
