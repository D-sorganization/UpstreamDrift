# Synthetic Club Builds

Use [club_build.py](../../src/shared/python/club_fitting/club_build.py) to
describe the inputs to club assembly (#18000). For example,

```python
from src.shared.python.club_fitting.club_build import ClubBuild, synthetic_build

build = synthetic_build("driver")
sample = build.shaft.at(0.45)
assert ClubBuild.model_validate_json(build.model_dump_json()) == build
```

## Units and Frames

- Each `component-v1` part and its `club-build-v1` build must carry the
  label `synthetic`. The schema rejects extra fields, including brand names.
  The delivery model records the intended use. The fixtures use replay.
- Raw shaft stations increase strictly from zero at the butt to the tip in
  metres. Between stations a and b, interpolate each value as
  `v(a) + (v(b) - v(a)) × (s - a) / (b - a)`. EI and GJ are positive bending
  and torsional rigidities in N·m². Linear density is positive in kg/m.
  Sampling outside the blank raises a validation error.
- Damping ratios follow mode order, starting at mode one, in [0, 1).
  Record the twist magnitude in radians with its applied torque in N·m
  and the free span between clamps in metres.
- Grip centroid distance starts at the installed butt. Both cuts are
  nonnegative lengths. The remaining shaft must span the grip and hosel
  insertion with a positive exposed length.
- In the native club frame, +y points from butt to head. The centre of
  gravity and bore entrance are in metres relative to the head origin.
  The unit hosel axis points into the bore. Inertia about the centre of
  gravity uses the same axes in kg·m². Require exact symmetry and apply
  the [shared physical limits](../../src/shared/python/core/physical_inertia.py)
  on principal moments and their triangle inequality.

## Fixture Provenance and Limits

The driver and 7-iron use the generic masses, lengths and radii of gyration
from [club_models.py](../../src/shared/python/motion_matching/club_models.py).
For these idealized blanks the tip seats at the head origin. Density equals
shaft mass divided by blank length. The diagonal moments are head mass
times each squared radius of gyration. The grip centroid is at half length.
The stiffness zones, damping, bore and torque example are illustrative.
They carry no measured calibration or adaptive performance claim.

Run `python -m pytest tests/unit/club_fitting/test_club_build.py` for
round trips, invalid builds, tensor properties and interpolation checks.
Assembly, balance and swingweight are tracked separately in #18001.
