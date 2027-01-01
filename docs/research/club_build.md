# Synthetic Club Builds

```python
from src.shared.python.club_data.assemble import assemble
from src.shared.python.club_fitting.club_build import synthetic_build

build = synthetic_build("driver")  # or "iron7"
sample = build.shaft.at(0.45)
club = assemble(build)
```

## Units and Frames

Each component and build requires a version and the label `synthetic`. Extra fields
including brands are invalid. The build ID hashes the validated JSON with SHA-256.
Shaft stations increase from zero at the butt to the tip in metres. Interpolate
positive EI and GJ (N·m²) and density (kg/m) linearly between stations without
extrapolation. Damping ratios follow mode order in [0, 1). Each twist measurement
in radians includes the test torque (N·m) and free clamp span (m).

Nonnegative trims must leave exposed shaft between grip and hosel. The schema
accepts grip centroids within the grip, measured from the butt. Assembly assumes
a uniform grip and rejects a centroid away from its midpoint. The axial model
projects the vector from bore entrance to head CG (m) onto the inward unit bore
axis. It uses the head-frame X moment about the CG (kg·m²) and ignores transverse
offsets. Use it for aligned builds with the shaft along +Y. The symmetric tensor
must pass the [physical inertia checks](../../src/shared/python/core/physical_inertia.py).

## Fixture Limits

The [generic club models](../../src/shared/python/motion_matching/club_models.py)
supply lengths, masses and gyration radii. The shaft tip seats at the head origin.
Density equals mass divided by blank length. Each diagonal moment equals mass
times squared gyration radius. Stiffness, damping and bore geometry are illustrative.
These replay fixtures provide no measured calibration or adaptive validation.

Run `python -m pytest tests/unit/club_fitting/test_club_build.py` to reproduce
the schema, interpolation, assembly and parallel-axis checks.

## Neutral Loft and Sleeve Settings

In the square-face reference pose, +X points down the target line, +Y toward
the heel and +Z up. At face centre, neutral static loft is the elevation
atan2(nz, hypot(nx, ny)) of the unit normal. The native face frame rotates
by minus that angle about +Y. The original native loft is zero because the
legacy shaft pose includes the delivered loft. Contact and the four visual
corners in `HoselDelivery` share this frame. No additional impact loft applies.

In `SleeveSetting`, the neutral bore is the head's inward axis. Detent i
rotates both bore and entrance around a unit spindle through the pivot
(metres), preserving the bore tilt. The synthetic example uses a one-degree
tilt and four quarter turns. Zero bypasses the transform. A
`SyntheticOverride` sets face elevation and azimuth independently in degrees,
leaving the bore untouched. Both settings allow square-face or soled address
with replay or adaptive delivery. Address is a convention recorded here.

New v2 rows carry a `face-v1` setup. Strict original consumers can read
`v2_json()`, which stores non-default settings in the reserved string
metric `_club_fitting_face_v1`. The new reader restores the complete setup. Unstamped rows use the legacy neutral setup. Replay evaluators
must use the same immutable build supplied to their sweep. Run
`python3 -m pytest tests/unit/club_fitting/test_sleeve_schema.py` for
neutral byte parity, geometry, mode exclusion and migration checks.

## Assembly and Address Fixtures

`assemble(build).address` stores the tip position and shaft-to-head rotation.
Its columns are the unit projection of native X perpendicular to the adjusted
inward bore b, b itself and their cross product. The seated tip is the adjusted
entrance plus insertion depth times b. Contact uses the same mount. Axial-only
legacy parts have no address. Zero sleeve travel retains the original axial
mass and inertia calculations.

For square face, keep the heel line horizontal and level the shaft's X
clocking mark u by pitching about Y through atan2(uz, ux). Cancel the resulting
face azimuth by a rotation about world Z. For soled address the synthetic flat
sole is the plane z = sole_z_m (default −25 mm). Translate it to ground and
turn about Z through atan2(bx, by) so the horizontal shaft projection points
along +Y. A vertical shaft cannot determine this turn. Neither fixture uses
a fitted loft-to-yaw ratio. Lie is the acute inclination to ground. Loft and
face angle are the elevation and azimuth of the mounted face normal in degrees.

Run `python3 -m pytest tests/unit/club_data/test_address_fixtures.py`. The synthetic
half-turn sends Y to (1,2,−2)/3. This implies a square-fixture pitch of
atan(1/4) and a soled yaw of atan(1/2). The level legacy +Y bore gives zero
lie. These are bench conventions without a contact-pressure or turf model.

## Terminal Mass and Momentum

For the assembled shaft-to-head basis B and seated native tip s, the shaft
frame stores r = Bᵀ(CG − s) in metres and J = Bᵀ I_CG B in kg·m². WP3 carries
this rigid load separately from the distributed shaft. At tip linear velocity
v and angular velocity ω, linear momentum is m(v + ω × r). Angular momentum
about the tip equals Jω plus r crossed with linear momentum. The implementation
checks the complete 6 by 6 spatial inertia against a change of basis, covering
all tip velocities. The axial swingweight calculation remains a projection.

Pass `build=` to `simulate_grip_driven_shaft` with a matching shaft length.
This supplies the clamped model with the mounted head's mass, CG and tensor.
The native emitter aggregates that load with the tip shaft piece once.
The chain continues to provide the prescribed shaft springs and damping.
A recorded build ID prevents exchanging a different load at contact.

Run `python3 -m pytest tests/unit/club_data/test_mounted_head.py` for
four- and twelve-link momentum and neutral model parity checks and the
single-joint three-axis response. These synthetic checks cover mechanics
without qualifying a measured shaft or adaptive delivery.
