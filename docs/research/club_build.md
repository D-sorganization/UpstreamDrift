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
