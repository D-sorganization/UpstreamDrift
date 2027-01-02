# Segment Volume Overlay Geometry

This calculation reference covers the placement corrections in PR 18548 for
issue 18524. Inputs and regression fixtures are synthetic; no capture data or
derived measurements are included. This is geometric visualization, without
inverse kinematics, feedback tracking, or open-loop dynamic qualification.

## Frames, Parameters, and Method

All points and dimensions use world metres, with z up and the target along -y.
Each segment supplies length and proximal/distal full width and depth. All five
dimensions must be finite and positive before forming endpoints. Coordinates
must be finite; placement directions must be nonzero. These checks use the
shared contract predicates and raise descriptive `ValueError` exceptions.

The normalized limb direction is u. The preferred lateral direction v comes
from the hips or shoulders. Section width follows the normalized rejection
v - u(v dot u); depth follows its cross product with u. When the rejection norm
is below 1e-9 for normalized v, placement substitutes the Cartesian axis whose
absolute component in u is smallest. This deterministic fallback preserves
length, full width, and full depth. No anthropometric calibration is performed.
The fallback may change section twist near the singular orientation; it does
not estimate anatomical twist from joint centres.

Foot forward f is the normalized horizontal subtalar-to-MTP direction. For
side s, heel = (ankle_x, ankle_y, MTP_z) - station_s f. Stations are finite
nonnegative distances, independently read from each side's foot landmarks.
A scalar station remains supported for callers requesting symmetric feet.

Surface sampling retains 48 angular samples and nine tapered-solid rings.
The existing squared-diameter interpolation (linear when one diameter stays
fixed), ellipsoid inversion, and convex-hull projection are unchanged. Finite
input validation also covers ellipsoid centres, axes, semi-axes, mass and tensor.
These samples approximate silhouettes and do not establish tissue shape,
tensor provenance, dynamic validity, or realistic avatar alignment.

## Acceptance and Reproduction

Run `python3 -m pytest tests/shared/python/momentum/test_volume_overlay.py`.
Both signs of exact and nearly parallel arms must retain requested dimensions;
the complete synthetic renderer must produce six event/view panels and a sheet.
Increasing only the right ankle station by 0.1 m must translate only the right
foot by -0.1 f. Negative, zero, NaN, and infinite dimensions must raise before
invalid points reach projection. Zero and non-finite directions also raise.

Before correction, all five parallel-arm cases failed at the lateral-basis
guard, the asymmetric-foot test showed no right-foot displacement, and 54
validation cases failed their exception contracts. These are software regression
checks; private visual acceptance and scientific qualification remain separate.
