# Swing Family Requests and Library Records

[WP-11](https://github.com/D-sorganization/UpstreamDrift/issues/17860#issuecomment-8172169436)
defines a single immutable attempt in
[`swing_family.py`](../../src/shared/python/swing_comparison/swing_family.py).
Use `SwingLibraryRecord.model_validate_json` at the boundary and
`to_canonical_json()` for interchange. The schema is available through
`model_json_schema()`. The existing variation bundle remains unchanged.

## Requests and Measurements

`SwingFamilySpec(club="driver", target_chs_mph=135, arc_length_scale=1.12)`
requests a flexible driver. The other club key is `7iron`. A target in
(0, 135] mph and a positive tempo multiplier are mutually exclusive.
Omit both for baseline timing. Arc, face and lateral scales default to one.
Plane tilt and lag changes default to zero degrees. The exploration presets
do not establish safety limits. Requested speed never guarantees delivery.

Use separate `AchievedParams` measurements. Missing channels remain null.
Units are mph, degrees, normalized phase, metres, newtons and newton-metres
as indicated by field names. The producer supplies a SHA-256 provenance
digest binding upstream inputs including the baseline and shaft configuration.
The independent `content_sha256()` covers the entire canonical record.
Use the request digest as the variation bundle's spec hash. A WP-1 producer
may use the digest of its own `SwingVariationSpec` instead, but only while
tilt, lag, face and lateral shift stay neutral. `accepts_spec_hash` checks both.

## Status and Retiming

An unrun request is unverified. A solver failure includes a limiting
constraint and no measurements. A completed attempt may still fail diagnostics.
Verification requires delivered speed and an external admission receipt digest.
Schema validation checks the digest format only. The admission service must
verify its contents before promotion.

For uniform retiming, store the measured positive time multiplier relative to
`unretimed_ref_id`. Its square is a diagnostic for the same path only.
Never infer it from the speed request. Nonuniform timing has no scalar alpha
or squared reference. Compare absolute measured loads in that case.

Reproduce the synthetic JSON, immutability and rejection checks with
`python3 -m pytest tests/unit/swing_comparison/test_swing_family.py`.

## Plane Tilt and Phase Windows

[WP-12](../../src/shared/python/swing_comparison/plane_tilt.py) takes a world
point in metres and a right-handed local-to-world frame per sample. Supply a
strict normalized grid from address 0 to finish 1 with explicit top and impact
indices. Impact may be the final sample. A positive angle follows the right
hand about the target direction (default −Y, Z up per ADR-0041).

On each interval the quintic is S(u) = u³(10 − 15u + 6u²), clamped outside
[0, 1]. The window w rises from zero at address to one at the top and falls
to zero at impact. Both derivatives through order two vanish at every join.
With unit target axis a, the impact point c and angle θ in radians, apply
Q = exp([a]× θ w), p′ = c + Q(p − c), R′ = QR. Identity samples are copied.
This preserves radius and axial position, leaving the impact pose untouched.
Only IK targets change. A downstream projector must respect ADR-0059.

Run `python3 -m pytest tests/unit/swing_comparison/test_plane_tilt.py` for
synthetic inverse rotations, proper frames, rigid distances and the cubic
decay of position and frame corrections near the anchors.

## Face Rotation

[WP-13](../../src/shared/python/swing_comparison/face_rotation.py) operates on
continuous unwrapped forearm axial angle f in radians. For positive scale k
and impact phase h, use f′(s) = f(s) + (k − 1) w(s) (f(s) − f(h)).
The correction leaves f(h) exact. Within the hitting zone w = 1, so angular
velocity scales by k in phase or physical time. The velocity at impact
therefore changes even though orientation stays anchored.

The default zone covers the last third of the downswing and first third of
the follow-through. This is a configurable modeling choice. Quintic ramps
join the baseline at top and finish. Their compensating rates outside the
zone are necessary to preserve the anchors. A recording ending at impact
needs only the incoming ramp. No flexible-shaft delivery claim follows from
an unchanged forearm angle.

Run `python3 -m pytest tests/unit/swing_comparison/test_face_rotation.py`
for synthetic rate, angle-origin, impact, join and terminal-impact tests.

## Wrist Lag and Release

[WP-14](../../src/shared/python/swing_comparison/wrist_lag.py) follows the
[ISB wrist sign](../../src/shared/python/anatomical_angles/wrist_release.py).
Ulnar deviation is positive. Subtract the requested lag in radians times the
address–top–impact window to increase radial cock. Only the wrist samples a
local clock. Other channels, whole-swing timing and retiming metadata are
unchanged.

For downswing duration D in phase units and local fraction u, sample the
C² cubic spline of the original hinge at s − f D S(2 min(u, 1 − u)).
Use the original clock elsewhere. The default f = 0.1 Δlag / 12° is an
exploration preset. Supply a measured shift fraction to override it. The
quintic slope peaks at 1.875, so 3.75 |f| < 1 guarantees strict ordering
between samples. Reject a collapsed sample interval or missing interior grid.

Recompute measurements after projection. Peak lag uses minimum sampled
ulnar deviation from top through impact. Release here means the first
halfway crossing toward the impact angle, interpolated linearly between
samples. Both phases remain null without observable uncocking. This
kinematic event differs from a measured helical wrist speed. Peak absolute
torque (N·m) requires a separately solved, synchronized torque series.

Run `python3 -m pytest tests/unit/swing_comparison/test_wrist_lag.py` for
synthetic clock, C² boundary, sign, phase and torque checks.

## Lateral Shift and Balance

[WP-15](../../src/shared/python/swing_comparison/lateral_shift.py) shifts
only pelvis translation p along a horizontal unit target vector a in the
Z-up world. Add (k − 1) w(s) a aᵀ(p − p₀) for scale k. The excursion
relative to address scales by k at the top. The quintic window preserves
address, impact and follow-through and leaves the other axes unchanged.

Recompute the whole-body center c = Σ mᵢ cᵢ / Σ mᵢ using model-provided
segment centers from forward kinematics of the modified motion. Use the
same body set for the inverse-dynamics demand. Account for gravity, grip
and other non-ground loads in that demand. For each synchronized sample
sum both ground forces and both moments Mᵢ + (oᵢ − c) × Fᵢ about c,
then subtract the required ground wrench. Record separate peak residual
norms for force (N) and moment (N·m).

The ground plane is z = 0. Wrenches act about the sole origin oᵢ, which may
rise above the ground by hᵢ. Local polygon offsets use world axes. Report the
minimum Coulomb margin μFz − hypot(Fx, Fy) in N over every sample with a
nonzero foot force. Above or at the supplied normal-load threshold, compute
local CoP ((−My − hᵢFx)/Fz, (Mx − hᵢFy)/Fz) and its minimum signed inward
distance to the convex support edges in metres. Keep negative margins. A
foot with no loaded samples has no CoP margin. If neither foot carries any
force, the friction margin is absent too. These diagnostics depend on the
supplied contact split and do not certify admission.

Run `python3 -m pytest tests/unit/swing_comparison/test_lateral_shift.py`
for synthetic mass weighting, moment transport, signed margin and contact tests.

## Base-to-Distal Composition

[WP-16a](../../src/shared/python/swing_comparison/operator_pipeline.py)
uses one sample grid and one world frame. Call
`compose_operators(grid, channels, spec, project=ik, calibrate_arc=arc)`.
The order is pelvis shift, calibrated arc, plane tilt, wrist lag, forearm
rotation and closed-chain grip projection. A non-neutral arc needs an
adapter to the model's grip-arc calibration. The projector is mandatory.
Both callbacks must preserve ADR-0059 coupling and raise on failed solves.
The pipeline checks finite channel shapes, proper rotations and address
and impact agreement within 10⁻¹⁰ in the channel's units. Optional contact
evaluation uses a copy of the projected result and a supplied load threshold.

Measure the final path against the original baseline. Use target-line travel
to the top, grip-center polyline length through the top, signed rotation of
the top-to-impact radial vector around the target axis, downswing peak cock
and a least-squares ratio of forearm angle increments within the hitting
zone. Excursions at or below 10⁻¹² m or rad are unavailable as denominators.
Composition can change a previously calibrated arc. Keep the observed ratio.

Differences are achieved minus requested, wrapped to the shortest angle
for plane tilt. Supply measured CHS or uniform alpha to `parameter_deltas`
after delivery. Missing measurements return null. This stage never admits
or speed-solves a swing. Integration waits for WP-11 and the operators.

Run `python3 -m pytest tests/unit/swing_comparison/test_operator_pipeline.py`
for synthetic composition, projection, contact and failure cases.
