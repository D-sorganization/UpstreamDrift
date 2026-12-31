# Held-Out Swing Validation Protocol

## Freeze Before Unblinding

1. Assign opaque swing IDs before fitting. Lock separate calibration and scoring
   lists. Use calibration only to establish instrument units, target, signs,
   timing precision, plate pose and model parameters. Record the code revision,
   environment, club, ball, weather, independent body weight and exclusions locally.
2. Fit each scored capture from kinematics alone. Run the locked contact model
   to predict net ground reaction, surface COP and vertical free moment. Use
   predicted club delivery for collision and flight through first landing.
   No measured loads, launch conditions, carry, or residual-based time shifts
   may enter this run. Measured injection (#18081) is a separate diagnostic.
3. Freeze the JSON below and its SHA-256 in an independent timestamped local
   record before revealing outcomes. Supply only sync markers from the recorder
   at this stage. The scorer verifies byte identity and split declarations.
   Custody must establish chronology and fit provenance. Recomputing the digest
   after unblinding invalidates the trial.
4. Score every designated swing once. Retain rejected trials and reasons,
   per-swing errors, pass count and denominator. Never select the best fit or
   retune on scored swings. A revised model needs a fresh held-out set.

## Local Inputs and Reproduction

The capture is the original kinematic file, bound by hash. The scorer consumes
upstream predictions and does not fit or decode motion. The RW3 adapter recognizes
the suffix but raises UnverifiedRW3SchemaError for both metadata and load.
inspect_rw3 reports structural hints or synthetic framing only. It cannot
recover verified AMM trajectories, calibration, timing or impact from real RW3.
Obtain a verified kinematic export or qualify a decoder before fitting.

Run from the repository root with the previously recorded lowercase digest.

```sh
python -m src.shared.python.force_plates.held_out motion plate.csv shot.csv run.json "$digest" > report.json
python -m pytest tests/unit/force_plates/test_held_out.py
```

See the test fixture for a complete synthetic run. Required JSON fields follow.

- capture_sha256, swing, calibration (ID list), fit ("kinematics_only"), weight_n
- capture_impact and plate_impact, each [time in seconds, independent 1σ in seconds]
- yaw_rad and origin_m (three world coordinates of the plate surface origin)
- model rows in plate column order below without ID, on the capture clock in
  world coordinates. shot is one prediction vector in monitor order without ID.
- plate_columns and shot_columns map canonical keys to exact header stems,
  e.g. {"time":"Clock"}. Empty objects select canonical stems.

These are provisional comma-separated UTF-8 schemas, not verified vendor layouts.
Order is arbitrary in CSV. Units in brackets are mandatory. Reject extra fields,
unknown units, duplicate headers, missing channels and unmatched IDs. Validate
any future conversion on calibration data before admitting a new schema.

```text
id,time [s],fx [N],fy [N],fz [N],x [m],y [m],mz [N*m]
id,club [m/s],path [deg],face [deg],attack [deg],ball [m/s],launch [deg],spin [rpm],carry [m]
```

Smart2Move must supply net ground-on-golfer force, net surface COP and free
moment about COP, positive around +Z up. Rotate forces and COP by surveyed
right-handed yaw into world, translating only COP. Both planes must coincide.
Vertical-only or buried sensing-plane data cannot qualify this full comparison.
Never zero-fill unobserved shear or moment. TrackMan supplies one impact shot
per ID, aligned to the same target with rightward path/face and upward angles
positive, total spin and actual carry. Record whether carry was extrapolated.

## Preregistered Screening Limits

Use capture impact minus plate impact as the constant clock offset. Report
its common uncertainty by root sum of squared marker sigmas. No drift correction.
Linearly interpolate both traces at 100 Hz from −500 through +200 ms relative
to impact, requiring full coverage, gaps ≤10 ms and continuous net load ≥20 N
(including a 10 ms margin where available). No filtering or extrapolation.
Peak timing resolution is 10 ms. Interpret differences within sync uncertainty
as unresolved. The JSON pass flag uses nominal errors only.

All limits are inclusive, per swing, fixed before observing measurements.
They are engineering hypotheses, without hardware or population qualification.

- RMS Euclidean force error ≤10% body weight, planar COP RMS distance ≤20 mm,
  free moment RMSE ≤5 N·m, absolute earliest vertical peak time error ≤20 ms.
- Absolute clubhead speed error ≤2 m/s, path, face and attack each ≤2°.
- Absolute ball speed error ≤3 m/s, launch elevation ≤2°, spin ≤400 rpm,
  carry ≤10 m. Every metric must pass. Missing inputs invalidate scoring.
