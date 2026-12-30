# Measured Full-Body v2 Range Gate

Call `motion_matching.measured_rom.verify_measured_rom` on every measured
forward sample, with the actual right-arm convention and calibrated shoulder
forward kinematics. The gate only reads data. It cannot certify that a caller
supplied a rollout or a valid subject calibration.

Scalar hinge intervals use `HUMAN_RANGES_DEG` (adult priors, including the
wrist/scapula literature table) and `full_body_v2.v2_trunk_ranges_deg()`
(regional ISB limits mapped by joint sign). Endpoints are inclusive with no
widening.

Per ADR-0059, thoracic minus lumbar times the Bruno 2015 regional ratio must
hold within `TRUNK_COUPLING_REL_TOL * max(1, |lumbar|)` radians (default
`2e-3` rad, ~0.11 deg, overrideable via `trunk_coupling_rtol`). This relative
tolerance accommodates MuJoCo's soft joint equality compliance on
`full_body_spec_anthro_driver_v2.json` (`solref=[0.02, 1]`,
`solimp=[0.9, 0.95, 0.001, 0.5, 2]`: <= `2.4e-4` rad passive and <= `8.2e-4`
rad under 2 Nm lumbar flexion, versus `0.34-0.98` rad uncoupled) without
modifying the frozen MJCF parameters.

Shoulder FK must return one proper humerus-in-thorax ISB matrix per sample and
side. Elevation comes from `-negative_elevation` of the negative-middle ISB YXY
branch. Axial rotation is computed as the plane-independent swing-twist angle
`s_lr * wrap_pi(plane_of_elevation + third_angle)` (`s_lr = +1` right, `-1`
left, matching `anatomical_angles.limbs`), so zero is neutral in every elevation
plane (abduction, scaption, and forward flexion) and positive is internal
rotation on both sides before evaluating `CoupledRangeOfMotionPrior`. Singular
poses fail. These priors are screening limits, without subject-specific
validation.

Run `python -m pytest tests/unit/motion_matching/test_measured_rom.py`.
The tests cover canonical column ordering, plane- and side-signed shoulder ROM,
and coupled versus uncoupled MuJoCo rollouts on the committed v2 spec. They do
not establish tour-average feasibility or change the frozen replay.
