# Measured Full-Body v2 Range Gate

Call `motion_matching.measured_rom.verify_measured_rom` on every measured
forward sample, with the actual right-arm convention and calibrated shoulder
forward kinematics. The gate only reads data. It cannot certify that a caller
supplied a rollout or a valid subject calibration.

Scalar hinge intervals use HUMAN_RANGES_DEG (adult priors, including the
wrist/scapula literature table) and V2_TRUNK regional ISB limits mapped by
the joint signs. Endpoints are inclusive with no widening. Per ADR-0059,
thoracic minus lumbar times the Bruno 2015 regional ratio must vanish to
1e-9 radians, a numerical equality tolerance. Soft solver residuals exceeding
this threshold fail. Shoulder FK must return one proper humerus-in-thorax
ISB matrix per sample and side. Apply the existing DIME elevation and coupled
axial rotation prior to the negative-middle YXY branch. Singular poses fail.
These priors are screening limits, without subject-specific validation.

Run `python -m pytest tests/unit/motion_matching/test_measured_rom.py`.
The tests use canonical column ordering and synthetic states and calibration.
They do not establish tour-average feasibility or change the frozen replay.
