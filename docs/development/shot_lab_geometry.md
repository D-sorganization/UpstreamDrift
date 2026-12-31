# Shot Lab Geometry

Simulated. Golfer does not adapt. Distance unvalidated (#15443).
This is a forward geometric illustration with no capture calibration.
Only direction and ordering are intended. There is no inverse solve,
muscle tracking, replay or ground interaction after contact.

## Frames and Assumptions

For a right-handed shot, horizontal angles in degrees and lateral metres
are positive right. Native y is left, z up. With open angle O, strong grip G
and assumed transfer fractions a and g in [0,1], alignment contributes
−aO to face and path. Grip contributes −gG to face only. Both default to
zero. Setup limits are 10 degrees aim and alignment, 20 grip and 75 mm
ball displacement in either direction. Mirror relative face, path and
horizontal strike once for left-handers. World aim rotates both the start
line and landing after the still-air solve.

## Arc and Contact

For targetward displacement x in mm, phase t = asin(x/R) in radians and
sag h = R(1 − cos t). Assume radius R = 1200 mm and plane P = 55 degrees.
Use first-order angular projections −t cos P for path and +t sin P for
attack, converted to degrees. Face closes by 40x/1000 degrees. Strike shifts
toward the toe by h cos P and down by x tan(initial attack) + h sin P.
All parameters are illustrative. Residuals add after geometry.
A negative sole clearance at the ball (initially 5 mm) reports ground.
Otherwise a strike outside the assumed 100 by 50 mm rectangle reports a
miss. Neither produces a flight. This checks the ball station only.

## Verification

Use the existing SwingBallFlightPipeline for offset impact, launch and
native RK4 flight (20 ms steps, 12 s limit), retaining sampled apex and
terminal position. Reject invalid flights. The landing-only spike lacks
apex, so its timings cannot establish interactive performance here.
Run `python -m pytest tests/unit/physics/test_shot_lab.py` with the native
wheel. Require unchanged zero-transfer delivery, right/left symmetry
within 1e-7 m absolute or pytest relative tolerance, rigid aim rotation,
and both non-contact classifications.

## Illustrative Presets

[Shot Presets](../../src/shared/python/physics/shot_presets.py) uses half
transfer on open alignment and strong grip, with opposite signed inputs
for draw and fade. In still air over flat ground a right-handed fade must
start left and finish right of its initial ray (right > forward × tan start).
Reflect for draw and reverse for left-handed shots. At fixed mass and speed
vary delivered loft alone by three degrees either side of neutral. The
preselected nominal apex margin is 3 m each way. No measured distance is
implied. Retention divides the count retaining the intended ordering or
curve by all attempts, with failures included in the denominator. It has
no acceptance threshold. Run `python -m pytest tests/unit/physics/test_shot_presets.py`.
