# Golfer Grip Calibration

This is the first synthetic grip-fit test for #18292. It consumes reconstructed
point or video poses, before bow injection or impact face adjustment. Never
infer missing anatomical axes from markerless joint names. Use the current
anthropometric base and signed model limits from the same golfer document.
See the [frame map](wrist_frame_map.md) for conversion to ISB signs.

## Inputs and Audit

Call `fit_golfer_grip` once per hand across swings of one golfer and club.
Supply SI world points, local-to-world rotations, increasing seconds, phase
names and an independently chosen maximum point residual in metres. The club
origin is a repeatable grip landmark, +y points down the shaft, and forearm +z
is the proximal roll axis. The synthetic fixture uses a 4 mm budget, not a
camera accuracy estimate. Flat coincident ISB frames must read zero on both
sides. Inspect phase distance extrema, the angle between roll and shaft axes,
and uncorrected coordinates alongside the fit. A single frame beyond the
point budget rejects the calibration, including at address.

## Calculation and Acceptance

With club pose (C,o), proximal forearm F and wrist centre w, average
Cᵀ(w−o) within swings then equally across swings to obtain offset d.
Fit one club-local hand orientation H from the near-branch decomposition of
FᵀCH. Recover the club from the lead hand A by C = AHᵀ and o = w−Cd.
Pass the resulting club poses to the trail fit with hand="trail". Only
the lead fit estimates a constant shaft twist per swing. Before fitting d,
least squares aligns swing means of club-local wrist points by inverse
twist. Residuals are disagreement from their mean divided by the point
budget and 0.1 times twist in radians. This weak face prior preserves
within-swing face changes and never squares impact or adds wrist bow.
An on-axis wrist cannot resolve twist.

Divide each angle by the magnitude of its corresponding signed stop. Require
absolute roll and the Euclidean norm of normalized cock and flexion each ≤ 1.
The ellipse is a modeling hypothesis. Minimize squared usage and roll-rate
changes (scaled by 360 degrees/s), with a 50-fold residual above 0.995 usage.
Rotation-vector weights in radians are (0.02, 0.005, 0.02). Start least
squares at identity and ±90 degrees about each coordinate axis. Reject failed
solves and any violation before ranking costs. Never clip. Opposing synthetic
face offsets can fail the common fit. Search failure is not proof of
anatomical impossibility. Usage ≥ 0.99 flags limit dependence.

## Evidence and Limits

Run `python -m pytest tests/unit/motion_matching/test_golfer_grip.py`.
The synthetic round trip tests kinematics only. Grip, roll, face, pivot and
individual hand loads remain inferred. Only net club wrench is defensible
given independent dynamics inputs. No marked capture or held-out physical
benefit is established. A shaft pivot P rotates both the hand orientation
and the wrist offset. Check the local wrist against Pd, since checking d
alone can accept a pivot that violates the point budget. The trail pivot
gate requires a predeclared angle series within the supplied
bound, feasible wrist and point residuals, and strictly lower Frobenius
error against marked hand rotations in every independent validation swing.
Split swings before fitting. With no validation marks the gate stays shut.
No inverse or forward dynamics accuracy follows from a feasible grip.
