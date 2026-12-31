# Passive Shaft Replay

Call [replay_flexible](../../src/shared/python/swing_comparison/passive_replay.py)
with a v1 kinematic preview, full-body MuJoCo chain specification in JSON bytes,
world ball centre in metres, tempo multiplier and maximum substep in seconds.
Supply unwrapped body coordinates in specification order without shaft rows.
The request digest binds the preview, model bytes, ball position, tempo and step.
Fixture provenance survives replay.

## Motion and Contact

Elapsed time is divided by tempo. A cubic spline starts at rest and ends at
zero acceleration. At each supplied pose the minimum-norm trail-arm corrections
enforce Jv = 0 and Ja = −J̇v. The grip must already be closed. Pose and derivative
residuals must each pass the weld threshold of 1e-6 in SI units at every sample.
This check does not bound intersample grip drift.

The existing passive response solver starts with zero bend rates and balances
the initial load by Newton iteration. With p for shaft and b for body, it
integrates Mpp ap = −hp − Mpb ab by semi-implicit Euler. The bias includes
spring and damping forces. Initial passive acceleration must be within
1e-6 rad/s² of zero. The integration budget is one million substeps.

After the supplied top, sweep the rendered face centre along straight segments
against a stationary golf ball. Solve for the first incoming radius crossing.
The segment speed immediately before entry gives CHS in m/s, converted to mph
for the bundle. The index is the first sample at or after entry. A tangent alone is a miss.
When an incoming segment begins at the tangent point, its starting index
identifies contact. Surface points are checked in world coordinates because
subtracting a translated centre can lose exact equality. No impulse is applied.
Off-centre face strikes outside this point model, loads and whole-body
realizability are outside this calculation. Results are model dependent.

## Reproduction

Run `python -m pytest tests/unit/swing_comparison/test_passive_replay.py`
with MuJoCo. The synthetic translation at 1.2× tempo gave 1.70258 m/s at
100 µs and 1.70254 m/s at 50 µs. An uncorrected spline failed the articulated
grip check at sample 1. A 500 µs step at 1× became nonfinite and was rejected.
These fixtures do not qualify a live tour swing.
