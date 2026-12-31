# Signed Work Across a Two-Arm Chain

Call `scripts.research.signed_phase_work.export_phase` on one phase including both
endpoints. Supply increasing seconds, seven planar coordinates and rates (SI,
x toward target, y up, radians), six torques in N·m and `TwoArmParams`.
Power is positive into the distal segment. The rigid shaft stores no spring energy.

## Fixed-State Checks

At each achieved state solve with the actual torques and again with zero input
(drift). Control is the residual. This split does not predict a free trajectory.
Check drift independently using the free acceleration $a_0=M^{-1}(-C-G)$ from
`ztcf.py`. For grip Jacobian $J$, solve $(JM^{-1}J^T)F=Ja_0+\dot Jv$ for forces
on the club, then recover $a=a_0-M^{-1}J^TF$. Both solves share model terms
and reaction recovery. Bound each force error by $10^{-11}$ times the peak
absolute independent reaction component at that sample (minimum scale 1 N).

Combine both grips. Compare summed point power against resultant force and
moment power at the club centre for each component. Allow $5×10^{-8}$ of
summed absolute hand force powers per sample (minimum scale 0.1 W).
Integrate $F·v+τω$ by trapezoids, where $ω$ is the receiving angular speed.
Subtract outgoing work using the sending link's speed for its reaction couple.
For each arm segment (midpoint centre) and the club, compare cumulative net
work with the change in $mv^2/2+Iω^2/2+mgy$ at every sample. Allow 0.03% of
the sum of absolute net work increments per segment, floored at 0.1 nJ.

Withhold phase-end percentages at zero net or when $|W_d+W_c|<0.2∫(|P_d|+|P_c|)dt$.
Opposing work can yield negative shares or shares above 100%.

## Reproduction and Limits

Run `python -m pytest tests/research/test_signed_phase_work.py`. With the synthetic
10 ms fixture, peak relative energy error was 0.0097%. On its first two samples,
50% excess torque gave 36.6% error but passed the former 10 µJ limit. Over 50 ms,
halving the step from 0.1 to 0.05 ms reduced error from 0.0225% to 0.0113%.
The 0.1 ms run gave 2.14e-14 N maximum reaction error and 2.57e-8 relative power
error. See [measurements](https://github.com/D-sorganization/UpstreamDrift/issues/18156#issuecomment-8242662603).
Check convergence on longer phases. No participant calibration is implied.
