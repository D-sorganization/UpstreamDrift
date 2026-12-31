# Signed Work Across a Two-Arm Chain

Call `signed_phase_work.export_phase(time, q, qdot, controls, params)` in
`scripts.research` once per phase. Include both
boundary samples. Use increasing seconds and the seven coordinates of
`TwoArmParams` in SI units (planar x toward target, y up, radians).
The caller selects phase boundaries. Each cumulative series starts at zero.

## Fixed-State Split

At each achieved state the constrained model solves for the commanded
motion and again with all six joint torques zero. Gravity and velocity
terms remain. Control is the difference. Earlier muscle work and gravity
shaped this motion. These values describe instantaneous transfer along
that motion and cannot predict a free trajectory or induced power.

An independent solve uses the unconstrained zero-input acceleration
$a_0=M^{-1}(-C-G)$ from `ztcf.py`. For grip Jacobian $J$ and bias
$b=\dot J v$, the force on the club solves
$(J M^{-1}J^T)F=J a_0+b$. Recover $a=a_0-M^{-1}J^T F$.
The two solves share model terms and Newton–Euler reaction recovery.
Reject any reaction component differing by more than $10^{-7}$ N.

## Work and Checks

Positive power enters the distal segment. Integrate force power
$F\cdot v$ and couple power $\tau\omega$ together by trapezoids.
Combine both closed-loop contacts before computing any shares. Check
their summed force power against resultant force at the club centre
plus moment times club speed, within $10^{-6}$ W. The rigid shaft stores
no spring energy. No claim about individual hand contributions follows.

For both upper arms, both forearms and the club, compare the change in
$mv^2/2+I\omega^2/2+mgy$ with net commanded work at every sample.
Use midpoint centres for the arm links. Subtract the outgoing force work
and the outgoing couple integrated at the sending link's angular speed.
Reject errors above $10^{-5}$ J. Coarse sampling can fail this check.

Report signed percentages only at phase end. Withhold them at zero net
work or when $|W_d+W_c|<0.2\int(|P_d|+|P_c|)dt$ (issue #18155).
Values outside 0–100% indicate opposing contributions.

## Reproduction and Limits

Run `python -m pytest tests/research/test_signed_phase_work.py`.
The synthetic 10 ms example uses publication defaults without fitting.
Steps of 1, 0.5, 0.2 and 0.1 ms gave maximum segment errors of 1.72,
0.79, 0.30 and 0.15 µJ. Doubling the clock fails energy closure.
At a fixed 0.1 ms step, extending the same rollout to 25 ms gave
2.24 µJ of error. At 50 ms it exceeded the 10 µJ limit. These durations
depend on the motion and integrator. Check convergence with finer steps
before using longer phases. A full downswing can fail even at 0.1 ms.

A grip-only comparison missed a perturbed elbow reaction, which the
full comparison detects. These checks establish numerical consistency
for this planar model. No captured swing or participant calibration is used.
