# Synthetic Adaptive Delivery

Pass an assembled SI build to `club_response.AdaptiveDelivery().predict(club)`
or `replay_sweep.adaptive_record(model, club)`. This rigid planar model omits
flex, contact and flight. All settings are illustrative and nonclinical.

With arm angle q from downward vertical and relative wrist w, start at
(−1.7, −1.15) rad at rest. Use the two-link Euler–Lagrange equations for
a uniform arm (3 kg, L = 0.65 m) and a club of mass m, butt-to-CG r and
butt inertia J. With h = Lmr, the mass matrix entries are
`M11 = (1 kg + m)L² + J + 2h cos(w)`, `M12 = J + h cos(w)`, `M22 = J`.
Potential energy is `−g[(1.5 kg + m)L cos(q) + mr cos(q+w)]`.
Joint PD targets are (0.35, 0.15) rad with gains (110, 28) N·m/rad
and damping (7, 1.5) N·m·s/rad. Torque falls linearly to zero at free
speed when driving. Reject ROM crossings. V2 reports the largest sampled
torque and angular excursion across joints and the largest corresponding limits.

Release occurs halfway to zero wrist angle. Tempo ends at upward q+w = 0.
Impact speed includes both hand translation and trimmed-length tip rotation.
The independent reference uses absolute angles q and q+w with opposite
wrist torques and 1 µs RK4. Vary only synthetic iron7 head mass by ±25 g
or grip mass by +25 g. Retain nine evenly timed poses per downswing.

Run `python -m pytest tests/unit/club_fitting/test_adaptive_delivery.py`.
Freeze the controller first and declare all calibration clubs. For each
unseen build and channel require the L2 error in change from baseline
below half the observed change norm. Reject signals ≤1e−9 in channel units.
The numerical regression requires a ratio below 0.001. Human adaptation
remains unvalidated. No measured trajectories were used.
