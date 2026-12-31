# Estimated Ground-Reaction Force Conic Problem

Reference for `motion_matching/estimated_grf_problem.py` (#18082); no solve
(#18083). Right-handed Z-up, SI. `x = [qdd, tau_act, f_grf, lambda_weld]`;
each contact wrench `[fx, fy, fz, tx, ty, tz]` acts at the patch center.

- Dynamics: `M qdd - S_a tau - J_c' f - J_w' lambda = -(C qdot + g)`.
- Weld closure: `J_w qdd = -Jdot_w qdot`.
- Friction, pressure center, free moment: `sqrt(fx^2 + fy^2) <= mu fz`,
  `|ty| <= Lx fz`, `|tx| <= Ly fz`, `|tz| <= mu_tor fz`, `fz >= 0`.
- Feasibility (`tol = 1e-9`, relative to `m g0`, `m g0 L_ref` and `g0`).

Limitations: forces are model estimates on flat rectangular patches. This shows
software correctness, not scientific qualification.
