# Wrist Identifiability Report (Synthetic)

Issue #18294. Simulated data only, not evidence of measured accuracy. Frames
(assumed, audit in #18293): forearm +Y proximal, wrist intrinsic YZX, lead =
left, shaft fixed in each hand frame.
Run `python -m src.shared.python.estimation.wrist_identifiability`
(`PYTHONPATH` must include `.` and `vendor/ud-tools/src`).

- The truth perturbs lengths, camera calibration, wrist compliance, trail grip,
  blur and AR(1) noise; the fit uses nominal values.
- Data std is from kinematics alone (8 angles, two free grip offsets).
  `measured` beats prior and joint range in every frame; `limit-determined`
  sits on a limit or has a range tighter than the prior.
- Noise, priors and grip-roll range are illustrative; no channel hit a limit.

Kinematic null directions: 2 markerless, 0 with marked radial styloids.

| Channel         | Markerless label | Data / post. / RMSE (deg) | With styloids | Data / post. / RMSE (deg) |
| --------------- | ---------------- | ------------------------- | ------------- | ------------------------- |
| lead_flex       | prior-dominated  | unbounded / 6.3 / 1.9     | measured      | 4.9 / 3.8 / 2.6           |
| lead_dev        | prior-dominated  | unbounded / 2.6 / 1.1     | measured      | 2.0 / 1.4 / 0.8           |
| lead_pro        | prior-dominated  | unbounded / 7.1 / 1.6     | measured      | 6.5 / 4.7 / 2.3           |
| lead_grip_roll  | prior-dominated  | unbounded / 8.2 / 2.1     | measured      | 8.9 / 6.1 / 3.0           |
| trail_flex      | prior-dominated  | unbounded / 7.2 / 4.2     | measured      | 5.5 / 4.4 / 2.3           |
| trail_dev       | prior-dominated  | unbounded / 3.6 / 1.9     | measured      | 4.3 / 3.4 / 1.8           |
| trail_pro       | prior-dominated  | unbounded / 6.6 / 3.5     | measured      | 6.6 / 4.8 / 1.9           |
| trail_grip_roll | prior-dominated  | unbounded / 8.4 / 3.8     | measured      | 9.4 / 6.4 / 4.7           |

Per-hand load ambiguity, over all splits of one net club wrench, capped at an
assumed 600 N and 30 Nm per component. Half-ranges near the caps mean the data
do not constrain the split.

Load null space: 6. Half-range (N, Nm): lead_fx 597, lead_fy 597, lead_fz 596, lead_tx 30, lead_ty 30, lead_tz 30, trail_fx 597, trail_fy 597, trail_fz 596, trail_tx 30, trail_ty 30, trail_tz 30
