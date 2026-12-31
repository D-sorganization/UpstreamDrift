# Single-Shot Forward Dynamics

With pinned Tools initialized and the root, src and vendor/ud-tools/src on PYTHONPATH, run headless MuJoCo from the repository root.

```sh
python -m src.shared.python.motion_matching.shooting_audit docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz 1325
```

The [tour result](shooting_tour.jsonl) compares two fresh single-threaded workers. Both shots diverged before impact. The report records the LF-normalized module SHA-256 in `code_sha`, bundle hash, dt_s, substeps, completed_steps and expected_steps. Numerical failure or state or residual magnitude above 1e15 in native units marks a shot diverged and leaves every metric unverified. The client baseline awaits a calibrated same-input bundle and impact index.

Each shot starts at bundle q0/v0 and holds clipped torques for 1 ms across eight RK4 substeps. Compare inverse dynamics at target states with a degree-six normalized-time fit. PD and balance corrections are measured offline only. The native KKT weld and tree grip use physical contact without reprojection or impact impulse. Of 44 torque capacities, 19 are assumed.

The JSON gives limits for backward-difference impact speed, pre-impact Clubhead path RMS, actuated joint RMS, weld maxima and root equation residual RMS normalized by weight and weight times stature. Peak frames follow Hip, Torso, LS and Clubhead. Supply numeric NPY files including both endpoints for `--grf` (world XYZ force in N) and `--soles` (frames × left/right × points × world XY in metres, convex hull for vertical-load CoP margin). Neither measurement is verified here.
