# Inverse Dynamics Polynomial Trial

Run the three seeded pairs twice in clean processes with the [Slice 1 setup](SHOOTING_AUDIT.md).

```sh
python3 -m scripts.benchmark_id_warm_start --tour docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz --tour-impact 1325 --budget 6
```

The [tour report](id_warm_start.jsonl) records one raw inverse and one tracker diagnostic per repeat. Both schedules are seed independent. The former requests reference accelerations through the floating-base KKT inverse with a native MuJoCo round trip. The latter freezes the tracking controller on the bundle reference states, logging PD and balance effort separately. Neither reads the evolving shot. Each evaluation starts at the same bundle state with fixed subject, contact, directional torque and ROM limits. Divergence time is the last completed sample in seconds.

For actuated joints only, fit the degree-six ascending powers of normalized time i/N by least squares to the pre-impact ID torques. Report RMS error in N·m before and after applying the MuJoCo coefficient box, before anatomical clipping. The cold draw uses the fitter's seeded 5% box. Both arms use the same normalized powers, box, SLSQP tolerances and seed-permuted coordinates. The audit has no motor actuators, so it supplies the objective directly. Every finite-difference probe consumes one call. Search floor(budget/3) coordinates up to the full vector, leaving room for steps. At six calls this tests only two coordinates per seed. The objective ranks diverged prefixes by progress, then complete shots by summed errors relative to positive gate limits.

A hit requires impact, ROM compliance, no torque clipping, verified support and all applicable [audit gates](SHOOTING_AUDIT.md). Missing measured GRF stays unverified. Supply independent world-XY sole outlines and optional world-XYZ force arrays via `--tour-soles` and `--tour-grf`, with analogous client flags. For calibrated paired evaluation supply `--client` and `--client-impact` as well. On every seed for both distinct swings, warm must hit in at most half the cold calls or succeed while cold actually exhausts its budget. Early solver termination without a hit is inconclusive. Only the polynomial seed is eligible for adoption. Raw ID remains diagnostic.

## Tour Results

Both clean runs agreed. RMS projection error rose from 20.25 to 252.47 N·m after coefficient bounds. All shots required anatomical clipping and diverged before 1.325 s. Raw ID completed 0.831 s and frozen tracking 1.267 s. The best cold and warm prefixes were 0.527/0.351 s, 0.558/0.539 s and 0.199/0.351 s for seeds 0, 1 and 2 respectively. Only seed 1 exhausted all six calls in each arm. The others stopped at three. Nineteen of 44 torque capacities are assumed. GRF and sole margins remain unverified. There is no calibrated client evidence in this run. Keep ID diagnostic. This small search cannot establish full-dimensional optimizer performance.
