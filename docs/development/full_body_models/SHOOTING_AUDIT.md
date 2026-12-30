# Single-Shot Forward Dynamics

Run from the repository root with the pinned Tools submodule initialized and src, vendor/ud-tools/src and the root on
PYTHONPATH. Use headless MuJoCo.

```sh
python -m src.shared.python.motion_matching.shooting_audit docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz 1325
```

The [tour driver result](shooting_tour.jsonl) uses the sibling trunk_visuals receipt impact index. Python 3.14.3, MuJoCo
3.8.0, NumPy 2.4.6 and SciPy 1.17.1 on Windows produced identical sampled state hashes and reports in two fresh single-
threaded processes. The client baseline is blocked pending an identified same-input bundle with calibrated subject, reference
and impact index. Raw captures alone do not establish these. Client and tour measured GRF are unverified. Supply --grf with
an aligned NPY of total world forces in N, one XYZ row per frame including both endpoints, for measured comparison.

## Method and Limits

One fixed-budget attempt per method starts at the same bundle q0 and v0. The tracker supplies inverse dynamics at exact
target states and differentiated rates. On stored reference states only, subtract inverse dynamics from PD tracking and PD
tracking from balanced tracking to log correction RMS separately. Neither correction is applied. The polynomial comparator
uses a degree-six least-squares fit to feedforward in normalized time, without search. Clip both schedules to subject-scaled
asymmetric physiological capacities (19 of 44 capacities assumed). Check declared ROM on sampled actuated angles. Hold each
command for 1 ms across eight RK4 substeps. The native tree grip and opposite site weld use KKT acceleration constraints
without reprojection. Physical contact enters once via generalized forces. No impact impulse is applied.

Frozen upper limits are in the JSON. Compare Clubhead world origin backward difference speed at impact and pre-impact
Euclidean path RMS against target FK. Joint RMS pools actuated angles. Root residual is the first six generalized components
of M a + bias - contact - Jᵀλ in spec order, grouped by translation and rotation, RMS of norms divided by weight and
weight times stature respectively. This measures equation consistency, not independent force-plate validation. Report worst
translation and rotation-vector weld norms and negative minimum vertical-load-weighted CoP margin over independently supplied
sole outlines (Z up). Supply --soles with an NPY of world XY outline points in metres (frames x left/right x points x 2).
Support is their convex hull, so point order is irrelevant. Without outlines the margin is unverified. Contact spheres
alone give nearly collinear points and a circular containment test. Sequence diagnostics give peak world angular speed
frames for Hip, Torso, LS and Clubhead using adjacent rotations. GRF uses RMS vector error over weight.

Both shots diverged before impact. Metrics cover only the finite prefix and include unstable terminal samples. Neither
qualifies. A four-substep trial also overflowed. No resets, tolerance changes or extrapolated impact scores.
