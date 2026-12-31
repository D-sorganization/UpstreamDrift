# Flexible-Shaft Solver Adapter

`scripts/solve_swing_family.py` connects `ud swing-family generate` to the MuJoCo
full-body model with its flexible chain shaft
([#17860](https://github.com/D-sorganization/UpstreamDrift/issues/17860)). A rigid
shaft is refused when a baseline is created. There is no fallback.

## Running

```bash
python3 scripts/build_synthetic_swing_family.py --out family
export UD_SWING_BASELINE_DIR=family UD_SWING_RESULT_DIR=results
ud swing-family generate --spec family/family.json --out run-1 \
  --solver scripts/solve_swing_family.py --timeout-s 3000
```

The first script writes two synthetic baselines and a plan of eight cases: driver
and 7-iron, each at baseline, 125 mph, arc +12 % and arc −12 %. A baseline archive
holds the chain model, closed-grip body samples, events and a source label. Its
`shaft_model_id` is a digest of the club record and shaft springs, so a changed
shaft cannot reuse an old ID. The solver reads the archive named by
`unretimed_ref_id`.

For every case the result directory receives `<record>.diagnostics.json`, with each
trial's speed, strike, face and strain. Completed cases also get
`<record>.bundle.json`, the v1 comparison bundle with shaft states and loads.

## Method

1. **Arc.** `calibrate_arc` scales trunk turn (`TorsoInput`) until the grip path to
   the top has the requested length. Trunk turn above the pelvis moves neither the
   feet nor the grip closure.
2. **Shaft.** The body is prescribed and retimed uniformly by α. Shaft bends are
   integrated from static equilibrium. The step is 0.9 of the WP-20 limit
   `1 / (30 f_max)`, with `f_max` from the shaft stiffness and mass matrix.
3. **Target.** The ball sits on the baseline's own solved face path. Its direction
   and face azimuth at impact are what each variant must reproduce.
4. **Delivery.** Strike error is the face-centre offset where the path crosses the
   impact plane. Trunk and lead-arm IK applies the trim over a C² window from the
   top. Strike and face azimuth follow the trim, while loft and lie are held softly.
   The trail arm then closes the grip, each sample seeded from the last. A jump of
   more than 1.5° between samples is a failure. 125 mph cases also solve for α.
   Other cases keep α = 1. Accepted errors are 1 mm and 0.25°. The commanded trim may
   reach 120 mm and 15°. It exceeds the error it fixes, because the shaft bends back
   against part of it.
5. **Contact.** Trial speed is taken where the face first reaches a ball shifted by
   the strike error, so that a miss can still be corrected. The accepted swing must
   hit the ball at its real position.
6. **Step halving.** The WP-20 limits apply to speed, strain and every joint load.

Strain is the outer-fibre value, section radius times bend angle per link length.

## Joint Loads

The grip weld is internal, so only the feet can supply the six root rows of
`M a + b`. `support_loads.foot_forces` finds foot forces inside the Coulomb cones
that balance them. If none exist, it returns the closest feasible forces and the
unsupplied root load. Root moments are generalized moments about the model's three
root rotation axes. The weld load then minimizes squared joint torque. The splits
between feet and between hands are model dependent.

## Outcomes

| Record | Meaning |
| --- | --- |
| `solver_failed` | No accepted delivery. The reason is in `limiting_constraint`. |
| `completed`, `diagnostic_failed` | Solved, but a joint exceeds its range or the feet cannot balance the body within 1e-6 N or N m. |
| `completed`, `unverified` | Solved and both checks passed. |

The adapter never returns `verified`. That needs WP-21 admission, with measured
strength surfaces. Synthetic motion stays labelled `fixture`, which admission
refuses.

## Limits

- Only speed, tempo and arc are connected. Other operators fail as `unsupported`.
- The shaft does not push back on the prescribed body.
- The chain has two bending axes per joint and no torsion.
- Synthetic motion comes from hand-picked key poses. It shows that the solver works,
  not how a golfer swings.

```bash
python3 -m pytest tests/unit/swing_comparison/test_flexible_solver.py \
  tests/unit/swing_comparison/test_support_loads.py
```
